"""Measure one-time box prompting and forward-only mask propagation on real clips."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import json
import os

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .engine import overlap
from .field import timeline
from .field_models import artifacts, model_path
from .field_run import CAMERAS, WORK, ROOT, ensure, sha
from .field_audit import timing
from .field_transfer import group, load
from .field_tracks import CameraTracks
from .metrics import compare_frame


def match_initial(truth, detections, ignore):
    scores, valid = compare_frame(truth, detections, ignore)
    good = scores >= 0.50
    i, j = linear_sum_assignment(-good.astype(float) * (min(scores.shape) + 1 + scores))
    return {valid[v][0]: truth[u][0] for u, v in zip(i, j) if good[u, v]}


def xyxy(box):
    x, y, w, h = box
    return [x, y, x + w, y + h]


def xywh(box):
    x, y, u, v = box
    return [x, y, u - x, v - y]


def agreement(box1, box2):
    if box1 is None or box2 is None:
        return 0.0
    return round(float(overlap([xywh(box1)], [xywh(box2)])[0, 0]), 5)


def mask_record(mask, offset):
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    sizes = stats[1:, cv2.CC_STAT_AREA]
    if not len(sizes):
        return dict(box=None, pixels=0, components=0, contour=[])
    main = stats[1 + int(sizes.argmax())]
    x, y, w, h = map(int, main[:4])
    pts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    shape = cv2.approxPolyDP(max(pts, key=cv2.contourArea), 0.9, True)[:, 0]
    return dict(
        box=xyxy([x + offset[0], y + offset[1], w, h]),
        pixels=int(mask.sum()),
        components=n - 1,
        contour=(shape + offset).tolist(),
    )


def prompt_and_follow(model, processor, device, frames, ids, boxes, offset):
    import torch

    if len(ids) != len(set(ids)) or len(boxes) != len(ids) or not ids:
        raise ValueError("Each selected actor needs a unique prompt")
    points = np.array(boxes) - np.tile(offset, 2)
    h, w = frames[0].shape[:2]
    if (
        not np.isfinite(points).all()
        or (points < 0).any()
        or (points[:, 2:] > [w, h]).any()
        or (points[:, 2:] <= points[:, :2]).any()
    ):
        raise ValueError("Prompt outside image")
    with torch.inference_mode():
        start = perf_counter()
        session = processor.init_video_session(
            video=frames, inference_device=device, video_storage_device="cpu"
        )
        processor.add_inputs_to_inference_session(
            inference_session=session,
            frame_idx=0,
            obj_ids=list(ids),
            input_boxes=[points.tolist()],
        )
        setup = round(1000 * (perf_counter() - start), 3)
        for idx in range(len(frames)):
            start = perf_counter()
            output = model(inference_session=session, frame_idx=idx)
            masks = processor.post_process_masks(
                [output.pred_masks.cpu()], original_sizes=[[h, w]], binarize=False
            )[0]
            if list(session.obj_ids) != ids or tuple(masks.shape) != (
                len(ids),
                1,
                h,
                w,
            ):
                raise ValueError("Segmentation changed actor layout")
            data = {
                k: mask_record(m[0].gt(0).to(torch.uint8).numpy(), offset)
                for k, m in zip(ids, masks, strict=True)
            }
            yield data, round(1000 * (perf_counter() - start), 3), setup


def camera_case(key, step):
    evidence = json.loads((WORK / "iteration-02/reel/evidence.json").read_text())
    (spec,) = [e for e in evidence["examples"] if e["recording"] == key]
    ids = [spec["walker"], spec["vehicle"]]
    lo, hi = spec["source_frames"]
    indices = sorted({*range(lo, hi + 1, step), hi, spec["cue_frame"]})
    folder = WORK / "iteration-01/rider-hold-v3" / key
    states = {
        r["n"]: {s["id"]: s["box"] for s in r["states"] if s["id"] in ids}
        for r in timeline(folder)
        if r["n"] in indices
    }
    return (
        ensure(key),
        indices,
        ids,
        states,
        None,
        [0, 630 if key == "blr3" else 840, 1080, 1710 if key == "blr3" else 1920],
    )


def external_case(key, step):
    site, fps, det, truth, ignore, _ = load(key)
    movie = ROOT / "web/data" / (key + ".mp4")
    if (
        sha(movie)
        != json.loads((ROOT / "web/data" / (key + ".json")).read_text())["sha256"]
    ):
        raise ValueError("VisDrone media changed")
    # Prompts depend solely on first-frame detection confidence, never on future presence or overlap.
    tracker = CameraTracks(site)
    starts = tracker.update(0.0, det[0], np.eye(3))
    first = [[s.id, group(s.label), *xywh(s.box)] for s in starts]
    ids = []
    for kind, n in [(0, 4), (1, 2), (2, 3)]:
        choices = [
            (s.score, s.id) for s in starts if group(s.label) == kind
        ]
        ids.extend([k for _, k in sorted(choices, reverse=True)[:n]])
    indices = list(range(0, min(int(fps*3)+1,len(det)), step))
    states = {0:{s.id:list(s.box) for s in starts if s.id in ids}}
    for n in range(1,indices[-1]+1):
        observed=tracker.update(n/fps,det[n],np.eye(3))
        if n in indices:
            states[n]={s.id:list(s.box) for s in observed if s.id in ids}
    assignment = match_initial(truth[0], first, ignore[0])
    targets = {
        n: {k: xyxy(t[2:]) for k in ids for t in truth[n] if t[0] == assignment.get(k)}
        for n in indices
    }
    return movie, indices, ids, states, targets, [0, 0, *site.shape]


def read_frames(path, indices, crop):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    frames = []
    x, y, u, v = crop
    try:
        for n in range(indices[-1] + 1):
            if not cap.grab():
                raise ValueError("Truncated sequence")
            if n in indices:
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError("Frame unavailable")
                frames.append(cv2.cvtColor(frame[y:v, x:u], cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if len(frames) != len(indices):
        raise ValueError("Incomplete sequence")
    return frames


def evaluate(frames, ids, labelled):
    result = {}
    for k in ids:
        shown = [r["subjects"][k] for r in frames[1:]]
        counts = dict(
            frames=len(shown),
            masks=sum(s["box"] is not None for s in shown),
            same_as_tracker=sum(s["agreement"] >= 0.5 for s in shown),
        )
        if labelled:
            valid = [s for s in shown if s["reference"] is not None]
            counts.update(
                labelled=len(valid),
                sam=sum(s["mask_iou"] >= 0.5 for s in valid),
                tracker=sum(s["tracker_iou"] >= 0.5 for s in valid),
                gained=sum(s["mask_iou"] >= 0.5 > s["tracker_iou"] for s in valid),
                lost=sum(s["tracker_iou"] >= 0.5 > s["mask_iou"] for s in valid),
                masks_without_reference=sum(
                    s["reference"] is None and s["box"] is not None for s in shown
                ),
            )
        result[k] = counts
    total = {
        key: sum(item[key] for item in result.values())
        for key in next(iter(result.values()))
    }
    return dict(total=total, subjects=result)


def run(keys, output, device, step):
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        HF_HUB_DISABLE_TELEMETRY="1",
    )
    import torch
    from transformers import Sam2VideoModel, Sam2VideoProcessor

    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    torch.manual_seed(848)
    root = model_path("sam2")
    processor = Sam2VideoProcessor.from_pretrained(root, local_files_only=True)
    model = (
        Sam2VideoModel.from_pretrained(
            root, local_files_only=True, use_safetensors=True
        )
        .eval()
        .to(device)
    )
    output.mkdir(parents=True, exist_ok=True)
    for key in keys:
        path = output / (key + ".json")
        if path.exists():
            raise FileExistsError("Keep the earlier run")
        movie, indices, ids, states, targets, crop = (
            camera_case if key in CAMERAS else external_case
        )(key, step)
        prompts = [states[indices[0]][k] for k in ids]
        frames = read_frames(movie, indices, crop)
        log = []
        for n, (masks, ms, setup) in zip(
            indices,
            prompt_and_follow(model, processor, device, frames, ids, prompts, crop[:2]),
            strict=True,
        ):
            for k, s in masks.items():
                box = states[n].get(k)
                s.update(tracker=box, agreement=agreement(s["box"], box))
                if targets is not None:
                    target = targets[n].get(k)
                    s.update(
                        reference=target,
                        mask_iou=agreement(s["box"], target),
                        tracker_iou=agreement(box, target),
                    )
            log.append(dict(n=n, ms=ms, subjects=masks))
            if len(log) % 5 == 1:
                print(key, n, ms, flush=True)
        score = evaluate(log, ids, targets is not None)
        meta = dict(
            scene=key,
            sha256=sha(movie),
            model=artifacts["sam2"],
            device=device,
            step=step,
            setup_ms=setup,
            time_ms=timing([r["ms"] for r in log]),
            crop=crop,
            ids=ids,
            protocol="Forward propagation with first frame detector boxes as prompts. Initial frame excluded from scores. "
            "Tight box of largest connected mask component. IoU 0.50. Full-rate baseline tracking.",
            qualification=(
                "No independent labels. Agreement with the tracker cannot confirm identity."
                if targets is None
                else "Top four people, two two-wheelers and three vehicles by confidence at frame zero. "
                "Only initial matches still labelled at each later sample are scored. Others are reported separately."
            ),
            scores=score,
            frames=log,
        )
        with path.open("x") as f:
            json.dump(meta, f, indent=2, allow_nan=False)
        print(key, score["total"], flush=True)
        del frames


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "clips", nargs="+", choices=["blr3", "blr15", "junction", "crossing"]
    )
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--step", type=int, choices=range(1, 13), default=5)
    args = parser.parse_args()
    run(args.clips, args.output, args.device, args.step)

"""Frozen-frame detector trials, with no training or prompt selection on evaluation labels."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import json
import os

import cv2
import numpy as np

from .field_audit import score_frame, timing, totals
from .field_decision import interval
from .field_external import infer
from .field_labels import ANNOTATIONS, CUTOFF, MIN_HEIGHT, ROI, IOU
from .field_models import artifacts, model_path
from .field_run import CACHE, CAMERAS, ensure, sha
from .field_tracks import consolidate

WORDS = {
    "person": 0,
    "bicycle": 1,
    "car": 2,
    "motorcycle": 3,
    "bus": 5,
    "truck": 7,
    "auto rickshaw": 2,
    "scooter": 3,
}
PHRASE = ". ".join(WORDS) + "."
ROAD = (0, 452, 1080, 1532)


def sanitize(rows, width, height):
    cleaned = []
    for k, x, y, u, v, p, _ in rows:
        if not np.isfinite([x, y, u, v, p]).all() or not 0 <= p <= 1:
            raise ValueError("Invalid detector output")
        x, y, u, v = (
            max(0.0, x),
            max(0.0, y),
            min(float(width), u),
            min(float(height), v),
        )
        if min(u - x, v - y) >= 2:
            cleaned.append(
                [k, *[round(float(a), 3) for a in (x, y, u, v)], round(float(p), 6), []]
            )
    return consolidate(cleaned)


def prompt_tokens(tokenizer):
    # Keep a single semantic class per query, including compound phrases with split word pieces.
    prompt = tokenizer(PHRASE, return_offsets_mapping=True)
    labels = []
    start = 0
    for word, code in WORDS.items():
        end = start + len(word)
        indices = [
            i
            for i, (l, h) in enumerate(prompt["offset_mapping"])
            if start <= l < h <= end
        ]
        if not indices or PHRASE[start:end] != word:
            raise ValueError("Prompt token mismatch")
        labels.append((code, indices))
        start = end + 2
    return prompt["input_ids"], labels


class Detector:
    def __init__(self, tag, device="cpu", threads=3):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        import torch
        import transformers as hf

        torch.set_num_threads(threads)
        torch.manual_seed(848)
        self.device = device
        self.tag = tag
        self.meta = dict(
            backend="torch",
            torch=torch.__version__,
            transformers=hf.__version__,
            device=device,
            threads=threads,
        )
        directory = model_path(tag)
        if tag == "gd":
            self.processor = hf.AutoProcessor.from_pretrained(
                directory, local_files_only=True
            )
            self.ids, self.labels = prompt_tokens(self.processor.tokenizer)
            cls = hf.AutoModelForZeroShotObjectDetection
            self.meta.update(
                prompt=PHRASE,
                assignment="max token within class then best class for each query",
            )
        elif tag == "rf":
            self.processor = hf.AutoImageProcessor.from_pretrained(
                directory, local_files_only=True
            )
            cls = hf.AutoModelForObjectDetection
        else:
            raise ValueError("Unknown detector")
        self.model = (
            cls.from_pretrained(directory, local_files_only=True, use_safetensors=True)
            .eval()
            .to(device)
        )
        self.meta.update(
            name=artifacts[tag][0],
            revision=artifacts[tag][1],
            weights=artifacts[tag][2],
            config=json.loads((directory / "checksums.json").read_text()),
        )

    def predict(self, frame):
        import torch

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        with torch.inference_mode():
            if self.tag == "gd":
                batch = self.processor(images=rgb, text=PHRASE, return_tensors="pt")
                if batch.input_ids[0].tolist() != self.ids:
                    raise ValueError("Processor changed text tokenisation")
                result = self.model(**batch.to(self.device))
                logits = result.logits[0].sigmoid().float().cpu().numpy()
                xywh = result.pred_boxes[0].float().cpu().numpy()
                mid = xywh[:, :2] * [w, h]
                half = xywh[:, 2:] * [w / 2.0, h / 2.0]
                boxes = np.column_stack((mid - half, mid + half))
                prob = np.stack([logits[:, ii].max(1) for _, ii in self.labels], axis=1)
                classes = np.array([c for c, _ in self.labels])[prob.argmax(1)]
                rows = [
                    [int(c), *b, p, []]
                    for c, b, p in zip(classes, boxes, prob.max(1), strict=True)
                    if p >= 0.10
                ]
            else:
                batch = self.processor(images=rgb, return_tensors="pt")
                output = self.model(**batch.to(self.device))
                result = self.processor.post_process_object_detection(
                    output, threshold=0.10, target_sizes=[(h, w)]
                )[0]
                names = self.model.config.id2label
                rows = [
                    [WORDS[names[idx]], *box, p, []]
                    for idx, box, p in zip(
                        result["labels"].tolist(),
                        result["boxes"].tolist(),
                        result["scores"].tolist(),
                        strict=True,
                    )
                    if names[idx] in WORDS
                ]
        return sanitize(rows, w, h)


def cameras():
    for key, labels in ANNOTATIONS.items():
        video = ensure(key)
        if sha(video) != CAMERAS[key].digest:
            raise ValueError("Source checksum changed")
        cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        try:
            for n in range(max(labels) + 1):
                if not cap.grab():
                    raise ValueError("Short video")
                if n in labels:
                    ok, frame = cap.retrieve()
                    if not ok or frame.shape[:2] != (1920, 1080):
                        raise ValueError("Unexpected video geometry")
                    yield key, n, frame
        finally:
            cap.release()


def stats(rows, groups):
    result = totals(rows, groups)
    return dict(
        **result,
        recall_95=interval(result["matches"], result["reference"]),
        precision_95=interval(result["matches"], result["predictions"]),
    )


def camera_scores(predictions, cutoff=CUTOFF):
    if set(predictions) != {f"{k}-{n}" for k, ids in ANNOTATIONS.items() for n in ids}:
        raise ValueError("All fixed camera frames are required")

    def summary(sub):
        return {
            g: stats(list(sub.values()), classes)
            for g, classes in [
                ("all", ("person", "vehicle")),
                ("person", ("person",)),
                ("vehicle", ("vehicle",)),
            ]
        }

    frames = {
        f"{key}-{n}": score_frame(key, n, predictions[f"{key}-{n}"], cutoff)
        for key, ids in ANNOTATIONS.items()
        for n in ids
    }
    return dict(
        total=summary(frames),
        by_recording={
            key: summary({s: v for s, v in frames.items() if s.startswith(key + "-")})
            for key in ANNOTATIONS
        },
        frames=frames,
    )


def camera_trial(model, method, output, cutoff):
    output.mkdir(exist_ok=False, parents=True)
    protocol = dict(
        network=model.meta,
        method=method,
        threshold=cutoff,
        iou=IOU,
        sources={k: v.digest for k, v in CAMERAS.items()},
        sample={k: list(labels) for k, labels in ANNOTATIONS.items()},
        labels=sha(Path(__file__).with_name("field_labels.py")),
        roi=ROI,
        roi_origin=[112, 540],
        roi_scale=2,
        min_height=MIN_HEIGHT * 2,
        crop=ROAD,
        qualification="Provisional AI boxes on the same street. No independent human audit. "
        "Model-call timings include image preparation and postprocessing, exclude file decoding and tracking.",
    )
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2))
    preds = {}
    ms = []
    with (output / "observations.jsonl").open("x") as f:
        for key, n, image in cameras():
            x, y, u, v = ROAD
            start = perf_counter()
            det = infer(model, image[y:v, x:u], method)
            dt = round((perf_counter() - start) * 1000, 3)
            rows = [
                [k, x + a, y + b, x + c, y + d, p, []] for k, a, b, c, d, p, _ in det
            ]
            name = f"{key}-{n}"
            f.write(
                json.dumps(dict(frame=name, ms=dt, detections=rows), allow_nan=False)
                + "\n"
            )
            f.flush()
            ms.append(dt)
            preds[name] = rows
            if len(ms) == 1 or len(ms) % 6 == 0:
                print(name, len(ms), len(rows), dt, flush=True)
    report = dict(
        protocol=protocol,
        counts=camera_scores(preds, cutoff),
        ms=timing(ms),
        frames=len(ms),
        average_ms=round(float(np.mean(ms)), 3),
        observations=sha(output / "observations.jsonl"),
    )
    (output / "score.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report["counts"]["total"]["all"], report["ms"], flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["rf", "gd", "onnx"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", choices=["full", "hybrid", "fine"], default="full")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--threshold", type=float, default=CUTOFF)
    parser.add_argument(
        "--sample", choices=["camera", "middle", "first"], default="camera"
    )
    args = parser.parse_args()
    if not 0.14 <= args.threshold <= 1:
        parser.error("Threshold outside saved range")
    cv2.setNumThreads(1)
    if args.model == "onnx":
        from .field_local import DIGEST, LocalModel

        if args.device != "cpu":
            parser.error("Local ONNX baseline uses CPU")
        model = LocalModel()
        model.meta = dict(name="YOLO26m", device="cpu", weights=DIGEST)
    else:
        model = Detector(args.model, args.device)
    if args.sample == "camera":
        camera_trial(model, args.method, args.output, args.threshold)
    else:
        from .field_external import trafficmot

        folder = CACHE / (
            "trafficmot" if args.sample == "middle" else "trafficmot-first"
        )
        data = trafficmot(
            folder, args.output, args.threshold, args.method, args.sample, model=model
        )
        print(data["variants"]["rider_grouped"]["all"])


if __name__ == "__main__":
    main()

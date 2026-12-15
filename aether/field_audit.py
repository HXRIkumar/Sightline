"""Score a fixed sample. The detector and tracker have no dependency on these labels."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

from .field_labels import ANNOTATIONS, CUTOFF, IOU, MIN_HEIGHT, ROI, in_scope, reference
from .field_run import WORK, rows, validate
from .field_worker import sha
from .engine import overlap


def compare(reference_boxes, detections, threshold=IOU):
    def xywh(boxes):
        return [(a, b, c-a, d-b) for a, b, c, d in boxes]
    scores = overlap(xywh(reference_boxes), xywh(detections))
    good = scores >= threshold
    # A valid pair takes precedence over any gain from swapping already-matched boxes.
    cost = -(good*(min(scores.shape) + 1 + scores))
    a, b = linear_sum_assignment(cost)
    return [(int(i), int(j), round(float(scores[i, j]), 4))
            for i, j in zip(a, b) if good[i, j]]


def score_frame(key, n, detections, cutoff=CUTOFF):
    result = {}
    for group, classes in [("person", "wr"), ("vehicle", "vb")]:
        true = [(kind, box) for kind, box in reference(key, n) if kind in classes]
        pred = [row for row in detections if (row[0] == 0) == (group == "person")
                and row[5] >= cutoff and in_scope(row[1:5])]
        pairs = compare([a[1] for a in true], [a[1:5] for a in pred])
        matched = {a for a, _, _ in pairs}
        result[group] = dict(n=len(true), predicted=len(pred), correct=len(pairs),
                             matched=sorted(matched), ious=[x[-1] for x in pairs],
                             missed=[i for i in range(len(true)) if i not in matched],
                             kinds=[a for a, _ in true])
    return result


def totals(scores, groups=("person", "vehicle")):
    entries = [row[g] for row in scores for g in groups]
    tp = sum(d["correct"] for d in entries)
    npred = sum(d["predicted"] for d in entries)
    ntrue = sum(d["n"] for d in entries)
    return dict(reference=ntrue, predictions=npred, matches=tp,
                recall=round(tp/ntrue, 4) if ntrue else None,
                precision=round(tp/npred, 4) if npred else None)


def timing(a):
    return {k: round(float(np.percentile(a, p)), 3) for k, p in (("p50", 50), ("p95", 95))}


def evaluate(folder, check=True):
    meta = json.loads((folder/"results.json").read_text())
    spec = json.loads((folder/"config.json").read_text())
    if check and spec.get("profile") == "sequential":
        from .field_speed import validate_speed
        validate_speed(folder, meta, spec)
    elif check:
        validate(folder, meta, spec)
    report = dict(reference="AI visual review on raw images. No independent human validation.",
                  hashes=dict(source=sha(folder/"results.json"),
                              labels=sha(Path(__file__).with_name("field_labels.py"))),
                  roi=[roi*2+(112 if i%2 == 0 else 540) for i, roi in enumerate(ROI)],
                  min_height=MIN_HEIGHT*2, score=CUTOFF, iou=IOU,
                  model=meta["model"], precision=meta["precision"], hardware=meta["hardware"],
                  sample="12 midpoint frames per clip. Box centre inside the focus area.",
                  note="Cars, buses, trucks, autos and two-wheelers share the vehicle category. "
                       "Person includes riders. Metrics measure box correspondence only.",
                  tests={}, summary={})
    for run in meta["runs"]:
        key = run["source"]
        if key not in ANNOTATIONS:
            continue
        dt, elapsed, scores, examples = [], [], {}, {}
        for n, ms, full, det in rows(folder, meta, key, run["side"]):
            dt.append(ms)
            elapsed.append(full)
            if n in ANNOTATIONS[key]:
                scores[n] = score_frame(key, n, det)
                examples[n] = det
        if set(scores) != set(ANNOTATIONS[key]):
            raise ValueError("The run skipped a frame in the fixed sample")
        item = dict(frames=run["frames"], step=run["step"], wall_s=round(run["elapsed"], 4),
                    processed_fps=round(run["frames"]/run["elapsed"], 2),
                    predict_ms=timing(dt), predict_and_contours_ms=timing(elapsed),
                    peak_mib=run["peak_mib"], sample_frames=len(scores),
                    all=totals(scores.values()), people=totals(scores.values(), ("person",)),
                    vehicles=totals(scores.values(), ("vehicle",)), detail=scores,
                    sweep={str(t): totals([score_frame(key, i, det, t) for i, det in examples.items()])
                           for t in (.25, .4, .55, .7)})
        if spec.get("profile") == "sequential":
            item["decode_to_decision_ms"] = item.pop("predict_and_contours_ms")
            item["stage_ms"] = {k: timing(v) for k,v in zip(run["stages"], zip(*run["milliseconds"]), strict=True)}
            item["unregistered"] = run["unregistered"]
            report["timing"] = meta["timing"]
        report["tests"][run["key"]] = item
        print(run["key"], item["processed_fps"], "frames/s", item["predict_ms"], item["all"])
    for side, _ in spec["resolutions"]:
        selected = [report["tests"][f"{key}-{side}"] for key in ANNOTATIONS
                    if f"{key}-{side}" in report["tests"]]
        if not selected:
            continue
        all_scores = [row for case in selected for row in case["detail"].values()]
        aggregate = dict(all=totals(all_scores), people=totals(all_scores, ("person",)),
                         vehicles=totals(all_scores, ("vehicle",)),
                         frames=sum(case["frames"] for case in selected),
                         processed_fps=round(sum(case["frames"] for case in selected)
                                             /sum(case["wall_s"] for case in selected), 2))
        for kind, name in (("w", "on_foot"), ("r", "riders"), ("v", "large_vehicle"), ("b", "two_wheelers")):
            entries = [d for row in all_scores for d in row.values()]
            n = sum(d["kinds"].count(kind) for d in entries)
            matches = sum(d["kinds"][j] == kind for d in entries for j in d["matched"])
            aggregate[name] = [matches, n]
        report["summary"][side] = aggregate
        print(side, aggregate)
    if not report["summary"]:
        raise ValueError("No annotated footage")
    (folder/"audit.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=WORK/"market")
    evaluate(parser.parse_args().folder)

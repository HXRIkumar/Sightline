"""Compare two complete detector runs on matched frames and frozen references."""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from .field import read_run
from .field_audit import compare, evaluate, timing
from .field_run import rows, sha


def drift(reference, replica, key="blr15"):
    base, new = [read_run(f) for f in (reference, replica)]
    same = ("model", "weights", "worker", "precision", "batch", "min_score", "ultralytics")
    for name in same:
        if base[name] != new[name]:
            raise ValueError("Incompatible detector " + name)
    first, second = [[v for v in run["config"]["videos"] if v["key"] == key] for run in (base, new)]
    if len(first) != 1 or first != second or base["config"]["resolutions"] != new["config"]["resolutions"]:
        raise ValueError("Mismatched frame clock, source or resolution")
    audit = evaluate(replica)
    report = dict(source=first[0]["sha256"], frames=first[0]["count"],
                  manifests=[sha(p/"results.json") for p in (reference, replica)],
                  model={k:new[k] for k in same},
                  runtime=[{k:m[k] for k in ("hardware", "torch", "cuda", "opencv")} for m in (base, new)],
                  scope="Detector including decode, contour extraction and sharding. Excludes tracking.",
                  runs={})
    for side, stride in new["config"]["resolutions"]:
        totals = dict(original=0, replica=0, exact_frames=0, changed_frames=0, matched=0)
        ious, delta, changes = [], [], []
        old = rows(reference, base, key, side)
        fresh = rows(replica, new, key, side)
        for (n, _, _, a), (m, _, _, b) in zip(old, fresh, strict=True):
            if n != m or stride != 1:
                raise ValueError("Frame alignment failed")
            totals["original"] += len(a)
            totals["replica"] += len(b)
            if a == b:
                totals["exact_frames"] += 1
                totals["matched"] += len(a)
                ious.extend([1.] * len(a))
                delta.extend([0.] * len(a))
                continue
            totals["changed_frames"] += 1
            count = 0
            for label in sorted({d[0] for d in a+b}):
                u, v = [[d for d in stream if d[0] == label] for stream in (a, b)]
                pairs = compare([d[1:5] for d in u], [d[1:5] for d in v], .5)
                for i, j, iou in pairs:
                    ious.append(iou)
                    delta.append(abs(u[i][5]-v[j][5]))
                count += len(pairs)
            totals["matched"] += count
            changes.append([n, len(a)-count, len(b)-count])
        name = f"{key}-{side}"
        result = audit["tests"][name]
        original, = [r for r in base["runs"] if r["key"] == name]
        report["runs"][side] = dict(**totals, old_fps=round(original["frames"]/original["elapsed"], 2),
            gpu={k:result[k] for k in ("processed_fps","predict_ms","predict_and_contours_ms","peak_mib","all")},
            score_delta=timing(delta) if delta else None,
            average_iou=round(float(np.mean(ious)),6) if ious else None,
            changed_frame_and_unmatched_counts=changes)
        print(name, totals, flush=True)
    (replica/"drift.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("replica", type=Path)
    args = parser.parse_args()
    drift(args.reference, args.replica)

"""Evaluate association on cached third-party detections with traceable MOT labels."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import gzip
import json

import numpy as np
from scipy.optimize import linear_sum_assignment

from .field_run import ROOT, RUNS, sha
from .field_site import Site
from .field_tracks import CameraTracks
from .metrics import compare_frame, evaluate


SCENES = {"junction": "b23b28cbf5299e85", "crossing": "ca992f65bd3009b1"}
MAPPING = {1:0, 2:0, 3:1, 4:2, 5:2, 6:7, 7:2, 8:2, 9:5, 10:3}


def group(label):
    return 0 if label == 0 else (1 if label in (1, 3) else 2)


def load(scene):
    truth_path = ROOT/"web/data"/(scene+".json")
    detection_path = RUNS/scene/"full"/SCENES[scene]/"full.json.gz"
    data = json.loads(truth_path.read_text())
    with gzip.open(detection_path) as stream:
        run = json.load(stream)
    if (run["scene"] != scene or run["kind"] != "inference" or run["mode"] != "full"
            or run["sha256"] != data["sha256"] or len(run["detections"]) != len(data["frames"])
            or run["signature"][:16] != SCENES[scene]):
        raise ValueError("Scene and inference manifest differ")
    # Collapse both truth and detector classes before association. Detector IDs are discarded.
    labels = [[[identifier, group(MAPPING[k]), *box] for identifier,k,*box in frame]
              for frame in data["frames"]]
    detections = [[[MAPPING[k], x, y, x+w, y+h, p/1000, []] for _,k,x,y,w,h,p in frame if p >= 140]
                  for frame in run["detections"]]
    w,h = data["width"], data["height"]
    rect = ((0,0), (w,0), (w,h), (0,h))
    site = Site(scene, (w,h), rect, h/w, rect, ())
    provenance = dict(scene=data["sequence"], split=data["split"], frames=len(labels),
                      source=data["url"], labels=sha(truth_path), detections=sha(detection_path),
                      fps=data["fps"], clock=data["rate"])
    return site, data["fps"], detections, labels, data["ignore"], provenance


def track(site, fps, detections, **kwargs):
    tracker = CameraTracks(site, **kwargs)
    output = []
    for n, frame in enumerate(detections):
        states = tracker.update(n/fps, frame, np.eye(3))
        records = []
        for s in states:
            x,y,u,v = s.box
            records.append([s.id, group(s.label), x, y, u-x, v-y])
        output.append(records)
    return output


def switches(labels, predictions, ignore):
    previous, counts = {}, Counter(changes=0, consecutive_changes=0, reentries=0)
    for frame, (truth, output, skip) in enumerate(zip(labels, predictions, ignore, strict=True)):
        iou, considered = compare_frame(truth, output, skip)
        good = iou >= .50
        ii,jj = linear_sum_assignment(-good.astype(float) * (min(iou.shape)+1+iou))
        for i,j in zip(ii,jj):
            if not good[i,j]:
                continue
            oid, pid = truth[i][0], considered[j][0]
            if oid in previous:
                last, paired = previous[oid]
                counts["changes"] += int(paired != pid)
                counts["consecutive_changes"] += int(paired != pid and last == frame-1)
                counts["reentries"] += int(last != frame-1)
            previous[oid] = (frame, pid)
    return dict(counts)


def measure(scene, variants):
    site,fps,det,truth,ignore,info = load(scene)
    result = dict(source=info, variants={})
    for name, settings in variants.items():
        predicted = track(site, fps, det, **settings)
        metrics = evaluate(truth, predicted, ignore)
        metrics.update(switches(truth, predicted, ignore))
        metrics.update(starts=len({s[0] for row in predicted for s in row}), parameters=settings)
        result["variants"][name] = metrics
        print(scene, name, {k:metrics[k] for k in ("idf1","precision","recall","changes","starts")}, flush=True)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scene", choices=SCENES, action="append")
    args = parser.parse_args()
    variants = {"classic": dict(start_score=.39)}
    report = dict(method="Fixed detector outputs. People including riders, cycles and other vehicles. "
                         "IoU 0.50. Identity changes after any gap also count. Preview rate, no road projection.",
                  scope="Association transfer only. The clips have previously been used for AETHER.",
                  results={k:measure(k, variants) for k in args.scene or SCENES})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()

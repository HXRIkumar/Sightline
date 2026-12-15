"""Measure a fixed COCO detector on independent South Asian mixed-traffic frames."""
from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha1, sha256
from pathlib import Path
import json

import cv2

from .field_audit import compare
from .field_local import DIGEST, LocalModel
from .field_tracks import on_bike
from .engine import overlap


NAMES = ("pedestrian", "2-wheeler", "3-wheeler", "4-wheeler")
BASE = Path(__file__).resolve().parents[1] / ".aether/field/mixed-traffic"


def category(label):
    if label == 0:
        return 0
    if label in (1, 3):
        return 1
    return 2


def road_users(detections):
    """Represent a seated rider and the associated two-wheeler as one road user."""
    bikes = [(i, row[1:5]) for i,row in enumerate(detections) if category(row[0]) == 1]
    merged = [list(row) for row in detections]
    seated = set()
    for j, row in enumerate(detections):
        if row[0] != 0:
            continue
        a,b,c,d = row[1:5]
        matches = [(abs(a+c-x-u)/(u-x), i) for i,(x,y,u,v) in bikes
                   if on_bike((a,b,c,d), [(x,y,u,v)])]
        if not matches:
            continue
        _, i = min(matches)
        x,y,u,v = merged[i][1:5]
        merged[i][1:5] = [min(a,x),min(b,y),max(c,u),max(d,v)]
        seated.add(j)
    return [row for i,row in enumerate(merged) if i not in seated]


def class_scores(truth, predictions):
    result = {}
    for group,name in enumerate(("pedestrian", "two_wheeler", "other_vehicle")):
        ref = [box for kind,box in truth if kind == group]
        det = [row[1:5] for row in predictions if category(row[0]) == group]
        pairs = compare(ref, det, .5)
        result[name] = dict(n=len(ref), predicted=len(det), correct=len(pairs))
    return result


def trafficmot(folder, target, cutoff=.4, method="full", sample="middle", *, model=None):
    """Use a fixed frame per sequence, excluding repeated sequences from the second set."""
    from .field_audit import totals
    from .field_trafficmot import SOURCES
    if method not in ("full","hybrid","fine") or not 0 < cutoff <= 1:
        raise ValueError("Invalid score or crop selection")
    n = SOURCES[sample][2]
    index = json.loads((folder/"index.json").read_text())
    if len(index) != (27 if n else 25):
        raise ValueError("Incomplete TrafficMOT sample")
    target.mkdir(parents=True, exist_ok=False)
    (target/"index.json").write_text(json.dumps(index, indent=2))
    if model is None:
        model = LocalModel()
        model.meta = dict(name="YOLO26m 640 CPU",weights=DIGEST)
    metadata = model.meta
    predictions, results = {}, {}
    for key, spec in sorted(index.items()):
        image, labels = [folder/key/(f"frame{n}."+suffix) for suffix in ("jpg","csv")]
        for path in (image,labels):
            if sha256(path.read_bytes()).hexdigest() != spec[path.suffix[1:]]["sha256"]:
                raise ValueError(f"Source changed {path}")
        data = image.read_bytes()
        if data.count(b"\xff\xd8") != 1 or not data.endswith(b"\xff\xd9"):
            raise ValueError(f"Damaged TrafficMOT JPEG {image}")
        frame = cv2.imread(str(image))
        height,width = frame.shape[:2]
        truth = []
        with labels.open(newline="") as f:
            for record in csv.DictReader(f):
                k = int(record["classID"])
                if (record["video"] != key or record["imagePath"] != image.name or k not in range(1,11)
                        or (height,width) != (int(record["imageHeight"]),int(record["imageWidth"]))):
                    raise ValueError(f"Mismatched labels for {key}")
                x,y,w,h = [float(record[k]) for k in "xywh"]
                truth.append((0 if k==6 else 1 if k in (1,5) else 2, [x,y,x+w,y+h]))
        raw = infer(model, frame, method)
        predictions[key] = raw
        selected = [r for r in raw if r[5] >= cutoff]
        for name,det in [("full",selected),("rider_grouped",road_users(selected))]:
            results.setdefault(name,{})[key] = class_scores(truth,det)
    report = dict(source="https://github.com/lihaoliu-cambridge/trafficmot",
                  credit="Liu et al., TrafficMOT, ACM MM 2024. CC BY-NC-ND 4.0.",
                  sampling=("Frame 30 of all 27 fully annotated released training sequences, full image."
                            if n else "Frame 0 from the 25 first-frame sequences absent from the first set."),
                  units="One-to-one matches by class at IoU 0.50. All sizes. No unavailable frames dropped.",
                  limits="External still-frame test. Sequence prefixes can share a camera. No event labels.",
                  weights=metadata["weights"], score=cutoff, method=method, detector=metadata["name"],
                  network=metadata, variants={})
    classes = ("pedestrian","two_wheeler","other_vehicle")
    for name,samples in results.items():
        groups = sorted({k.rsplit("_",1)[0] for k in samples})
        report["variants"][name] = dict(
            all=totals(samples.values(),classes),
            by_class={g:totals(samples.values(),[g]) for g in classes},
            by_source={g:totals([v for k,v in samples.items() if k.rsplit("_",1)[0]==g],classes)
                       for g in groups}, samples=samples)
    (target/"predictions.json").write_text(json.dumps(predictions, allow_nan=False))
    (target/"score.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def infer(model, frame, method):
    if method == "full":
        return model.predict(frame)
    if method not in ("hybrid","fine"):
        raise ValueError("Unknown crop selection")
    height, width = frame.shape[:2]
    found = model.predict(frame)
    grid = 3 if method=="fine" else 2
    for iy in range(grid):
        for ix in range(grid):
            top, left = max(0, int(height*(iy-.25)/grid)), max(0, int(width*(ix-.25)/grid))
            crop = frame[top:int(height*(iy+1.25)/grid), left:int(width*(ix+1.25)/grid)]
            for row in model.predict(crop):
                k, x, y, u, v, score, contour = row
                center_x, center_y = left+(x+u)/2, top+(y+v)/2
                if int(center_x*grid/width) != ix or int(center_y*grid/height) != iy:
                    continue
                found.append([k, x+left, y+top, u+left, v+top, score, contour])
    ordered = sorted(found, key=lambda row: -row[5])
    kept = []
    for row in ordered:
        a = (row[1], row[2], row[3]-row[1], row[4]-row[2])
        if any(category(row[0]) == category(other[0]) and
               overlap([a], [(other[1],other[2],other[3]-other[1],other[4]-other[2])])[0,0] >= .5
               for other in kept):
            continue
        kept.append(row)
    return kept


def evaluate(dataset=BASE, split="val", cutoff=.4, method="full", limit=None):
    if split not in ("train", "val") or not 0 < cutoff <= 1 or method not in ("full", "hybrid","fine"):
        raise ValueError("Invalid split, score or method")
    index = json.loads((dataset / f"{split}-index.json").read_text())
    files = {item["path"]: item for item in index["files"]}
    images = sorted(p for p in files if p.startswith(f"images/{split}/") and p.endswith(".jpg"))
    if not images:
        raise ValueError("No indexed evaluation frames")
    if limit is not None:
        images = images[:limit]
    expected = {"truth": Counter(), "predicted": Counter(), "matched": Counter()}
    model = LocalModel()
    samples = []
    for rel in images:
        label = rel.replace("images/", "labels/").removesuffix(".jpg") + ".txt"
        if label not in files:
            raise ValueError(f"No indexed labels for {rel}")
        for name in (rel, label):
            path = dataset/name
            raw = path.read_bytes()
            digest = (sha256(raw).hexdigest() if files[name].get("lfs") else
                      sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest())
            expected_digest = files[name]["lfs"]["oid"] if files[name].get("lfs") else files[name]["oid"]
            if digest != expected_digest:
                raise ValueError(f"Checksum mismatch: {name}")
        frame = cv2.imread(str(dataset/rel))
        if frame is None:
            raise ValueError(f"Cannot decode {rel}")
        height, width = frame.shape[:2]
        truth = []
        for line in (dataset/label).read_text().splitlines():
            kind, x, y, w, h = map(float, line.split())
            if int(kind) != kind or int(kind) not in range(4):
                raise ValueError("Unexpected annotation class")
            truth.append((int(kind), [(x-w/2)*width, (y-h/2)*height,
                                      (x+w/2)*width, (y+h/2)*height]))
        detected = [d for d in infer(model, frame, method) if d[5] >= cutoff]
        frame_scores = {}
        for group in (0, 1, 2):
            reference = [box for kind, box in truth if (kind if kind < 2 else 2) == group]
            predicted = [row[1:5] for row in detected if category(row[0]) == group]
            matches = compare(reference, predicted, .5)
            frame_scores[str(group)] = [len(reference), len(predicted), len(matches)]
            for key, n in zip(("truth", "predicted", "matched"), frame_scores[str(group)]):
                expected[key][str(group)] += n
        samples.append(dict(image=rel, scores=frame_scores))
    totals = {}
    for group, name in enumerate(("pedestrian", "2-wheeler", "3/4-wheeler")):
        n, p, m = (expected[key][str(group)] for key in ("truth", "predicted", "matched"))
        totals[name] = dict(truth=n, predicted=p, matched=m,
                            recall=round(m/n, 4) if n else None,
                            precision=round(m/p, 4) if p else None)
    n = sum(item["truth"] for item in totals.values())
    p = sum(item["predicted"] for item in totals.values())
    m = sum(item["matched"] for item in totals.values())
    totals["all"] = dict(truth=n, predicted=p, matched=m,
                         recall=round(m/n, 4), precision=round(m/p, 4))
    return dict(dataset=index["repo"], revision=index["rev"], split=split,
                frames=len(samples), detector="YOLO26m COCO ONNX CPU", weights_sha256=DIGEST,
                score=cutoff, iou=.5, method=method, mapping="COCO person / bicycle+motorcycle / other road vehicles; "
                "ground truth 3- and 4-wheelers combined, because COCO has no auto-rickshaw class",
                limits="Dashcam still frames from different videos; no tracking, trajectory or crossing validation. "
                       "Pedestrian sample is small and rider boxes may use a different convention.",
                totals=totals, samples=samples)


def score_urban(prediction_path, dataset=BASE, cutoff=.4):
    result = json.loads(prediction_path.read_text())
    names = {int(k): v for k, v in result["classes"].items()}
    if len(names) != 14 or names.get(6) != "Three-wheeler" or names.get(7) != "Two-wheeler":
        raise ValueError("Unexpected India-specific model taxonomy")
    report = dict(source=str(prediction_path), model=result["model"],
                  weights_sha256=result["weights_sha256"], device=result["device"],
                  score=cutoff, iou=.5, results={})
    for side, images in result["predictions"].items():
        for split in ("train", "val"):
            items = {name: boxes for name, boxes in images.items() if name.startswith(f"images/{split}/")}
            if not items:
                continue
            score = {name: Counter() for name in ("2-wheeler", "3-wheeler", "4-wheeler")}
            details = {}
            for rel, boxes in items.items():
                path = dataset/rel
                if sha256(path.read_bytes()).hexdigest() != result["images"][rel]:
                    raise ValueError(f"Source image mismatch: {rel}")
                frame = cv2.imread(str(path))
                height, width = frame.shape[:2]
                label = dataset/rel.replace("images/", "labels/").removesuffix(".jpg")
                truth = []
                for line in Path(str(label)+".txt").read_text().splitlines():
                    k, x, y, w, h = map(float, line.split())
                    if int(k) == 0:
                        continue
                    truth.append((int(k), [(x-w/2)*width, (y-h/2)*height,
                                          (x+w/2)*width, (y+h/2)*height]))
                frame_scores = {}
                for kind, label_name in ((1, "2-wheeler"), (2, "3-wheeler"), (3, "4-wheeler")):
                    target = [box for k, box in truth if k == kind]
                    selected = [b[1:5] for b in boxes if b[5] >= cutoff and
                                (b[0] in (7, 11) if kind == 1 else b[0] == 6 if kind == 2 else b[0] not in (6, 7, 11))]
                    hits = len(compare(target, selected, .5))
                    frame_scores[label_name] = [len(target), len(selected), hits]
                    score[label_name].update(truth=len(target), predicted=len(selected), matched=hits)
                details[rel] = frame_scores
            summary = {}
            for name, entry in score.items():
                n, p, m = (entry[k] for k in ("truth", "predicted", "matched"))
                summary[name] = dict(truth=n, predicted=p, matched=m,
                                     recall=round(m/n, 4) if n else None,
                                     precision=round(m/p, 4) if p else None)
            n = sum(x["truth"] for x in summary.values())
            p = sum(x["predicted"] for x in summary.values())
            m = sum(x["matched"] for x in summary.values())
            summary["all-vehicles"] = dict(truth=n, predicted=p, matched=m,
                                           recall=round(m/n, 4), precision=round(m/p, 4) if p else None)
            report["results"][f"{split}-{side}"] = dict(frames=len(items), totals=summary, samples=details)
    return report


def score_urban_camera(prediction_path, cutoff=.4):
    from .field_labels import ANNOTATIONS, in_scope, reference
    from .field import read_run
    from .field_run import ROOT, rows
    result = json.loads(prediction_path.read_text())
    saved = ROOT/"runs/field/market"
    meta = read_run(saved)
    output = dict(source=str(prediction_path), score=cutoff, iou=.5,
                  reference="AI-drawn four-wheel or auto boxes inside the fixed interaction area. "
                            "No independent human adjudication.",
                  samples={}, totals={})
    original = {}
    for key, frames in ANNOTATIONS.items():
        for n, _, _, detections in rows(saved, meta, key, 1536):
            if n in frames:
                original[f"camera/{key}-{n}.jpg"] = detections
    for method in ("COCO-1536", "UVH-640", "UVH-1280"):
        counts = Counter()
        for key, frames in ANNOTATIONS.items():
            for n in frames:
                name = f"camera/{key}-{n}.jpg"
                image = BASE.parent/f"{key}-{n}.jpg"
                if sha256(image.read_bytes()).hexdigest() != result["images"][name]:
                    raise ValueError(f"Camera image mismatch: {name}")
                target = [box for kind, box in reference(key, n) if kind == "v"]
                if method == "COCO-1536":
                    boxes = [d[1:5] for d in original[name] if d[0] not in (0, 1, 3)
                             and d[5] >= cutoff and in_scope(d[1:5])]
                else:
                    resolution = method.split("-")[1]
                    boxes = [d[1:5] for d in result["predictions"][resolution][name]
                             if d[0] not in (7, 11) and d[5] >= cutoff and in_scope(d[1:5])]
                hits = len(compare(target, boxes, .5))
                counts.update(truth=len(target), predicted=len(boxes), matched=hits)
                output["samples"].setdefault(name, {})[method] = [len(target), len(boxes), hits]
        n, p, m = (counts[k] for k in ("truth", "predicted", "matched"))
        output["totals"][method] = dict(truth=n, predicted=p, matched=m,
                                         recall=round(m/n, 4) if n else None,
                                         precision=round(m/p, 4) if p else None)
    return output


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--method", choices=("full", "hybrid", "fine"), default="full")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--trafficmot", type=Path)
    parser.add_argument("--sample", choices=("middle","first"),default="middle")
    args = parser.parse_args()
    if args.trafficmot:
        result = trafficmot(args.trafficmot, args.output, method=args.method, sample=args.sample)
        for name, item in result["variants"].items():
            print(name, item["all"], item["by_class"])
        raise SystemExit
    report = evaluate(split=args.split, method=args.method, limit=args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(report["totals"])

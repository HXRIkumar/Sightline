"""Test a tighter field of view and choose one detector on the first recording only."""
from pathlib import Path
from time import perf_counter
import json
import os
import subprocess
import sys

WEIGHTS = {
    "yolo11l.pt": "9ebd0e09d59811db4b1d61e2bc6730649608b1ac47f8dd01e2da6bca7c20023f",
    "yolo11x.pt": "7bc158aa95c0ebfdd87f70f01653c1131b93e92522dbe15c228bcd742e773a24",
}
SERVER = "https://huggingface.co/Ultralytics/YOLO11/resolve/8b8ac7d1fae7468f85dbf89670dd66f41f485aab/"
BAND = (452, 1532)
SIDES = (960, 1280)
TRIALS = (.25, .35, .4, .5)


def get_model(name):
    from field_worker import sha
    subprocess.run(["curl", "--proto", "=https", "--proto-redir", "=https", "-fsSL", "--retry",
                    "2", "--max-time", "150", "--max-filesize", "114636239",
                    SERVER + name, "-o", name], check=True)
    if sha(name) != WEIGHTS[name]:
        raise ValueError("Incorrect network weights")


def search(item, trials):
    from .field_audit import score_frame, totals
    from .field_labels import ANNOTATIONS
    result = []
    for model, side, samples in trials:
        if model not in WEIGHTS or side not in SIDES or [n for n, *_ in samples] != list(ANNOTATIONS[item]):
            raise ValueError("Invalid calibration rows")
        mean = sum(ms for _, ms, _ in samples)/len(samples)
        for threshold in TRIALS:
            s = totals([score_frame(item, n, d, threshold) for n, _, d in samples])
            f1 = 2*s["matches"]/max(1, s["reference"]+s["predictions"])
            result.append(dict(model=model, side=side, score=threshold,
                               mean_ms=round(mean, 3), f1=round(f1, 5), **s))
    # Keep an allowance for decoding and tracking. Prefer a cheaper tie within 1 F1 point.
    eligible = [r for r in result if r["mean_ms"] <= 85.] or result
    best = max(r["f1"] for r in eligible)
    return min((r for r in eligible if r["f1"] >= best-.01),
               key=lambda x:(x["mean_ms"], -x["f1"])), result


def predict(net, image, side):
    from field_worker import COCO, MIN_SCORE
    import torch
    top, bottom = BAND
    torch.cuda.synchronize()
    start = perf_counter()
    output = net.predict(image[top:bottom], device=0, half=True, imgsz=side, rect=True,
                         classes=list(COCO), agnostic_nms=True, conf=MIN_SCORE,
                         verbose=False, max_det=180)[0]
    torch.cuda.synchronize()
    predict_ms = (perf_counter()-start)*1000
    if output.boxes.data.device.type != "cuda":
        raise RuntimeError("Expected predictions on GPU")
    det = []
    for a, b, c, d, p, k in output.boxes.data.cpu().numpy().tolist():
        if min(c-a, d-b) >= 2. and p >= MIN_SCORE:
            det.append([int(k), *(round(z, 2) for z in (a, b+top, c, d+top)), round(p, 5), []])
    return round(predict_ms, 3), round((perf_counter()-start)*1000, 3), det


def remote(trial):
    from field_worker import COCO, VERSION, MIN_SCORE, install, sha, write_chunk
    if trial:
        install()
    os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true", YOLO_VERBOSE="false",
                      YOLO_CONFIG_DIR=str(Path.cwd() / "settings"))
    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO
    if ultralytics.__version__ != VERSION or not torch.cuda.is_available():
        raise RuntimeError("Detector runtime changed")
    torch.manual_seed(317)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    manifest = json.loads(Path("config.json").read_text())
    videos = manifest["videos"]

    def model(name):
        if trial:
            get_model(name)
        if sha(name) != WEIGHTS[name]:
            raise ValueError("Weights changed")
        y = YOLO(name, task="detect")
        if any(y.names[k] != v for k,v in COCO.items()):
            raise ValueError("Expected COCO labels")
        return y

    def capture(video):
        if sha(video["filename"]) != video["sha256"]:
            raise ValueError("Input changed")
        cap = cv2.VideoCapture(video["filename"])
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS)-video["fps"]) > .01:
            raise ValueError("Wrong input format")
        return cap

    if trial:
        cap = capture(videos[0])
        frames = {}
        for n in range(max(manifest["sample"])+1):
            if not cap.grab():
                raise ValueError("Missing sample")
            if n in manifest["sample"]:
                frames[n] = cap.retrieve()[1]
        cap.release()
        outputs = []
        for name in WEIGHTS:
            net = model(name)
            for side in SIDES:
                for _ in range(4):
                    predict(net, next(iter(frames.values())), side)
                records = []
                for n, image in frames.items():
                    ms, _, det = predict(net, image, side)
                    records.append([n, ms, det])
                outputs.append([name, side, records])
                print(name, side, "probe ready", flush=True)
            del net
        Path("probe.json").write_text(json.dumps(outputs))
        return
    selected = manifest["selected"]
    name, side = selected["model"], selected["side"]
    net = model(name)
    report = dict(config=manifest, worker=sha(__file__), base=sha("field_worker.py"),
                  weights=sha(name), model=name, precision="FP16", min_score=MIN_SCORE, batch=1,
                  hardware=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                  ultralytics=VERSION, torch=str(torch.__version__), opencv=cv2.__version__,
                  warmup=5, runs=[])
    for video in videos:
        key = video["key"]
        cap = capture(video)
        job = dict(key=f"{key}-{side}", side=side, source=key, step=1, chunks=[])
        batch, first = [], 0
        torch.cuda.reset_peak_memory_stats()
        for n in range(video["count"]):
            ok, frame = cap.read()
            if not ok or list(frame.shape[:2]) != [video["height"], video["width"]]:
                raise ValueError("Truncated input")
            if not n:
                for _ in range(report["warmup"]):
                    predict(net, frame, side)
                t0 = perf_counter()
            batch.append([n, *predict(net, frame, side)])
            if len(batch) == 200:
                write_chunk(job, first, batch)
                first += len(batch)
                batch = []
        cap.release()
        write_chunk(job, first, batch)
        job.update(elapsed=perf_counter()-t0, frames=first+len(batch),
                   peak_mib=round(torch.cuda.max_memory_allocated()/2**20, 1))
        report["runs"].append(job)
        Path("results.json").write_text(json.dumps(report))
        print(job["key"], job["elapsed"], job["peak_mib"], flush=True)


def validate_focus(folder, meta, config):
    from .field_run import WORKER, rows, sha
    choice = config["selected"]
    side = choice["side"]
    if (meta["config"] != config or meta["worker"] != config["script"]
            or meta["base"] != sha(WORKER) or config["band"] != list(BAND)
            or meta["model"] != choice["model"] or meta["weights"] != WEIGHTS[choice["model"]]
            or side not in SIDES or not meta["cuda"] or meta["precision"] != "FP16"
            or [(r["source"], r["side"], r["step"]) for r in meta["runs"]]
            != [(v["key"], side, 1) for v in config["videos"]]):
        raise ValueError("Region experiment verification failed")
    for v in config["videos"]:
        for *_, det in rows(folder, meta, v["key"], side):
            if any(r[2] < BAND[0] or r[4] > BAND[1] for r in det):
                raise ValueError("Box outside detector field")


def launch():
    import tempfile
    from .field_run import (WORK, WORKER, allocated, only_one, stage, stage_public,
                            collect, command, get_file, ensure, sha, validate)
    from .field_labels import ANNOTATIONS
    from .field_audit import evaluate
    data, out = WORK/"market", WORK/"focus"
    out.mkdir(exist_ok=True, parents=True)
    base = json.loads((data/"config.json").read_text())
    validate(data, json.loads((data/"results.json").read_text()), base)
    config_path = out/"config.json"
    if (out/"results.json").exists():
        validate_focus(out, json.loads((out/"results.json").read_text()), json.loads(config_path.read_text()))
        return evaluate(out, check=False)
    if [v["key"] for v in base["videos"]] != ["blr3", "blr15"]:
        raise ValueError("Expected the two public market videos in order")
    for v in base["videos"]:
        if sha(ensure(v["key"])) != v["sha256"]:
            raise ValueError("Source differs from baseline")
    script = out/"field_focus.py"
    script.write_bytes(Path(__file__).read_bytes())
    config = dict(videos=base["videos"], sample=list(ANNOTATIONS["blr3"]), band=list(BAND),
                  script=sha(script), calibration="blr3", measure="blr15")
    config_path.write_text(json.dumps(config))
    with only_one() as state, tempfile.TemporaryDirectory(dir=out) as tmp, allocated(state) as session:
        local = Path(tmp)
        stage(session, local, [script, WORKER, config_path])
        for key in ("blr3", "blr15"):
            stage_public(session, local, key)
        def invoke(mode):
            command(session, local, "import subprocess,sys,hashlib,pathlib\n"
                    f"for p,h in {[(p.name,sha(p)) for p in (script,WORKER,config_path)]!r}:\n"
                    "    assert hashlib.sha256(pathlib.Path('/content/'+p).read_bytes()).hexdigest()==h\n"
                    f"subprocess.run([sys.executable,'-u','field_focus.py','{mode}'],"
                    "cwd='/content',check=True)", timeout=1100)
        invoke("sample")
        get_file(session, "probe.json", out/"probe.json")
        selected, table = search("blr3", json.loads((out/"probe.json").read_text()))
        print("Selected on recording 01 only", selected, flush=True)
        (out/"comparison.json").write_text(json.dumps(table, indent=2))
        config.update(selected=selected, resolutions=[[selected["side"], 1]])
        config_path.write_text(json.dumps(config))
        stage(session, local, [config_path])
        invoke("complete")
        collect(session, local, out, config, validate_focus)
    return evaluate(out, check=False)


if __name__ == "__main__":
    if __package__:
        launch()
    else:
        remote({"sample": True, "complete": False}[sys.argv[1]])

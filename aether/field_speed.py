"""Profile a complete causal camera pipeline with one frame in flight."""
import json
from hashlib import sha256
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from .field_worker import COCO, MIN_SCORE, MODEL_URL, VERSION, WHEEL_HASH, sha, write_chunk

MODEL = "yolo26s.pt"
DIGEST = "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b"
MODULES = ("__init__", "engine", "field_site", "field_tracks", "field_monitor",
           "field_worker", "field_speed")


def registration_evidence(fit):
    return [fit[0].round(10).tolist(),int(fit[1]),float(fit[2])] if fit is not None else None


def transform_digest(poses):
    return sha256(json.dumps(poses,allow_nan=False,separators=(",",":")).encode()).hexdigest()


def recorded_fits(job):
    from math import isfinite
    poses=job["registration"]
    if (len(poses)!=job["frames"] or poses.count(None)!=job["unregistered"]
            or transform_digest(poses)!=job["registration_sha256"]):
        raise ValueError("Registration log mismatch")
    for pose in poses:
        if pose is None:
            continue
        matrix, landmarks, residual=pose
        if (len(matrix)!=3 or any(len(row)!=3 or not all(map(isfinite,row)) for row in matrix)
                or matrix[2]!=[0.,0.,1.] or landmarks<16 or not isfinite(residual) or not 0<=residual<=4.):
            raise ValueError("Invalid camera pose")
    return dict(enumerate(poses))


def install():
    wheel = Path(f"ultralytics-{VERSION}-py3-none-any.whl")
    pip = [sys.executable, "-m", "pip", "--disable-pip-version-check"]
    subprocess.run(pip+["download", "--no-deps", "--only-binary", ":all:", "-q",
                        "ultralytics=="+VERSION], check=True)
    if sha(wheel) != WHEEL_HASH:
        raise ValueError("Wheel changed")
    subprocess.run(pip+["install", "-q", "--no-input", "--no-deps", str(wheel)], check=True)
    subprocess.run(["curl", "--proto", "=https", "--proto-redir", "=https", "-fsSL",
                    "--max-time", "120", "--retry", "2", "--max-filesize", "20422725",
                    MODEL_URL.rsplit("/", 1)[0]+"/"+MODEL, "-o", MODEL], check=True)
    if sha(MODEL) != DIGEST:
        raise ValueError("Unexpected weights")


def remote():
    install()
    os.environ.update(YOLO_AUTOINSTALL="false", YOLO_VERBOSE="false", YOLO_OFFLINE="true",
                      YOLO_CONFIG_DIR=str(Path.cwd()/"settings"))
    import cv2
    import numpy as np
    import torch
    import ultralytics
    from ultralytics import YOLO
    from .field_monitor import Monitor
    from .field_site import Registration, MARKET
    from .field_tracks import CameraTracks

    config = json.loads(Path("config.json").read_text())
    if ultralytics.__version__ != VERSION or "T4" not in torch.cuda.get_device_name():
        raise ValueError("Expected the pinned T4 environment")
    torch.manual_seed(317)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    net = YOLO(MODEL, task="detect")
    if any(net.names[k] != v for k, v in COCO.items()):
        raise ValueError("Unexpected class mapping")
    meta = dict(model=MODEL, weights=sha(MODEL), hardware=torch.cuda.get_device_name(),
                opencv=cv2.__version__, torch=str(torch.__version__), cuda=torch.version.cuda,
                ultralytics=ultralytics.__version__, precision="FP16", batch=1, warmup=5,
                config=config, runs=[], min_score=MIN_SCORE,
                timing="Sequential read to monitor output. Registration overlaps inference on the same frame. "
                       "Wall time includes loop overhead. Excludes setup, warmup, logging and rendering.")
    ref = np.load("reference.npy", allow_pickle=False)
    if sha("reference.npy") != config["reference"]:
        raise ValueError("Camera reference changed")
    for video in config["videos"]:
        if sha(video["filename"]) != video["sha256"]:
            raise ValueError("Video changed")
        for side, step in config["resolutions"]:
            job = dict(key=f"{video['key']}-{side}", source=video["key"], side=side,
                       step=step, chunks=[], frames=video["count"])
            top, bottom = config["crop"]

            def infer(frame):
                start = perf_counter()
                result = net.predict(frame[top:bottom], device=0, quantize=16, imgsz=side,
                                     classes=list(COCO), conf=MIN_SCORE, verbose=False, max_det=180)[0]
                if not result.boxes.data.is_cuda or not net.predictor.model.fp16:
                    raise RuntimeError("Expected half precision GPU inference")
                data = result.boxes.data.cpu().tolist()
                detected = [[int(k), round(a, 2), round(b+top, 2), round(c, 2), round(d+top, 2),
                             round(p, 5), []] for a,b,c,d,p,k in data if min(c-a,d-b) >= 2]
                return (perf_counter()-start)*1000, detected

            tracker, monitor = CameraTracks(MARKET), Monitor()
            reg = Registration(MARKET, ref, compact=config["registration"]=="compact")
            cap = cv2.VideoCapture(video["filename"], cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
            for _ in range(meta["warmup"]):
                infer(ref)
            torch.cuda.reset_peak_memory_stats()
            output, times, poses = [], [], []
            lost = 0
            with ThreadPoolExecutor(1) as pool:
                begin = perf_counter()
                for n, ts in enumerate(video["timestamps"]):
                    start = perf_counter()
                    ok, frame = cap.read()
                    if not ok or frame.shape[:2] != ref.shape[:2]:
                        raise ValueError(f"Bad input at {n}")
                    decoded = perf_counter()
                    fit = pool.submit(reg, frame)
                    ms, raw = infer(frame)
                    transform = registration_evidence(fit.result())
                    ready = perf_counter()
                    states = tracker.update(ts, raw, transform[0] if transform else None)
                    monitor.update(n, ts, states, transform is not None)
                    done = perf_counter()
                    lost += transform is None
                    poses.append(transform)
                    output.append([n, ms, (done-start)*1000, raw])
                    times.append([(decoded-start)*1000, ms, (ready-decoded)*1000,
                                  (done-ready)*1000, (done-start)*1000])
                job["elapsed"] = perf_counter()-begin
            if cap.grab() or len(output) != job["frames"]:
                raise ValueError("Timing and frame count differ")
            cap.release()
            monitor.close(n, ts)
            job.update(unregistered=lost, events=monitor.events, fps=len(output)/job["elapsed"],
                       registration=poses, registration_sha256=transform_digest(poses),
                       stages=["decode", "detect", "detect_with_registration", "track_decide", "total"],
                       milliseconds=np.round(times, 4).tolist(),
                       peak_mib=torch.cuda.max_memory_allocated()/1048576)
            for i in range(0, len(output), 200):
                write_chunk(job, i, output[i:i+200])
            print(job["key"], job["fps"], "fps", lost, "unregistered", flush=True)
            meta["runs"].append(job)
    Path("results.json").write_text(json.dumps(meta, allow_nan=False))


def validate_speed(folder, meta, config):
    from .field_run import CAMERAS, rows
    if (config != meta["config"] or meta["weights"] != DIGEST or meta["model"] != MODEL
            or "T4" not in meta["hardware"] or meta["precision"] != "FP16"
            or meta["ultralytics"] != VERSION or config["crop"] != [452, 1532]):
        raise ValueError("Unexpected speed experiment")
    expected = [(v["key"], s, v["count"]) for v in config["videos"] for s, _ in config["resolutions"]]
    if [(r["source"], r["side"], r["frames"]) for r in meta["runs"]] != expected:
        raise ValueError("Incomplete run list")
    for video in config["videos"]:
        if video["sha256"] != CAMERAS[video["key"]].digest:
            raise ValueError("Unrecognized camera input")
    for job in meta["runs"]:
        if job["step"] != 1 or job["elapsed"] <= 0 or job["unregistered"] == job["frames"]:
            raise ValueError("No full-rate measurement")
        if config.get("registration"):
            recorded_fits(job)
        for row, times in zip(rows(folder, meta, job["source"], job["side"]),
                              job["milliseconds"], strict=True):
            if abs(row[2]-times[-1]) > .001 or abs(sum(times[i] for i in (0,2,3))-row[2]) > .001:
                raise ValueError("Timing does not reconcile")


def compare_registration(folder, out):
    """Replay identical detections with two registrations on every decoded frame."""
    import cv2
    import numpy as np
    from .field import read_run, source
    from .field_audit import timing
    from .field_monitor import Monitor
    from .field_run import rows
    from .field_site import MARKET, Registration, project_many
    from .field_tracks import CameraTracks
    from .field_validation import exact_pairs

    meta=read_run(folder)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(848)
    cap=cv2.VideoCapture(str(source("blr3")))
    ref=cap.read()[1]
    cap.release()
    probes=MARKET.area().tolist()+[[540,960]]
    out.mkdir(exist_ok=False,parents=True)
    report=dict(opencv=cv2.__version__, source=sha(folder/"results.json"), tests={},
                timing="Local CPU registration only. Both variants receive the same source frame and detections.")
    for video in meta["config"]["videos"]:
        key=video["key"]
        cap=cv2.VideoCapture(str(source(key)),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
        engines=[(Registration(MARKET,ref,compact=c),CameraTracks(MARKET),Monitor()) for c in (False,True)]
        samples=[[],[]]
        tracks=[[],[]]
        drift=[]
        for n,_,_,detections in rows(folder,meta,key,960):
            ok,frame=cap.read()
            if not ok:
                raise ValueError("Short camera input")
            ts=video["timestamps"][n]
            for i in (n%2,1-n%2):
                reg,tracker,monitor=engines[i]
                start=perf_counter()
                fit=reg(frame)
                samples[i].append((perf_counter()-start)*1000)
                pose=fit[0].round(10).tolist() if fit else None
                tracks[i].append(pose)
                states=tracker.update(ts,detections,pose)
                monitor.update(n,ts,states,pose is not None)
            if all(t[-1] is not None for t in tracks):
                a,b=[project_many(t[-1],probes) for t in tracks]
                drift.append(float(np.linalg.norm(a-b,axis=1).max()))
        if cap.grab() or n+1!=video["count"]:
            raise ValueError("Registration comparison length mismatch")
        cap.release()
        tests=[]
        for i,(_,_,monitor) in enumerate(engines):
            monitor.close(n,ts)
            entry=dict(mode="compact" if i else "original",source_sha256=video["sha256"],
                       detector_weights=meta["weights"],side=960,events=monitor.events,
                       unregistered=tracks[i].count(None),frames=n+1,ms=timing(samples[i]),
                       mean_ms=round(float(np.mean(samples[i])),4))
            pose_file=out/f"{key}-{entry['mode']}.json"
            pose_file.write_text(json.dumps(tracks[i],allow_nan=False))
            entry["transforms"]=sha(pose_file)
            tests.append(entry)
        same=exact_pairs(*tests,slack=0.)
        shared_onsets=len({e["frame"] for e in tests[0]["events"]} & {e["frame"] for e in tests[1]["events"]})
        report["tests"][key]=dict(runs=tests, frame_max_shift_px=timing(drift) if drift else None,
                                   shared_onsets=shared_onsets,exact_id_frame=len(same),measured=len(drift))
        print(key,[(s["mode"],s["ms"],s["unregistered"],len(s["events"])) for s in tests],
              "shared frames",shared_onsets,"same IDs",len(same),report["tests"][key]["frame_max_shift_px"],flush=True)
    (out/"comparison.json").write_text(json.dumps(report,indent=2,allow_nan=False))


def launch(folder, *, compact=False):
    import cv2
    import numpy as np
    from .benchmark import allocated, only_one, command, upload
    from .field_run import collect, ensure, stage_public, WORK
    from .field_audit import evaluate
    from .field import read_run
    meta = read_run(WORK/"market")
    folder.mkdir(parents=True, exist_ok=False)
    cap = cv2.VideoCapture(str(ensure("blr3")))
    ok, ref = cap.read()
    cap.release()
    if not ok:
        raise ValueError("Missing site reference")
    bundle = folder/"source.zip"
    with TemporaryDirectory(dir=folder) as tmp:
        local = Path(tmp)
        np.save(local/"reference.npy", ref, allow_pickle=False)
        modules = [Path(__file__).with_name(m+".py") for m in MODULES]
        config = dict(profile="sequential", videos=meta["config"]["videos"],
                      registration="compact" if compact else "original", camera_reference=sha(ensure("blr3")),
                      resolutions=[[768,1],[960,1]], crop=[452,1532],
                      modules={p.name:sha(p) for p in modules}, reference=sha(local/"reference.npy"))
        (folder/"config.json").write_text(json.dumps(config))
        with ZipFile(bundle, "w") as z:
            for p in modules:
                z.write(p, "aether/"+p.name)
            z.write(folder/"config.json", "config.json")
        with only_one() as state, allocated(state) as session:
            upload(session, bundle, "content/source.zip")
            from .field_run import stage
            stage(session, local, [local/"reference.npy"])
            for v in config["videos"]:
                stage_public(session, local, v["key"])
            code = ("import pathlib, hashlib, sys, subprocess, zipfile\n"
                    "p=pathlib.Path('/content/source.zip')\n"
                    f"assert hashlib.sha256(p.read_bytes()).hexdigest()=={sha(bundle)!r}\n"
                    "with zipfile.ZipFile(p) as z: z.extractall('/content')\n"
                    "subprocess.run([sys.executable,'-u','-m','aether.field_speed','--worker'],"
                    "cwd='/content',check=True)")
            command(session, local, code, timeout=1200)
            collect(session, local, folder, config, validate_speed)
    evaluate(folder)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        remote()
    elif len(sys.argv)==4 and sys.argv[1]=="--compare-registration":
        compare_registration(Path(sys.argv[2]),Path(sys.argv[3]))
    elif len(sys.argv)==3 and sys.argv[1]=="--compact":
        launch(Path(sys.argv[2]),compact=True)
    elif len(sys.argv) == 2:
        launch(Path(sys.argv[1]))
    else:
        raise SystemExit("Specify a fresh output directory")

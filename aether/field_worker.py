"""One-frame-at-a-time segmentation on a disposable CUDA runtime."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

VERSION = "8.4.238"
WHEEL_HASH = "1bababfeeeea6d8218d469eb8e3621d7f0364098fab20f482da0a15e658058f1"
MODEL = "yolo26m-seg.pt"
MODEL_SHA = "16b636f04e8fb6a325b3370f22dc5e5535ff473e384f4d041fd28d788f6ee9f5"
MODEL_URL = "https://huggingface.co/Ultralytics/YOLO26/resolve/070ac3c51435984d992ba92eb3f234daf4e4500d/" + MODEL
MIN_SCORE = .14
COCO = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def sha(path):
    with Path(path).open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def install():
    wheel = Path("ultralytics-" + VERSION + "-py3-none-any.whl")
    packages = [sys.executable, "-m", "pip", "--disable-pip-version-check"]
    subprocess.run(packages + ["download", "--no-deps", "--only-binary", ":all:", "-q",
                               "ultralytics==" + VERSION], check=True)
    if sha(wheel) != WHEEL_HASH:
        raise ValueError("Wheel changed")
    subprocess.run(packages + ["install", "-q", "--no-input", "--no-deps", str(wheel)], check=True)
    subprocess.run(["curl", "--proto", "=https", "--proto-redir", "=https", "-fsSL", "--retry",
                    "2", "--max-time", "175", "--max-filesize", "54750385", MODEL_URL, "-o", MODEL],
                   check=True)
    if sha(MODEL) != MODEL_SHA:
        raise ValueError("Unexpected weights")


def write_chunk(job, first, batch, folder=Path(".")):
    if not batch:
        return
    file = folder / f"{job['key']}-{first:06}.json.gz"
    raw = json.dumps(batch, allow_nan=False, separators=(",", ":")).encode()
    file.write_bytes(gzip.compress(raw, compresslevel=3, mtime=0))
    if file.stat().st_size > 4_900_000:
        raise ValueError("Reduce shard duration")
    job["chunks"].append([file.name, sha(file), len(batch)])
    print(job["key"], first + len(batch), "frames", flush=True)


def run(manifest):
    os.environ.update(YOLO_AUTOINSTALL="false", YOLO_VERBOSE="false", YOLO_OFFLINE="true",
                      YOLO_CONFIG_DIR=str(Path.cwd() / "settings"))
    import torch
    import torchvision
    import cv2
    import numpy as np
    import ultralytics
    from ultralytics import YOLO
    if ultralytics.__version__ != VERSION or sha(MODEL) != MODEL_SHA:
        raise RuntimeError("Unexpected detector")
    if not torch.cuda.is_available():
        raise RuntimeError("Expected CUDA")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(317)
    torch.backends.cudnn.benchmark = False
    model = YOLO(MODEL, task="segment")
    if any(model.names[i] != label for i, label in COCO.items()):
        raise ValueError("Unexpected model classes")
    meta = dict(config=manifest, worker=sha(Path(__file__)), weights=MODEL_SHA, model=MODEL,
                hardware=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                python=platform.python_version(), opencv=cv2.__version__, ultralytics=VERSION,
                precision="FP16", batch=1, min_score=MIN_SCORE, warmup=5, runs=[])
    print(meta["hardware"], torch.__version__, ultralytics.__version__, MODEL, flush=True)

    def predict(frame, side, contours):
        torch.cuda.synchronize()
        start = perf_counter()
        result = model.predict(frame, device=0, half=True, imgsz=side, rect=True,
                               classes=list(COCO), conf=MIN_SCORE, verbose=False, max_det=180)[0]
        torch.cuda.synchronize()
        infer = perf_counter()
        if result.boxes.data.device.type != "cuda":
            raise RuntimeError("Detector left GPU")
        boxes = result.boxes.data.cpu().numpy()
        masks = result.masks.xy if contours and result.masks is not None else None
        rows = []
        for idx, (x0, y0, x1, y1, conf, kind) in enumerate(boxes):
            if min(x1-x0, y1-y0) < 2:
                continue
            poly = []
            if masks is not None and len(masks[idx]) >= 3:
                shape = cv2.approxPolyDP(masks[idx], max(1.6, .012 * min(x1-x0, y1-y0)), True)
                if len(shape) > 42:
                    shape = shape[np.linspace(0, len(shape)-1, 42, dtype=int)]
                if len(shape) >= 3:
                    poly = np.rint(shape).astype(int).ravel().tolist()
            rows.append([int(kind), *(round(float(z), 2) for z in (x0, y0, x1, y1)),
                         round(float(conf), 5), poly])
        return [round((infer-start)*1000, 3), round((perf_counter()-start)*1000, 3), rows]

    for video in manifest["videos"]:
        key, filename = video["key"], video["filename"]
        if sha(filename) != video["sha256"]:
            raise ValueError("Video checksum mismatch")
        for side, step in manifest["resolutions"]:
            capture = cv2.VideoCapture(filename)
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            if not capture.isOpened() or abs(fps-video["fps"]) > .01:
                raise ValueError("Unexpected camera rate")
            job = dict(key=f"{key}-{side}", side=side, step=step, source=key, chunks=[])
            torch.cuda.reset_peak_memory_stats()
            batch = []
            first = index = 0
            began = None
            while index < video["count"] and capture.grab():
                if index % step == 0:
                    ok, frame = capture.retrieve()
                    if not ok or list(frame.shape[:2]) != [video["height"], video["width"]]:
                        raise ValueError(f"Decode failed at {index}")
                    if index == 0:
                        for _ in range(meta["warmup"]):
                            predict(frame, side, True)
                        began = perf_counter()
                    batch.append([index, *predict(frame, side, True)])
                    if len(batch) == 200:
                        write_chunk(job, first, batch)
                        first += len(batch)
                        batch = []
                index += 1
            capture.release()
            if index != video["count"] or not began:
                raise ValueError(f"Truncated video at {index}")
            write_chunk(job, first, batch)
            job.update(elapsed=perf_counter()-began, frames=first+len(batch),
                       peak_mib=round(torch.cuda.max_memory_allocated()/2**20, 1))
            meta["runs"].append(job)
            Path("results.json").write_text(json.dumps(meta))
            print(job["key"], round(job["elapsed"], 2), "s", job["peak_mib"], "MiB", flush=True)


if __name__ == "__main__":
    install()
    run(json.loads(Path("config.json").read_text()))

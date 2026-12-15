"""Run a local camera file through YOLO26 on CPU. Only public model weights are fetched."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .detector import letterbox
from .field_run import CACHE, describe
from .field_worker import COCO, MIN_SCORE, sha
from .media import download

WEIGHTS = "https://huggingface.co/EdgeFirst/yolo26-det/resolve/1f764994a8805b5531c04c34dd4d7ded8a3bc864/onnx/yolo26m-det-fp32-end2end.onnx"
DIGEST = "9ad71428987be89826d1302788359c8767fe282d82e143ba7b38c97604013adb"


class LocalModel:
    def __init__(self, threads=3, path=None):
        import onnxruntime as ort
        path = path or CACHE / "yolo26m.onnx"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            raw = download(WEIGHTS, 81_970_134)
            import hashlib
            if hashlib.sha256(raw).hexdigest() != DIGEST:
                raise ValueError("Unexpected detector weights")
            path.write_bytes(raw)
        if sha(path) != DIGEST:
            raise ValueError("Wrong model")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.net = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        if self.net.get_inputs()[0].shape != [1, 3, 640, 640]:
            raise ValueError("Expected one 640-pixel input")
        self.input = self.net.get_inputs()[0].name

    def predict(self, frame):
        rgb, transform = letterbox(frame)
        out = self.net.run(None, {self.input: rgb})[0]
        return decode(out, transform, frame.shape[:2])


def decode(output, transform, shape):
    if output.shape != (1, 300, 6) or not np.isfinite(output).all():
        raise ValueError("Detector did not return the expected detections")
    x, y, sx, sy = transform
    height, width = shape
    results = []
    for x0, y0, x1, y1, score, kind in output[0]:
        if score < MIN_SCORE or kind not in COCO:
            continue
        if score > 1 or max(x0, y0, x1, y1) > 1.2:
            raise ValueError("Unexpected model scaling")
        p = [max(0., (x0*640-x)/sx), max(0., (y0*640-y)/sy),
             min(width, (x1*640-x)/sx), min(height, (y1*640-y)/sy)]
        if min(p[2]-p[0], p[3]-p[1]) >= 2:
            results.append([int(kind), *(round(float(q), 2) for q in p), round(float(score), 5), []])
    return results


def run(path, folder, key="local", step=1, threads=3):
    import cv2
    import onnxruntime
    if not 1 <= step <= 10 or not 1 <= threads <= 8:
        raise ValueError("Invalid thread count or sample period")
    cv2.setNumThreads(1)
    info = describe(path, key)
    if step/info["fps"] > .20:
        raise ValueError("Use at least 5 observations per second")
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "results.json").exists():
        raise FileExistsError("Choose a new local output folder")
    capture = cv2.VideoCapture(str(path))
    model = LocalModel(threads)
    from .field_worker import write_chunk
    job = dict(key=f"{key}-640", source=key, side=640, step=step, chunks=[])
    meta = dict(config=dict(videos=[info], resolutions=[[640, step]]), runs=[job],
                model="YOLO26m COCO", weights=DIGEST, hardware="CPU", threads=threads,
                precision="FP32", opencv=cv2.__version__, onnxruntime=onnxruntime.__version__)
    first = 0
    counts = Counter()
    chunk = []
    start = perf_counter()
    try:
        for n in range(info["count"]):
            if not capture.grab():
                raise ValueError("Incomplete video")
            if n % step:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                raise ValueError("Invalid frame")
            t = perf_counter()
            obs = model.predict(frame)
            dt = round((perf_counter()-t)*1000, 4)
            counts.update(COCO[k] for k, *_, p, contour in obs if p >= .4)
            chunk.append([n, dt, dt, obs])
            if len(chunk) == 200:
                write_chunk(job, first, chunk, folder)
                first += len(chunk)
                chunk = []
        write_chunk(job, first, chunk, folder)
    finally:
        capture.release()
    job.update(elapsed=perf_counter()-start, frames=first+len(chunk))
    (folder / "results.json").write_text(json.dumps(meta))
    print(job["frames"], "frames", round(job["elapsed"], 3), "s. Raw boxes at 0.4", dict(counts))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--threads", type=int, default=3)
    opts = parser.parse_args()
    run(opts.input, opts.out, step=opts.step, threads=opts.threads)


if __name__ == "__main__":
    main()

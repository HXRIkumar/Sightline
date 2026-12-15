"""Run each inference mode in its own process on the remote VM."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys

MODEL = Path("detector.onnx")
HARDWARE = Path("hardware.json")


def hardware():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Colab has no CUDA device")
    gpu = torch.cuda.get_device_name(0)
    cuda = torch.version.cuda
    if "T4" not in gpu:
        raise RuntimeError(f"Expected the requested T4, received {gpu}")
    return dict(device=gpu, cuda=cuda, torch=str(torch.__version__), python=sys.version.split()[0])


def bootstrap():
    spec = hardware()
    print("Hardware",spec,flush=True)
    major = spec["cuda"].split(".")[0]
    version = {"12":"1.24.4","13":"1.30.0"}.get(major)
    if version is None:
        raise RuntimeError("Unsupported CUDA version")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check",
                    "--target", "runtime", "--no-deps", f"onnxruntime-gpu=={version}"],check=True)
    from .detector import MODEL_URL, verify_model
    if not MODEL.exists():
        subprocess.run(["curl","-fsSL","--max-time","100","--retry","2",
                        "--max-filesize","40000000", "-o", str(MODEL), MODEL_URL],check=True)
    verify_model(MODEL)
    print("Ready for CUDA verification",flush=True)


def confirm():
    spec = hardware()
    import cv2
    import numpy as np
    import onnxruntime as ort
    import scipy
    from .detector import MODEL_ID, MODEL_SHA, REVISION, verify_cuda
    if not hasattr(cv2.dnn,"NMSBoxesBatched"):
        raise RuntimeError("OpenCV 4.8 or later is needed")
    spec.update(verify_cuda(MODEL))
    spec.update(model=MODEL_ID, revision=REVISION, modelSha=MODEL_SHA, runtime=ort.__version__,
                numpy=np.__version__, scipy=scipy.__version__, opencv=cv2.__version__)
    HARDWARE.write_text(json.dumps(spec))
    print("Verified",json.dumps(spec),flush=True)


def run(key, mode, budget, count, signature, threshold):
    hardware()
    from .detector import Detector
    from .pipeline import process
    scene = json.loads(Path(key+".json").read_text())
    video = Path(key+".mp4")
    if hashlib.sha256(video.read_bytes()).hexdigest() != scene["sha256"]:
        raise ValueError("Uploaded video differs from the local input")
    detector = Detector(MODEL,video,scene)
    try:
        report = process(scene,mode,int(budget),int(count),detector=detector,threshold=float(threshold))
    finally:
        detector.video.release()
    if not report["metrics"]["observations"]:
        raise RuntimeError("No detections. Check model preprocessing and source frames.")
    report.update(scene=key,sha256=scene["sha256"],signature=signature,threshold=float(threshold),
                  hardware=json.loads(HARDWARE.read_text()))
    report["metrics"]["peakRssMiB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1)
    payload = json.dumps(report,allow_nan=False,separators=(",",":")).encode()
    temp = Path(mode+".part")
    temp.write_bytes(gzip.compress(payload,compresslevel=4))
    temp.replace(mode+".json.gz")
    print(key,mode,report["metrics"],flush=True)


if __name__ == "__main__":
    if sys.platform != "linux" or not os.path.isdir("/content"):
        raise SystemExit("Use python3 -m aether benchmark to run this on Colab.")
    action = sys.argv[1]
    if action == "bootstrap":
        bootstrap()
    elif action == "confirm":
        confirm()
    elif action == "run":
        run(*sys.argv[2:])
    else:
        raise SystemExit("Unknown remote command")

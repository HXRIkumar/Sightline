"""VisDrone YOLO11 inference for the Colab T4 worker."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .engine import Detection

REVISION = "d370ae5666e04330073575f709306c67d4c55d3b"
MODEL_ID = "EdgeFirst/visdrone-yolo11-det"
MODEL_SHA = "3444a22653c9f8eba34a79ab3f18b2c46138d4d6b826f0786f9ca882d3e43bca"
MODEL_URL = (f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/"
             "640/onnx/visdrone-yolo11s-det-fp32-640.onnx")
SIDE = 640
LOW_SCORE = 0.11
CUDA = "CUDAExecutionProvider"


def verify_model(path):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != MODEL_SHA:
        raise ValueError("Unexpected detector checksum. Check the model revision.")


def load_model(path, profile=False):
    import onnxruntime as ort
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    verify_model(path)
    if CUDA not in ort.get_available_providers():
        raise RuntimeError("ONNX Runtime lacks CUDA support")
    options = ort.SessionOptions()
    options.enable_profiling = profile
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    model = ort.InferenceSession(str(path), sess_options=options,
                                 providers=[CUDA, "CPUExecutionProvider"])
    model.disable_fallback()
    if model.get_providers()[0] != CUDA:
        raise RuntimeError("CUDA provider initialization failed. Check the Colab runtime.")
    if model.get_inputs()[0].shape != [1, 3, SIDE, SIDE]:
        raise ValueError(f"Unhandled model input {model.get_inputs()[0].shape}")
    return model


def verify_cuda(path):
    model = load_model(path, profile=True)
    data = np.zeros((1, 3, SIDE, SIDE), dtype=np.float32)
    result = model.run(None, {model.get_inputs()[0].name: data})
    filename = model.end_profiling()
    events = json.loads(Path(filename).read_text())
    accelerated = [e["name"] for e in events if e.get("args", {}).get("provider") == CUDA]
    if not accelerated or not any("conv" in name.lower() for name in accelerated):
        raise RuntimeError("CUDA profiling failed to confirm model convolution on the GPU")
    if len(result) != 1 or result[0].shape != (1,14,8400):
        raise ValueError(f"Unsupported model output {[r.shape for r in result]}")
    return {"cudaNodes":len(accelerated), "output":list(result[0].shape)}


def letterbox(image):
    import cv2
    height, width = image.shape[:2]
    scale = min(SIDE / height, SIDE / width)
    w, h = round(width*scale), round(height*scale)
    left, top = (SIDE-w)//2, (SIDE-h)//2
    buffer = np.full((SIDE,SIDE,3),114,dtype=np.uint8)
    buffer[top:top+h,left:left+w] = cv2.resize(image, (w,h), interpolation=cv2.INTER_LINEAR)
    rgb = buffer[:,:,::-1].transpose(2,0,1)
    tensor = np.ascontiguousarray(rgb[None], dtype=np.float32)
    tensor *= 1/255
    return tensor, (left,top,w/width,h/height)


def decode(output, transform, crop, owner):
    if output.shape != (1,14,8400) or not np.isfinite(output).all():
        raise ValueError(f"Invalid detector output {output.shape}")
    predictions = output[0].T
    labels = predictions[:,4:]
    scores = labels.max(axis=1)
    if scores.max() > 1.0001 or labels.min() < -.0001:
        raise ValueError("Expected class probabilities in the range [0, 1]")
    mask = scores >= LOW_SCORE
    boxes = predictions[mask,:4].copy()
    if not len(boxes):
        return []
    if np.max(predictions[:,:2]) < 2:
        boxes *= SIDE
    left,top,sx,sy = transform
    x0,y0,x1,y1 = crop
    boxes[:,0] -= left
    boxes[:,1] -= top
    boxes /= [sx,sy,sx,sy]
    centers = boxes[:,:2] + [x0,y0]
    low = np.maximum(centers - boxes[:,2:]/2, [x0,y0])
    high = np.minimum(centers + boxes[:,2:]/2, [x1,y1])
    sizes = high - low
    # The halo supplies context. Only one tile owns any given center.
    valid = ((centers >= owner[:2]) & (centers < owner[2:]) & (sizes >= 2)).all(axis=1)
    if not valid.any():
        return []
    xywh = np.column_stack((low[valid],sizes[valid]))
    kinds = labels[mask][valid].argmax(axis=1) + 1
    confidences = scores[mask][valid]
    import cv2
    selected = cv2.dnn.NMSBoxesBatched(xywh.tolist(), confidences.tolist(), kinds.tolist(),
                                       LOW_SCORE, .52)
    return [Detection(int(kinds[i]),tuple(xywh[i]),float(confidences[i]))
            for i in np.asarray(selected).ravel()]


class Detector:
    def __init__(self, path, video, scene):
        import cv2
        cv2.setNumThreads(1)
        self.model = load_model(path)
        self.name = self.model.get_inputs()[0].name
        self.shape = (scene["height"],scene["width"])
        self.video = cv2.VideoCapture(str(video))
        if not self.video.isOpened():
            raise RuntimeError("Cannot open input video")
        self.calls = 0
        for _ in range(5):
            self.model.run(None, {self.name:np.zeros((1,3,SIDE,SIDE),dtype=np.float32)})

    def frame(self):
        valid, frame = self.video.read()
        if not valid or frame.shape[:2] != self.shape:
            raise ValueError("Unexpected frame dimensions or premature end of video")
        return frame

    def detect(self, frame, grid, scan):
        self.phase_ms = dict(preprocess=0.,inference=0.,decodeBoxes=0.)
        bounds = (0,0,grid.width,grid.height)
        regions = [(bounds,bounds)] if scan.global_pass else []
        regions.extend((grid.crops[i],grid.tiles[i]) for i in scan.cells)
        for crop,owner in regions:
            x,y,x1,y1 = crop
            start = perf_counter()
            data, transform = letterbox(frame[y:y1,x:x1])
            ready = perf_counter()
            output, = self.model.run(None,{self.name:data})
            predicted = perf_counter()
            self.calls += 1
            boxes = decode(output,transform,crop,owner)
            end = perf_counter()
            self.phase_ms["preprocess"] += (ready-start)*1000
            self.phase_ms["inference"] += (predicted-ready)*1000
            self.phase_ms["decodeBoxes"] += (end-predicted)*1000
            yield from boxes

"""Single-image detector study for one Colab runtime. The archive contains data only."""
from hashlib import sha256
import json
from pathlib import Path
import platform
import re
import sys
from time import perf_counter
from zipfile import ZipFile


def flow_check(images, seeds, step):
    import numpy as np
    import cv2
    center=np.array(seeds,np.float32)
    offsets=np.array([(a*step,b*step) for a in (-1,0,1) for b in (-1,0,1)],np.float32)
    valid=np.ones(len(center),bool)
    frames=[seeds]
    settings=dict(winSize=(23,23),maxLevel=2,
                  criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,24,.02))
    for before,after in zip(images,images[1:]):
        p=(center[:,None,:]+offsets).reshape(-1,1,2)
        q,forward,_=cv2.calcOpticalFlowPyrLK(before,after,p,None,**settings)
        r,reverse,_=cv2.calcOpticalFlowPyrLK(after,before,q,None,**settings)
        good=((forward[:,0]>0)&(reverse[:,0]>0)&(np.max(np.abs(p-r),axis=(1,2))<1.)).reshape(-1,9)
        velocity=(q-p).reshape(-1,9,2)
        for j in range(len(valid)):
            if not valid[j]:
                continue
            vec=velocity[j,good[j]]
            if len(vec)<4:
                valid[j]=False
                continue
            agreement=np.linalg.norm(vec-np.median(vec,axis=0),axis=1)<2.5
            if agreement.sum()<4:
                valid[j]=False
                continue
            center[j]+=np.median(vec[agreement],axis=0)
            x,y=center[j]
            valid[j]=0<=x<after.shape[1] and 0<=y<after.shape[0]
        frames.append([[round(float(x),2),round(float(y),2)] if ok else None
                       for (x,y),ok in zip(center,valid)])
    return frames


def process(archive, checksum, destination):
    import cv2
    import numpy as np
    import torch
    import torchvision
    from torchvision.models.detection import (
        FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2,
    )
    if sha256(archive.read_bytes()).hexdigest() != checksum:
        raise ValueError("Transfer checksum mismatch")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required. The runtime is CPU-only.")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(272)
    device = torch.cuda.get_device_name()
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    if weights.meta["categories"][1] != "person":
        raise ValueError("Unexpected categories")
    print("Loading", weights.name, "on", device, flush=True)
    model = fasterrcnn_resnet50_fpn_v2(weights=weights, min_size=600, max_size=960,
                                      box_score_thresh=.15, progress=False).eval().cuda()
    checkpoint = Path(torch.hub.get_dir())/"checkpoints"/weights.url.split("/")[-1]
    digest = sha256(checkpoint.read_bytes()).hexdigest()
    if not digest.startswith("dd69338a"):
        raise ValueError("Model weights changed")
    result = dict(schema=1, hardware=device, cuda=torch.version.cuda, torch=str(torch.__version__),
                  torchvision=str(torchvision.__version__), python=platform.python_version(),
                  opencv=cv2.__version__, model=weights.url, model_sha256=digest, input=checksum,
                  batch=1, warmup=6, min_size=600, max_size=960, person_id=1, min_score=.15,
                  memory_mib={}, tracks={}, results={})

    def tensor(bgr):
        if bgr is None or bgr.shape not in ((600,960,3),(540,960,3)):
            raise ValueError("Image dimensions changed")
        rgb = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return rgb.permute(2, 0, 1).cuda().float().div_(255.)

    def run(x, precision):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        with torch.autocast("cuda", dtype=torch.float16, enabled=precision == "amp"):
            y = model([x])[0]
        torch.cuda.synchronize()
        ms = 1e3*(perf_counter()-start)
        allocated = torch.cuda.max_memory_allocated() / (1024**2)
        if not (torch.isfinite(y["boxes"]).all() and torch.isfinite(y["scores"]).all()):
            raise ValueError("Nonfinite output")
        keep = y["labels"] == 1
        scores = y["scores"][keep].float().cpu().tolist()
        boxes = y["boxes"][keep].float().cpu().tolist()
        return {"ms":round(ms, 4), "mib":round(allocated,2),
                "people":[[*(round(c,2) for c in box),round(p,7)] for box,p in zip(boxes,scores)]}

    warmed = set()

    def score(key, bgr):
        x = tensor(bgr)
        shape = tuple(x.shape)
        if shape not in warmed:
            for _ in range(result["warmup"]):
                for mode in ("fp32","amp"):
                    run(x,mode)
            warmed.add(shape)
            print("Warmed", shape, flush=True)
        i = len(result["results"])
        modes = ("fp32","amp") if i%2==0 else ("amp","fp32")
        if key in result["results"]:
            raise ValueError("Duplicate key "+key)
        result["results"][key] = {mode:run(x,mode) for mode in modes}
        if i%50 == 0:
            print("Scored",i+1,"frames",flush=True)

    with ZipFile(archive) as data, torch.inference_mode():
        spec = json.loads(data.read("spec.json"))
        for key in spec["frames"]:
            raw = np.frombuffer(data.read(key+".jpg"),np.uint8)
            score(key, cv2.imdecode(raw,cv2.IMREAD_COLOR))
        for name, meta in spec["clips"].items():
            if not re.fullmatch(r"(car|drone|roadside)", name):
                raise ValueError(name)
            path = Path(name+".mp4")
            path.write_bytes(data.read(name+".mp4"))
            stream = cv2.VideoCapture(str(path))
            sequence=[]
            seed=meta.get("seed")
            try:
                if not stream.isOpened():
                    raise IOError("Cannot open "+name)
                for i in range(meta["count"]):
                    ok, image = stream.read()
                    if not ok:
                        raise IOError("Decode failure in "+name)
                    score(f"{name}/{i}",image)
                    if seed and seed["index"]<=i<=seed["index"]+24:
                        sequence.append(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY))
                if stream.read()[0]:
                    raise ValueError("Unaccounted frames in "+name)
            finally:
                stream.release()
            if seed:
                if len(sequence)!=25:
                    raise ValueError("Missing tracking frames")
                result["tracks"][name]=flow_check(sequence,seed["points"],seed["step"])
            print("Completed", name, flush=True)
    for mode in ("fp32","amp"):
        result["memory_mib"][mode] = max(x[mode]["mib"] for x in result["results"].values())
    destination.write_text(json.dumps(result,separators=(",",":"),allow_nan=False))
    print("Passed",len(result["results"]),"paired frames",flush=True)


if __name__ == "__main__":
    process(Path("frames.zip"),sys.argv[1],Path("result.json"))

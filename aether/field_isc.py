"""Read selected public USDOT intersection validation files using the original ZIP index."""
from argparse import ArgumentParser
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile
from zoneinfo import ZoneInfo
import csv
import io
import json
import re
import zlib

import numpy as np

from .field_decision import interval
from .field_monitor import Monitor, PREDICTORS
from .field_tracks import State, smooth
from .field_run import CACHE
from .media import Section, check, digest, download


URL = "https://data.transportation.gov/download/j58q-ymi4/application/x-zip-compressed"
DOI = "https://doi.org/10.21949/1404202"
START = 28642392798
SIZE = 28642566098
INDEX_SHA = "55e8630c4aff5706d35ac6d196f3e065d4b6fbaf667051de3dadbb41381e9d8d"
LABELS = "conflict_no_conflict_labels_all_validation_runs.csv"
DATA = CACHE/"isc"
ROAD_WIDTH = 6.64


def index(folder):
    path=folder/"central.bin"
    if path.exists():
        return check(path.read_bytes(),INDEX_SHA)
    old=[CACHE/f"usdot-isc.{name}" for name in ("central","tail")]
    if all(p.exists() for p in old):
        data=b"".join(p.read_bytes() for p in old)
    else:
        data=download(URL,SIZE-START,(START,SIZE))
    check(data,INDEX_SHA)
    path.write_bytes(data)
    return data


def member(data, name, destination, limit=1_000_000):
    with ZipFile(Section(START,data)) as archive:
        item=archive.getinfo(name)
        if not 0<item.file_size<=limit or not 0<item.compress_size<=limit:
            raise ValueError("Member outside download budget")
        if destination.exists():
            contents=destination.read_bytes()
        else:
            lo=item.header_offset
            hi=min((i.header_offset for i in archive.infolist() if i.header_offset>lo),default=START)
            if not 0 < hi-lo <= limit+4096:
                raise ValueError("Unbounded ZIP range")
            front=CACHE/"usdot-isc.start"
            if front.exists() and hi<=front.stat().st_size:
                batch=front.read_bytes()[lo:hi]
            else:
                batch=download(URL,hi-lo,(lo,hi))
            archive.fp=Section(lo,batch)
            contents=archive.read(item)
        if len(contents)!=item.file_size or zlib.crc32(contents)!=item.CRC:
            raise ValueError("Invalid public validation member "+name)
        if not destination.exists():
            temporary=destination.with_suffix(destination.suffix+".part")
            temporary.write_bytes(contents)
            temporary.replace(destination)
        return contents


def prepare(folder=DATA):
    folder.mkdir(parents=True,exist_ok=True)
    data=index(folder)
    lab=member(data,LABELS,folder/"labels.csv")
    labels=list(csv.DictReader(io.StringIO(lab.decode("utf-8-sig"))))
    runs={r["Run ID"]:r["Conflict_No_Conflict_Label"] for r in labels}
    if (len(runs)!=41 or len(labels)!=41 or set(runs.values())!={"conflict","no conflict"}
            or any(not re.fullmatch(r"Run_[0-9]+",key) for key in runs)):
        raise ValueError("Unexpected validation split")
    def fetch(key):
        file=key+"_GT.csv"
        raw=member(data,key+"/"+file,folder/file)
        print(key,len(raw),"bytes",flush=True)
        return key,dict(file=file,sha256=digest(raw),conflict=runs[key]=="conflict")
    with ThreadPoolExecutor(3) as pool:
        inventory=dict(pool.map(fetch,sorted(runs)))
    manifest=dict(source=DOI, archive_sha256_index=INDEX_SHA, labels=digest(lab), runs=inventory,
                  scope="Controlled road-user trials. Binary labels cover entire runs, with no event timestamp.")
    target=folder/"index.json"
    if target.exists():
        if json.loads(target.read_text())!=manifest:
            raise ValueError("Validation inventory changed")
    else:
        target.write_text(json.dumps(manifest,indent=2))
    return manifest


def camera(key, folder=DATA):
    if key not in json.loads((folder/"index.json").read_text())["runs"]:
        raise ValueError("Run is absent from validation split")
    data=index(folder)
    paths=[]
    for suffix in ("_frame-timing.csv",".mp4"):
        file="VisualCamera6_"+key+suffix
        path=folder/file
        member(data,key+"/"+file,path,limit=115_000_000 if suffix==".mp4" else 1_000_000)
        paths.append(path)
    print(key,paths[-1].stat().st_size,flush=True)
    return paths


def reference(spec,folder=DATA):
    raw=check((folder/spec["file"]).read_bytes(),spec["sha256"])
    table=csv.reader(io.StringIO(raw.decode("utf-8-sig")))
    names=next(table)
    suffixes=("xctr","yctr","zctr","xlen","ylen","zlen","xrot","yrot","zrot")
    actors=[name.removesuffix("_xctr") for name in names[1::9]]
    # Repeated column names are distinct actors, so dictionary readers would drop tracks.
    if (names!=["Time"]+[f"{a}_{s}" for a in actors for s in suffixes] or
            any(a!="Passenger_Vehicle" and not a.startswith("VRU_") for a in actors)):
        raise ValueError("Unknown road user or pose format")
    values=np.array([[float(z) if z else np.nan for z in line] for line in table])
    times=values[:,0]
    poses=values[:,1:].reshape(len(times),len(actors),9)
    if (not np.isfinite(times).all() or not np.all(np.diff(times)>0) or
            np.any(~np.isfinite(poses).all(2) & ~np.isnan(poses).all(2)) or
            np.any(poses[:,:,3:6]<=0)):
        raise ValueError("Damaged trajectory or timestamp")
    return actors,times,poses


def timestamps(file):
    zone=ZoneInfo("America/New_York")
    with file.open(newline="") as f:
        table=list(csv.DictReader(f))
    if any(int(r["Image_number"])!=i for i,r in enumerate(table)):
        raise ValueError("Camera frame sequence is incomplete")
    times=np.array([datetime.strptime(row["Timestamp"],"%Y-%m-%d-%H-%M-%S_%f").replace(
        tzinfo=zone).timestamp() for row in table])
    if not len(times) or not np.all(np.diff(times)>0):
        raise ValueError("Camera clock is not monotonic")
    return times


def scores(rows):
    tp=sum(x["truth"] and x["flagged"] for x in rows)
    fp=sum(not x["truth"] and x["flagged"] for x in rows)
    fn=sum(x["truth"] and not x["flagged"] for x in rows)
    tn=len(rows)-tp-fp-fn
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=round(tp/(tp+fp),4) if tp+fp else None,
                recall=round(tp/(tp+fn),4) if tp+fn else None,precision_95=interval(tp,tp+fp),
                recall_95=interval(tp,tp+fn))


def monitor_reference(actors,times,poses,width=ROAD_WIDTH,*,motion="centre",body=True):
    """Bypass detection to isolate the motion policy on external measured trajectories."""
    histories=[deque() for _ in actors]
    monitor=Monitor(motion=motion)
    for n,(timestamp,frame) in enumerate(zip(times,poses,strict=True)):
        t=float(timestamp-times[0])
        states=[]
        for j,(kind,pose) in enumerate(zip(actors,frame,strict=True)):
            hist=histories[j]
            if np.isnan(pose[0]):
                hist.clear()
                continue
            if hist and t-hist[-1][0]>.2:
                hist.clear()
            hist.append((t,pose[:2]/width,1.))
            while t-hist[0][0]>.58:
                hist.popleft()
            pos,velocity,residual=smooth(hist)
            label=2 if kind=="Passenger_Vehicle" else 0
            theta=np.deg2rad(pose[8])
            heading=(-float(np.sin(theta)),float(np.cos(theta))) if body else None
            states.append(State(j+1,label,(),1.,[],pos,velocity,float(pose[3]/width),residual,
                                len(hist),t-hist[0][0],True,False,
                                float(pose[4]/width) if body else None,heading))
        monitor.update(n,t,states)
    monitor.close(n,t)
    return monitor.events


def assess(directory,output,motion="centre",body=True):
    inventory=json.loads((directory/"index.json").read_text())
    verified=prepare(directory)
    if verified!=inventory:
        raise ValueError("Archive inventory mismatch")
    results=[]
    for key,spec in inventory["runs"].items():
        actors,times,poses=reference(spec,directory)
        flags=monitor_reference(actors,times,poses,motion=motion,body=body)
        results.append(dict(key=key,truth=spec["conflict"],flagged=bool(flags),events=flags,actors=actors,
                            samples=len(times),seconds=round(float(times[-1]-times[0]),4)))
    summary=dict(source=DOI, index=digest((directory/"index.json").read_bytes()),
                 description="Motion-only transfer. Released 3D centres and widths sampled at about 10 Hz. "
                             "One flag anywhere in a trial predicts a positive trial. All VRUs vs passenger vehicles. "
                             "Road scale = median of four published stop-bar widths in metres.",
                 limits="Staged surrogate road users, one site. Run-level TTC labels, no adjudicated event times. "
                        "Reference trajectories bypass camera detection, tracking and classification.",
                 seconds=round(sum(r["seconds"] for r in results),3),runs=results,road_width_m=ROAD_WIDTH,
                 motion=motion,body="provided" if body else "inferred from width and velocity",binary=scores(results))
    with output.open("x") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
    print("Reference tracks only",summary["seconds"],summary["binary"])


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,default=DATA)
    parser.add_argument("--camera",nargs="+")
    parser.add_argument("--assess",type=Path)
    parser.add_argument("--motion",choices=PREDICTORS,default="centre")
    parser.add_argument("--infer-body",action="store_true")
    args=parser.parse_args()
    if args.assess:
        assess(args.directory,args.assess,args.motion,not args.infer_body)
    elif args.camera:
        for key in args.camera:
            camera(key,args.directory)
    else:
        prepare(args.directory)

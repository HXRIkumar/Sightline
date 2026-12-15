"""Publish a deterministic browser-readable study from paired, locally checked outputs."""
import csv
from hashlib import sha256
import json
import math
import shutil
import subprocess
from statistics import median
from zipfile import ZipFile

from .sightline_annotations import CHECKS, PARTIAL
from .sightline_pilot import RESULTS, ROOT, VIEWS, SYNC, sha, validate

WEB=ROOT/"research/sightline"
THRESHOLD=.5


def iou(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]))
    y=max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-x*y
    return (x*y)/union if union>0 else 0


def match_detections(pred, labels, threshold=THRESHOLD):
    matched=set()
    predictions=[x for x in pred if x[-1]>=threshold]
    for box in sorted(predictions,key=lambda b:-b[4]):
        options=[(iou(box,l),-j) for j,l in enumerate(labels) if j not in matched]
        score, idx=max(options,default=(0,0))
        if score>=.5:
            matched.add(-idx)
    return len(predictions),matched


def pct(k,n):
    return round(100*k/n,2) if n else None


def sample_scores(spec,results,mode,threshold,group=None):
    predictions=tp=total=0
    times=[]
    memory=0
    by_height=[[0,0] for _ in range(3)]
    empty=0
    for key,frame in spec["frames"].items():
        if not frame["sample"] or (group and frame["area"]!=group):
            continue
        row=results[key][mode]
        times.append(row["ms"])
        memory=max(memory,row["mib"])
        n,hits=match_detections(row["people"],frame["labels"],threshold)
        tp+=len(hits)
        predictions+=n
        total+=len(frame["labels"])
        empty+=frame["empty_file"]
        for j,box in enumerate(frame["labels"]):
            h=box[3]-box[1]
            sizes=by_height[0 if h<40 else (1 if h<80 else 2)]
            sizes[0]+=int(j in hits)
            sizes[1]+=1
    if len(times)!=(100 if group else 200):
        raise ValueError("Unbalanced fixed sample")
    return dict(frames=len(times),empty=empty,marks=total,matches=tp,detections=predictions,
                precision=pct(tp,predictions),recall=pct(tp,total),byHeight=by_height,
                p50=round(median(times),3),p95=round(sorted(times)[math.ceil(.95*len(times))-1],3),
                peak=memory)


def point_matches(points,det):
    # A single box covering two people can explain only one reference mark.
    matches={}
    def place(i,visited):
        x,y=points[i]
        choices=sorted(((x1-x+x2-x)**2+(y1-y+y2-y)**2,j)
                       for j,(x1,y1,x2,y2,p) in enumerate(det)
                       if p>=THRESHOLD and x1<=x<=x2 and y1<=y<=y2)
        for _,j in choices:
            if j in visited:
                continue
            visited.add(j)
            if j not in matches or place(matches[j],visited):
                matches[j]=i
                return True
        return False
    for i in range(len(points)):
        place(i,set())
    return sorted(k+1 for k in matches.values())


def view_checks(spec, results, tracks):
    records={}
    for n, marks in CHECKS.items():
        records[n]={}
        for name in VIEWS:
            points=marks[name]
            local=n+SYNC[name]-spec["clips"][name]["first"]
            if local!=n-spec["clips"]["car"]["first"]:
                raise ValueError("Camera offsets disagree")
            row=results[f"{name}/{local}"]["fp32"]
            found=point_matches(points,row["people"])
            flow=tracks[name][n-394]
            errors=[None if q is None else round(math.dist(p,q),2) for p,q in zip(points,flow)]
            partial=[j for j in range(1,8) if (n,name,j) in PARTIAL]
            records[n][name]=dict(marks=points,matched=found,partial=partial,errors=errors,index=local,
                                  count=sum(b[4]>=THRESHOLD for b in row["people"]))
    return records


def report(folder=RESULTS):
    import imageio_ffmpeg
    result=json.loads((folder/"result.json").read_text())
    spec=json.loads((folder/"spec.json").read_text())
    validate(spec,result)
    if sha(folder/"frames.zip")!=spec["input"]:
        raise ValueError("Input bundle changed")
    if set(spec["clips"])!=set(VIEWS) or any(c["count"]!=210 or c["first"]!=285+SYNC[k]
                                              for k,c in spec["clips"].items()):
        raise ValueError("This UI needs the three 210-frame windows from the study")
    out=WEB/"study"
    out.mkdir(exist_ok=True)
    predictions=result["results"]
    fixed={mode:{str(t):sample_scores(spec,predictions,mode,t) for t in (.25,.5,.75)}
           for mode in ("fp32","amp")}
    group={k:sample_scores(spec,predictions,"fp32",THRESHOLD,k) for k in ("on","off")}
    checks=view_checks(spec,predictions,result["tracks"])
    clips={}
    for name,clip in spec["clips"].items():
        media=folder/(name+".mp4")
        if sha(media)!=clip["sha256"]:
            raise ValueError("Mismatched encoded clip")
        shutil.copyfile(media,out/media.name)
        for index in (109,121,133):
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-y",
                            "-threads","1","-i",str(media),"-an","-vf",
                            f"select=eq(n\\,{index})","-frames:v","1","-threads","1",
                            "-q:v","1",str(out/f"{name}-{index}.jpg")],check=True)
        clips[name]=dict(first=clip["first"],count=clip["count"],fps=clip["fps"],
                         sha256=clip["sha256"],seed=clip["seed"]["index"],
                         tracks=result["tracks"][name],
                         boxes=[predictions[f"{name}/{i}"]["fp32"]["people"] for i in range(clip["count"])])
    frames=[]
    with ZipFile(folder/"frames.zip") as z:
        for key,row in spec["frames"].items():
            if not row["case"]:
                continue
            raw=z.read(key+".jpg")
            if sha256(raw).hexdigest()!=row["sha256"]:
                raise ValueError("Preview changed")
            (out/(key+".jpg")).write_bytes(raw)
            frames.append(dict(key=key,**row,boxes=predictions[key]["fp32"]["people"]))
    manifest={k:v for k,v in result.items() if k not in ("results","tracks")}
    manifest.update(result_sha256=sha(folder/"result.json"),worker_sha256=spec["worker"])
    measured=dict(manifest=manifest,fixed=fixed,group=group,checks=checks,clips=clips,frames=frames)
    write=lambda obj:json.dumps(obj,separators=(",",":"),allow_nan=False)
    (WEB/"measurements.js").write_text("window.SightlineData="+write(measured)+";\n")
    (out/"trial.json").write_text(write({"spec":spec,"outputs":result,"checks":checks,
                                         "fixed":fixed,"group":group}))
    with (out/"timings.csv").open("w", newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["key","area","mode","inference_ms","peak_allocated_MiB","marks","predicted","matched"])
        for key,row in spec["frames"].items():
            if row["sample"]:
                for mode,ev in predictions[key].items():
                    n,hits=match_detections(ev["people"],row["labels"])
                    writer.writerow([key,row["area"],mode,ev["ms"],ev["mib"],len(row["labels"]),n,len(hits)])
    print(manifest["hardware"],manifest["torch"],manifest["torchvision"])
    for mode in fixed:
        print(mode,fixed[mode]["0.5"])
    for n, views in checks.items():
        print(n,{k:[r["count"],len(r["matched"]),r["errors"]] for k,r in views.items()})
    print("Published",len(frames),"review frames and",len(clips),"videos in",out)


if __name__=="__main__":
    report()

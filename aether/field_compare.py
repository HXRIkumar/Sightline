"""Compare person identity and line passages without changing any detections."""
import csv
from collections import defaultdict
from pathlib import Path
import json

import numpy as np
from scipy.optimize import linear_sum_assignment

from .field_ocsort import REV, oc_people
from .field_transfer import load, switches, track, SCENES
from .metrics import compare_frame, evaluate, ratio
from .field_run import ROOT, sha

# Points in 640 by 360 previews, sampled every 16 frames until the camera pans.
# The junction transect follows the median. The other parallels the striped crossing across the adjacent traffic stream.
LINES={
    "junction":[(233,219),(234,227),(236,235),(237,242),(239,250),(240,259),
                (241,265),(241,270),(240,276),(236,287),(233,297),(229,307),(225,314)],
    "crossing":[(245,155),(235,155),(223,155),(215,155),(203,155),(195,155),
                (184,155),(172,155),(159,155),(145,155),(132,155)]
}
INTERVAL=16
SHIFTS=[0,-4,4]
MODES=("current","longer","oc_short","oc_long")

def gate(scene,n,shift=0):
    points=LINES[scene]
    if n<0 or n>INTERVAL*(len(points)-1):
        return None
    i=min(len(points)-2,n//INTERVAL)
    t=n/INTERVAL-i
    c=(1-t)*np.asarray(points[i])+t*np.asarray(points[i+1])
    if scene=="junction":
        a,b=c+[-2,-25],c+[2,23]
    else:
        a,b=c+[-130,90],c+[204,-14]
    delta=b-a
    norm=np.linalg.norm(delta)
    perp=np.array([-delta[1],delta[0]])/norm
    return a+shift*perp,b+shift*perp,perp

def passages(scene,frames,shift=0):
    paths=defaultdict(list)
    for n,frame in enumerate(frames):
        line=gate(scene,n,shift)
        if line is None:
            break
        a,b,p=line
        for k,_,x,y,w,h in frame:
            pt=np.array([x+w/2,y+h])/4.2
            paths[k].append((n,float((pt-a)@p),float((pt-a)@(b-a)/((b-a)@(b-a)))))
    events=[]
    for k,rows in paths.items():
        prior=None
        last=None
        stable=[]
        segment=[]
        for row in rows:
            n,d,s=row
            if last is None or n-last>4:
                prior=None
                stable=[]
                segment=[]
            last=n
            segment.append(row)
            if abs(d)<4:
                stable=[]
                continue
            side=1 if d>0 else -1
            if stable and side*stable[-1][1]<0:
                stable=[]
            stable.append(row)
            if len(stable)<3:
                continue
            if prior is not None and prior!=side:
                f,_,loc=min(segment,key=lambda r:abs(r[1]))
                if 0<=loc<=1:
                    events.append(dict(id=k,frame=f,direction=side,location=round(loc,5)))
            prior=side
            segment=[row]
    return sorted(events,key=lambda r:(r["frame"],r["id"]))

def associations(gt,found,ignore):
    links=defaultdict(list)
    for n,(labels,rows,skip) in enumerate(zip(gt,found,ignore,strict=True)):
        overlap,kept=compare_frame(labels,rows,skip)
        good=overlap>=.5
        ii,jj=linear_sum_assignment(-good.astype(float)*(min(overlap.shape)+1+overlap))
        for i,j in zip(ii,jj):
            if good[i,j]:
                links[labels[i][0]].append((n,kept[j][0]))
    return links

def pairing(truth,predicted,links):
    cost=np.zeros((len(truth),len(predicted)))
    for i,r in enumerate(truth):
        for j,p in enumerate(predicted):
            dt=abs(r["frame"]-p["frame"])
            if r["direction"]!=p["direction"] or dt>10:
                continue
            hits=sum(a==p["id"] and abs(n-r["frame"])<=10 for n,a in links.get(r["id"],()))
            if hits>=3:
                cost[i,j]=max(cost.shape)+1+(hits+(10-dt)*.01)/22
    ii,jj=linear_sum_assignment(-cost)
    match={int(i):int(j) for i,j in zip(ii,jj) if cost[i,j]>0}
    tp=len(match)
    return dict(tp=tp,missed=len(truth)-tp,extra=len(predicted)-tp,reference=len(truth),
                precision=ratio(tp,len(predicted)),recall=ratio(tp,len(truth)),
                paired=list(match.items()),predicted=predicted)

def clean(rows):
    return [[r for r in frame if r[1]==0] for frame in rows]

def replay(name,boxes,site,fps):
    if name in ("current","longer"):
        return clean(track(site,fps,boxes,max_gap=.20 if name=="current" else .50))
    if name in ("oc_short","oc_long"):
        return oc_people(boxes,site.shape,age=3 if name=="oc_short" else 9)
    raise ValueError(name)

def compare(scene,output):
    site,fps,det,labels,ign,info=load(scene)
    media=ROOT/"web/data"/(scene+".mp4")
    raw=json.loads(media.with_suffix(".json").read_text())
    if site.shape!=(2688,1512) or fps!=20 or raw["sha256"]!=sha(media):
        raise ValueError("Unexpected media or preview geometry")
    gt=clean(labels)
    # VisDrone assigns pedestrians and seated people different categories.
    pedestrians=[[[k,0,*box] for k,cls,*box in f if cls==1] for f in raw["frames"]]
    inp=[ [r for r in f if r[0]==0] for f in det]
    results={}
    refs={str(s):passages(scene,pedestrians,s) for s in SHIFTS}
    for name in MODES:
        pred=replay(name,inp,site,fps)
        mid=len(gt)//2
        if pred[:mid]!=replay(name,inp[:mid],site,fps):
            raise ValueError("A prefix changed")
        if any(len({r[0] for r in f})!=len(f) for f in pred):
            raise ValueError("Repeated track id within a frame")
        links=associations(gt,pred,ign)
        counts=switches(gt,pred,ign)
        result=dict(**evaluate(gt,pred,ign),**counts,prefix_frames=mid,
                    passages={str(s):pairing(refs[str(s)],passages(scene,pred,s),links) for s in SHIFTS})
        result["after_gap_changes"]=counts["changes"]-counts["consecutive_changes"]
        path=output/f"{scene}-{name}.json"
        path.write_text(json.dumps(dict(tracks=pred,links=links),separators=(",",":"),allow_nan=False))
        result["trace_sha256"]=sha(path)
        results[name]=result
        print(scene,name,*(result[k] for k in ["idf1","changes","recall","precision","after_gap_changes"]),
              [(q["tp"],q["missed"],q["extra"]) for q in result["passages"].values()],flush=True)
    return dict(source=dict(**info,video=sha(media)),gate_keyframes=LINES[scene],reference=refs,results=results)

def decide(scenes,variant):
    if set(scenes)!=set(SCENES):
        raise ValueError("Both scenes are required")
    evidence=[(r["results"]["current"],r["results"][variant]) for r in scenes.values()]
    holds=all(b["idf1"]>a["idf1"] and b["changes"]<a["changes"] and b["recall"]>=a["recall"] for a,b in evidence)
    def total(i,key):
        return sum(pair[i]["passages"]["0"][key] for pair in evidence)
    improves=total(1,"missed")<total(0,"missed") and total(1,"extra")<=total(0,"extra")
    return dict(identity_and_recall=holds,passages=improves,development_candidate=holds and improves)

def run(out):
    out.mkdir(parents=True,exist_ok=False)
    results={s:compare(s,out) for s in SCENES}
    report=dict(oc_commit=REV,scenes=results,decisions={v:decide(results,v) for v in MODES[1:]},
                summary="Development only. VisDrone person IDs include seated people. Gate references are pedestrian boxes only. "
                "Three observed samples at least four preview pixels on each side, no more than four frames between samples. "
                "Direction, three identity matches at IoU 0.50 within ten frames and crossing within ten frames. "
                "Preview rate, not physical speed. No independent conflict labels.",
                code={k:sha(Path(__file__).with_name(k+".py")) for k in
                      ["field_ocsort","field_compare","metrics","field_transfer","field_tracks","engine"]})
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    with (out/"events.csv").open("x",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["scene","tracker","status","reference_id","reference_frame","tracker_id","tracker_frame"])
        for s,data in results.items():
            for v,r in data["results"].items():
                events=r["passages"]["0"]
                pairs=dict(events["paired"])
                for i,ref in enumerate(data["reference"]["0"]):
                    obj=events["predicted"][pairs[i]] if i in pairs else None
                    writer.writerow([s,v,"matched" if obj else "miss",ref["id"],ref["frame"],obj["id"] if obj else "",obj["frame"] if obj else ""])
                for j,obj in enumerate(events["predicted"]):
                    if j not in pairs.values():
                        writer.writerow([s,v,"extra","","",obj["id"],obj["frame"]])
    return report

if __name__=="__main__":
    import sys
    run(Path(sys.argv[1]))

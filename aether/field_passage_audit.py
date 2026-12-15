"""Audit passage errors using saved detector categories, separate from the tracker comparison."""
import csv
import gzip
import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from .field_compare import MODES, passages, pairing, clean, associations
from .field_run import RUNS, ROOT, sha
from .field_transfer import SCENES, load
from .field_tracks import on_bike
from .metrics import ratio

OFFSETS=(-80,-40,0,40,80)

def votes(classes,frames):
    # Each emitted observation must resolve to a saved detection, without looking at truth.
    result=[]
    history=defaultdict(lambda:deque(maxlen=9))
    for n,(source,rows) in enumerate(zip(classes,frames,strict=True)):
        boxes={tuple(round(float(v),3) for v in r[2:6]):r[1] for r in source if r[6]>=140 and r[1] in (1,2)}
        bikes=[(x,y,x+w,y+h) for _,k,x,y,w,h,score in source if k in (3,10) and score>=250]
        kinds={}
        for track,_,x,y,w,h in rows:
            key=tuple(round(float(v),3) for v in (x,y,w,h))
            cls=boxes.get(key)
            if cls is None:
                nearest=[k for box,k in boxes.items() if np.allclose(box,key,atol=.002,rtol=0)]
                if len(nearest)!=1:
                    raise ValueError(f"Observation detached from detector at {n}, {track}, {key}")
                cls=nearest[0]
            past=history[track]
            while past and n-past[0][0]>8:
                past.popleft()
            past.append((n,cls==1,on_bike((x,y,x+w,y+h),bikes)))
            kinds[track]=dict(native=sum(v[1] for v in past)>len(past)/2,
                              geometry=sum(v[2] for v in past)<.42*len(past))
        result.append(kinds)
    return result

def audit(scene,source,previous):
    site,fps,det,gt,ignore,info=load(scene)
    if any(previous["source"][k]!=info[k] for k in info):
        raise ValueError("Input data changed")
    filename=RUNS/scene/"full"/SCENES[scene]/"full.json.gz"
    with gzip.open(filename) as f:
        original=json.load(f)["detections"]
    truth=json.loads((ROOT/"web/data"/(scene+".json")).read_text())["frames"]
    foot=[[[i,0,x,y,w,h] for i,k,x,y,w,h in row if k==1] for row in truth]
    reference={off:passages(scene,foot,off) for off in OFFSETS}
    if reference[0]!=previous["reference"]["0"]:
        raise ValueError("Primary reference changed")
    travellers={i for row in foot for i,*rest in row}
    raw=[[[j,0,x,y,w,h] for j,k,x,y,w,h,s in row if k in (1,2) and s>=140] for row in original]
    linked=associations(clean(gt),raw,ignore)
    present={(n,k) for k,obs in linked.items() for n,_ in obs}
    actual={(n,k) for n,row in enumerate(foot) for k,*_ in row}
    out=dict(reference=reference,unique_pedestrians=len({e["id"] for ev in reference.values() for e in ev}),
             source_tracks=len(travellers),pedestrian_boxes=len(actual),
             no_detection_match=len(actual-present),methods={})
    for name in MODES:
        path=source/f"{scene}-{name}.json"
        if sha(path)!=previous["results"][name]["trace_sha256"]:
            raise ValueError("Saved tracks changed")
        data=json.loads(path.read_text())
        rows=data["tracks"]
        links={int(k):v for k,v in data["links"].items()}
        covered={(n,k) for k,obs in links.items() for n,_ in obs}
        result=dict(matched_boxes=len(actual&covered),missed_with_candidate=len((actual&present)-covered),
                    pedestrian_switches=sum(a[1]!=b[1] for k,obs in links.items() if k in travellers
                                            for a,b in zip(obs,obs[1:])),counts={})
        flags=votes(original,rows)
        marks={off:passages(scene,rows,off) for off in OFFSETS}
        if marks[0]!=previous["results"][name]["passages"]["0"]["predicted"]:
            raise ValueError("Primary predictions changed")
        for mode in ["any_person","geometry","native"]:
            scores={}
            for off,events in marks.items():
                selected=[e for e in events if mode=="any_person" or flags[e["frame"]][e["id"]][mode]]
                scores[off]=pairing(reference[off],selected,links)
            totals={k:sum(r[k] for r in scores.values()) for k in ("tp","missed","extra","reference")}
            totals.update(precision=ratio(totals["tp"],totals["tp"]+totals["extra"]),
                          recall=ratio(totals["tp"],totals["reference"]))
            result["counts"][mode]=dict(total=totals,lines=scores)
        out["methods"][name]=result
    return out

def run(folder,output):
    p=folder/"report.json"
    rep=json.loads(p.read_text())
    data={scene:audit(scene,folder,prev) for scene,prev in rep["scenes"].items()}
    output.mkdir(parents=True,exist_ok=False)
    result=dict(input=sha(p),code=sha(Path(__file__)),scenes=data,
                limitations="Exploratory parallel lines chosen after the primary test. A walker can contribute multiple times. "
                "Native votes use VisDrone-specific detector outputs, unavailable in the Bengaluru model. "
                "Gate times are offline estimates requiring subsequent observations. No collision or visibility labels.")
    (output/"audit.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    with (output/"passages.csv").open("x",newline="") as out:
        w=csv.writer(out)
        w.writerow(["clip","tracker","filter","offset","status","reference","ref_frame","track","frame"])
        for s,x in data.items():
            print(s,x["unique_pedestrians"],x["pedestrian_boxes"],x["no_detection_match"])
            for name,m in x["methods"].items():
                print(name,m["pedestrian_switches"],m["matched_boxes"],m["missed_with_candidate"],
                    [[v["total"][key] for key in ("tp","missed","extra")] for v in m["counts"].values()])
                for mode,t in m["counts"].items():
                    for off,q in t["lines"].items():
                        pairs=dict(q["paired"])
                        for i,r in enumerate(x["reference"][off]):
                            b=q["predicted"][pairs[i]] if i in pairs else {}
                            w.writerow([s,name,mode,off,"matched" if b else "miss",r["id"],r["frame"],b.get("id"),b.get("frame")])
                        for j,e in enumerate(q["predicted"]):
                            if j not in pairs.values():
                                w.writerow([s,name,mode,off,"extra","","",e["id"],e["frame"]])
    return result

if __name__=="__main__":
    import sys
    run(Path(sys.argv[1]),Path(sys.argv[2]))

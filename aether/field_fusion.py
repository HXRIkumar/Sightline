"""Compare matched model votes at fixed cutoffs, keeping every evaluation frame."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import numpy as np
from scipy.optimize import linear_sum_assignment

from .field_audit import compare
from .field_external import category, road_users, class_scores
from .field_labels import reference, in_scope
from .field_transformers import camera_scores, stats
from .field_run import WORK, CACHE, sha

CLASSES=("pedestrian","two_wheeler","other_vehicle")


def load_camera(folder):
    report=json.loads((folder/"score.json").read_text())
    path=folder/"observations.jsonl"
    if sha(path)!=report["observations"]:
        raise ValueError("Changed observations")
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    data={row["frame"]:row["detections"] for row in rows}
    if len(data)!=len(rows) or report["counts"]!=camera_scores(data,report["protocol"]["threshold"]):
        raise ValueError("Mismatched detector sample")
    return data


def read_traffic(folder):
    from .field_trafficmot import SOURCES
    sample=folder.name.split("-")[1]
    directory=CACHE/("trafficmot" if sample=="middle" else "trafficmot-first")
    meta=json.loads((directory/"index.json").read_text())
    n=SOURCES[sample][2]
    if len(meta)!=(27 if n else 25) or meta!=json.loads((folder/"index.json").read_text()):
        raise ValueError("Inconsistent sample selection")
    reference_data={}
    for key,record in meta.items():
        lab=directory/key/f"frame{n}.csv"
        if sha(lab)!=record["csv"]["sha256"] or sha(lab.with_suffix(".jpg"))!=record["jpg"]["sha256"]:
            raise ValueError("Image or label content changed")
        annotations=[]
        with lab.open(newline="") as f:
            for r in csv.DictReader(f):
                k=int(r["classID"])
                if k not in range(1,11) or r["video"]!=key or r["imagePath"]!=f"frame{n}.jpg":
                    raise ValueError("Bad TrafficMOT annotation")
                x,y,w,h=map(float,[r[t] for t in "xywh"])
                annotations.append((0 if k==6 else 1 if k in (1,5) else 2,[x,y,x+w,y+h]))
        reference_data[key]=annotations
    return reference_data


def votes(streams,person_only=False,agreement=.5):
    """Use one proposal per model per group. A new view cannot vote twice for the same actor."""
    groups=[]
    def role(r):
        return int(r[0]!=0) if person_only else category(r[0])
    for source,rows in enumerate(streams):
        chosen=[r for r in rows if r[5]>=.14]
        if groups and chosen:
            from .engine import overlap
            def rect(r):
                a,b,c,d=r[1:5]
                return a,b,c-a,d-b
            old=[g["box"] for g in groups]
            iou=overlap(list(map(rect,old)),list(map(rect,chosen)))
            same=np.equal.outer(list(map(role,old)),list(map(role,chosen)))
            valid=(iou>=agreement)&same
            ii,jj=linear_sum_assignment(-valid.astype(float)*(min(iou.shape)+1+iou))
            matched={j:i for i,j in zip(ii,jj) if valid[i,j]}
        else:
            matched={}
        for j,row in enumerate(chosen):
            if j not in matched:
                groups.append(dict(box=row,rows={source:row}))
                continue
            g=groups[matched[j]]
            g["rows"][source]=row
            obs=list(g["rows"].values())
            xy=np.average([r[1:5] for r in obs],axis=0,weights=[r[5] for r in obs])
            strongest=max(obs,key=lambda r:r[5])
            g["box"]=[strongest[0],*xy.round(3).tolist(),strongest[5],[]]
    return groups


def select(groups,mode="vote",cutoff=.4):
    result=[]
    for g in groups:
        raw=list(g["rows"].values())
        scores=[r[5] for r in raw]
        best=max(scores)
        if mode=="vote":
            retain=(len(scores)>=2 and np.mean(scores)>=cutoff) or best>=.7
        elif mode=="corroborate":
            retain=len(scores)>=2 and best>=cutoff
        elif mode=="veto":
            retain=len(scores)>=2 and np.mean(scores)>=cutoff
        else:raise ValueError("Unknown vote rule")
        if retain:
            result.append(g["box"])
    return result


def score_traffic(data,truth):
    if set(data)!=set(truth):raise ValueError("Detector omitted a scene")
    scores={k:class_scores(truth[k],road_users(v)) for k,v in data.items()}
    return dict(all=stats(scores.values(),CLASSES),
                by_class={c:stats(scores.values(),[c]) for c in CLASSES},frames=scores)


def diagnose(predictions):
    # Keep frame and pair IDs so questionable annotations can be checked without relabelling them.
    errors=[]
    for key,rows in predictions.items():
        camera,n=key.split("-")
        for group,kinds in [("person","wr"),("vehicle","bv")]:
            truth=[box for kind,box in reference(camera,int(n)) if kind in kinds]
            pred=[r for r in rows if in_scope(r[1:5]) and (r[0]==0)==(group=="person")]
            pairs=compare(truth,[r[1:5] for r in pred],.5)
            a={i for i,j,s in pairs}
            b={j for i,j,s in pairs}
            for i,x in enumerate(truth):
                if i not in a:
                    errors.append([key,group,"reference_only",*x,""])
            for j,r in enumerate(pred):
                if j not in b:
                    errors.append([key,group,"prediction_only",*r[1:6]])
    return errors


def compute(root,output,sample):
    camera=sample=="camera"
    folders=[root/f"rf-{sample}-fine-mps",root/f"gd-{sample}-full"]
    if camera:
        folders.append(root/"onnx-camera-full")
        streams=[load_camera(f) for f in folders]
    else:
        tag="first-" if sample=="first" else ""
        folders.append(WORK/f"iteration-02/trafficmot-{tag}fine")
        truth=read_traffic(folders[0])
        index=json.loads((folders[0]/"index.json").read_text())
        if any(json.loads((d/"index.json").read_text())!=index for d in folders):
            raise ValueError("Mismatched independent frames")
        streams=[json.loads((d/"predictions.json").read_text()) for d in folders]
    if not all(set(streams[0])==set(s) for s in streams):
        raise ValueError("Mismatched model runs")
    output.mkdir(exist_ok=False,parents=True)
    groups={k:votes([s[k] for s in streams],person_only=camera) for k in streams[0]}
    result=dict(sample=sample,inputs=[dict(name=f.name,sha=sha(f/("observations.jsonl" if camera else "predictions.json"))) for f in folders],
                definition="Matched by IoU 0.50. One vote per model. Weighted by confidence. "
                "Compare mean >=0.4 with 2 votes or single >=0.70, two with max >=0.40, and two with mean >=0.40.",
                limits="Exploratory comparison. Frame labels are provisional on Bengaluru. "
                "Top score retained for display. Not calibrated confidence or an event metric.",variants={})
    for mode in ["vote","corroborate","veto"]:
        predictions={k:select(g,mode) for k,g in groups.items()}
        if camera:
            assessment=camera_scores(predictions,.0)
            total=assessment["total"]["all"]
            with (output/f"{mode}-questions.csv").open("x",newline="") as f:
                w=csv.writer(f)
                w.writerow(["image","class","candidate","x1","y1","x2","y2","model_score"])
                w.writerows(diagnose(predictions))
        else:
            assessment=score_traffic(predictions,truth)
            total=assessment["all"]
        result["variants"][mode]=assessment
        (output/f"{mode}.json").write_text(json.dumps(predictions,allow_nan=False))
        print(sample,mode,total,flush=True)
    (output/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return result


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("sample",choices=["camera","middle","first"])
    args=parser.parse_args()
    compute(args.root,args.root/("fusion-"+args.sample),args.sample)

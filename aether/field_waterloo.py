"""Locate repeated crossings from tracks. Read surveyed points only after inference."""
from argparse import ArgumentParser
from contextlib import closing
import csv
from dataclasses import dataclass
from itertools import groupby
import json
from pathlib import Path
import sqlite3
from zipfile import ZipFile

import numpy as np

from .field_decision import interval
from .field_flow import Trail, crossings, cluster_crossings
from .field_run import CACHE, sha

DIGEST = "ff822934e4a614541bd0fc076070996280c9537dbb9f2604c6441311245b85a7"
SOURCE = "https://wiselab.uwaterloo.ca/multi-agent-pedestrian-traffic/crosswalk_dbfiles.zip"
CARS = {"Car","Bus","Medium Vehicle","Heavy Vehicle","Motorcycle"}

@dataclass(frozen=True)
class Road:
    origin: np.ndarray
    axis: np.ndarray
    width: float

    def local(self, xy):
        d=(xy-self.origin)/self.width
        return np.column_stack([d @ [self.axis[1],-self.axis[0]]+.5, d @ self.axis])

    def world(self, depth):
        return self.origin + depth * self.axis * self.width

def fit_road(vehicles):
    """Estimate a straight two-way road from long motor-vehicle paths, one vote per vehicle."""
    if not vehicles:
        raise ValueError("No vehicles")
    a=np.array([v[0,:2] for v in vehicles])
    b=np.array([v[-1,:2] for v in vehicles])
    lengths=np.linalg.norm(b-a,axis=1)
    keep=lengths>=12.
    if keep.sum()<6:
        raise ValueError("Too few long drives")
    vectors=(b-a)[keep]/lengths[keep,None]
    axis=np.linalg.eigh(vectors.T@vectors)[1][:,-1]
    if axis[np.argmax(np.abs(axis))]<0:
        axis=-axis
    align=vectors@axis
    axis=np.median(vectors*np.sign(align[:,None]),axis=0)
    axis/=np.linalg.norm(axis)
    perp=np.array([axis[1],-axis[0]])
    centres=(a[keep]+b[keep])/2
    along=np.median(centres@axis)
    d=vectors@axis
    if min(np.sum(d>.9), np.sum(d<-.9))<3:
        raise ValueError("Both traffic directions are required")
    offsets=(centres@perp)+(along-centres@axis)*(vectors@perp)/np.where(abs(d)>.9,d,1.)
    lanes=[np.median(offsets[mask]) for mask in (d>.9,d<-.9)]
    width=2*abs(lanes[0]-lanes[1])
    if not 2.5<width<20:
        raise ValueError("Unresolved lanes")
    return Road(along*axis+np.mean(lanes)*perp,axis,float(width))

def traces(pedestrians,road):
    paths={}
    for i,p in pedestrians.items():
        if p.ndim!=2 or p.shape[1]!=3 or not np.all(np.isfinite(p)) or np.any(np.diff(p[:,2])<=0):
            raise ValueError("A dated, ordered track is required")
        paths[i]=Trail("person",list(range(len(p))),p[:,2].tolist(),road.local(p[:,:2]).tolist())
    routes=crossings(paths)
    cluster_crossings(routes,paths,[])
    result={}
    for r in routes:
        if "midpoint" not in r or r["id"] in result:
            continue
        k=r["id"]
        travel=np.sign(r["road_widths"])
        xy=np.array(paths[k].points)
        rows=np.arange(r["first"],r["last"])
        cross=rows[((xy[rows,0]>.5)!=(xy[rows+1,0]>.5))&((xy[rows+1,0]-xy[rows,0])*travel>0)]
        a=int(cross[0])
        frac=(.5-xy[a,0])/(xy[a+1,0]-xy[a,0])
        time=(1-frac)*paths[k].times[a]+frac*paths[k].times[a+1]
        result[k]=dict(depth=r["midpoint"][1],time_s=round(float(time),4),
                       direction=r["direction"],start=r["start"][0],end=r["end"][0],
                       spans_lanes=min(r["start"][0],r["end"][0])<=.25 and max(r["start"][0],r["end"][0])>=.75)
    return result

def peak(predicted,road,span=.5):
    depths=np.sort([r["depth"] for rows in predicted.values() for r in rows.values()])
    if not depths.size:
        return dict(status="empty",passages=0)
    upper=np.searchsorted(depths,depths+span,side="right")
    counts=upper-np.arange(len(depths))
    best=np.flatnonzero(counts==counts.max())
    centres=[float(np.median(depths[i:upper[i]])) for i in best]
    common=dict(passages=len(depths),support=int(counts.max()),span_m=round(span*road.width,4))
    if max(centres)-min(centres)>span/2:
        return dict(status="ambiguous",**common)
    depth=float(np.median(centres))
    return dict(status="candidate",depth=depth,centre_m=road.world(depth).round(5).tolist(),**common)

def score(found,reference):
    tp=len(found&reference)
    return dict(tp=tp,fp=len(found-reference),fn=len(reference-found),
                precision=round(tp/len(found),5) if found else None,recall=round(tp/len(reference),5) if reference else None,
                descriptive_p95=interval(tp,len(found)),descriptive_r95=interval(tp,len(reference)))

def opened(z,i):
    db=sqlite3.connect(":memory:")
    db.deserialize(z.read(f"crosswalk_{i}.db"))
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("PRAGMA query_only=ON")
    return db

def read_paths(c):
    classes=dict(c.execute("SELECT track_id,type FROM tracks"))
    vehicles=[]
    walkers={}
    first,last=c.execute("SELECT min(time),max(time) FROM trajectories").fetchone()
    for k,rows in groupby(c.execute("SELECT track_id,x,y,time FROM trajectories ORDER BY track_id,time"),lambda r:r[0]):
        pts=np.array([r[1:] for r in rows],dtype=float)
        if classes[k] in CARS:
            vehicles.append(pts)
        elif classes[k]=="Pedestrian":
            walkers[k]=pts
        elif classes[k]!="Bicycle":
            raise ValueError(f"Unknown road user: {classes[k]}")
    if len(walkers)!=sum(t=="Pedestrian" for t in classes.values()):
        raise ValueError("Missing pedestrian trajectory")
    return vehicles,walkers,last-first

def withheld(c):
    gate_times={}
    for k,g,t in c.execute("SELECT track_id,gate_id,time FROM gate_crossing_events WHERE type='Pedestrian' ORDER BY time"):
        gate_times.setdefault(k,{}).setdefault(str(g),t)
    target={k:sorted([v["8"],v["9"]]) for k,v in gate_times.items() if {"8","9"}<=v.keys()}
    points=[[json.loads(x)[0],json.loads(y)[0]] for x,y in c.execute(
        "SELECT x_positions,y_positions FROM traffic_regions_def WHERE name IN ('west_veh_xwalk_intersect','east_veh_xwalk_intersect') ORDER BY name")]
    if len(points)!=2 or not target:
        raise ValueError("Missing reference annotations")
    return target,np.mean(points,axis=0)

def distance(p,reference,road):
    if p["status"]!="candidate":
        return p
    diff=np.array(p["centre_m"])-reference
    return dict(**p,offset_along_m=round(abs(float(diff@road.axis)),4),
                euclidean_m=round(float(np.linalg.norm(diff)),4))

def run(folder,path=CACHE/"waterloo-db.zip"):
    if sha(path)!=DIGEST:
        raise ValueError("Reference database hash mismatch")
    with ZipFile(path) as z:
        ids=sorted(int(nm[10:13]) for nm in z.namelist())
        if len(set(ids))!=17:
            raise ValueError("Expected 17 recordings")
        clips={}
        for key in ids:
            with closing(opened(z,key)) as c:
                clips[key]=read_paths(c)
        road=fit_road([v for k in ids[:8] for v in clips[k][0]])
        preds={k:traces(ws,road) for k,(_,ws,_) in clips.items()}
        groups={"first_8":ids[:8],"last_9":ids[8:],"all":ids}
        candidates={n:peak({k:preds[k] for k in keys},road) for n,keys in groups.items()}
        per_file={k:peak({k:preds[k]},road) for k in ids}
        refs={}
        points=[]
        for k in ids:
            with closing(opened(z,k)) as c:
                refs[k],point=withheld(c)
            if not refs[k].keys()<=clips[k][1].keys():
                raise ValueError("Gate ids missing from tracks")
            points.append(point)
    if not np.allclose(points,points[0],rtol=0,atol=.01):
        raise ValueError("Reference point varies by file")
    reference=points[0]
    report=dict(source=SOURCE,sha256=DIGEST,code=sha(Path(__file__)),
                note="One recorded site, discontinuous files. Uses supplied trajectories, never pixels. Both gates are a crossing proxy. No vehicle conflicts were labelled.",
                road=dict(origin=road.origin.tolist(),axis=road.axis.tolist(),width=road.width),
                reference_midpoint=reference.tolist(),by_split={},by_file={})
    for key in ids:
        report["by_file"][key]=dict(peak=distance(per_file[key],reference,road),
            pedestrians=len(clips[key][1]),vehicles=len(clips[key][0]),seconds=round(clips[key][2],4),
            crossing=score(set(preds[key]),set(refs[key])))
    for name,keys in groups.items():
        reference_ids={(k,i) for k in keys for i in refs[k]}
        predicted={(k,i) for k in keys for i in preds[k]}
        strict={(k,i) for k,i in predicted if preds[k][i]["spans_lanes"]}
        eligible=[(k,i) for k,i in predicted&reference_ids if refs[k][i][0]<=preds[k][i]["time_s"]<=refs[k][i][1]]
        p=distance(candidates[name],reference,road)
        fixed=candidates["first_8"]
        report["by_split"][name]=dict(ids=keys,peak=p,
            minutes=round(sum(clips[k][2] for k in keys)/60,4),pedestrians=sum(len(clips[k][1]) for k in keys),
            crossing=score(predicted,reference_ids),spans_lanes=score(strict,reference_ids),
            inside_gate_times=len(eligible),file_candidates=sum(per_file[k]["status"]=="candidate" for k in keys),
            in_first_band=sum(abs(preds[k][i]["depth"]-fixed["depth"])<=.25 for k,i in predicted)
                if fixed["status"]=="candidate" else None)
    folder.mkdir(parents=True,exist_ok=False)
    with (folder/"passages.csv").open("x",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(["clip","track","found","two_gates","gate_start_s","gate_end_s","centre_time_s","depth_m","spans_lanes"])
        for k in ids:
            for i in sorted(clips[k][1]):
                q=preds[k].get(i)
                w.writerow([k,i,int(bool(q)),int(i in refs[k]),*refs[k].get(i,["",""]),
                    q["time_s"] if q else "",round(q["depth"]*road.width,5) if q else "",int(q["spans_lanes"]) if q else ""])
    report["passages_sha256"]=sha(folder/"passages.csv")
    (folder/"evaluation.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    return report

if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    config=parser.parse_args()
    print(json.dumps(run(config.folder)["by_split"],indent=1))

"""Audit replay drift, full-queue retention and external transfer without pooling cameras."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import csv
import json

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .field import WORK, read_run, timeline
from .field_decision import interval
from .field_packet import episodes, evidence_bounds, check_clip
from .field_run import CAMERAS, sha


def read(path):
    return json.loads(path.read_text())


def exact_pairs(original, new, slack=.5):
    """One-to-one match when the same ID-generating tracker is replayed with a new policy."""
    a,b=original["events"],new["events"]
    if (original["source_sha256"]!=new["source_sha256"]
            or original["detector_weights"]!=new["detector_weights"] or original["side"]!=new["side"]):
        raise ValueError("Track IDs cannot be compared between different detector runs")
    cost=np.full((len(a),len(b)),1e6)
    for i,x in enumerate(a):
        for j,y in enumerate(b):
            dt=abs(x["time"]-y["time"])
            if dt<=slack and x["walker"]==y["walker"] and x["vehicle"]==y["vehicle"]:
                cost[i,j]=dt
    ii,jj=linear_sum_assignment(cost)
    return {a[i]["id"]:b[j]["id"] for i,j in zip(ii,jj) if cost[i,j]<=slack}


def verify_packet(root, baseline):
    packet=read(root/"key.json")
    result={}
    for j in packet["clips"]:
        video=root/"clips"/j["file"]
        if sha(video)!=j["sha256"]:
            raise ValueError("Clip content changed")
        check_clip(video,j["stop"]-j["start"],j["fps"])
        r=baseline[j["recording"]]
        if j["source_sha256"]!=r["source_sha256"] or j["evidence_id"]!=r["evidence_id"]:
            raise ValueError("Wrong source or case assignment")
        for ident in j["events"]:
            e,=[e for e in r["events"] if e["id"]==ident]
            lo,hi=evidence_bounds(e,r)
            key=j["recording"],ident
            if key in result or j["start"]>lo or j["stop"]<hi:
                raise ValueError("Duplicate or truncated evidence")
            result[key] = j["file"], e["frame"]-j["start"]
    if set(result)!={(k,e["id"]) for k,r in baseline.items() for e in r["events"]}:
        raise ValueError("Missing event")
    with (root/"pairs.csv").open(newline="") as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=len(result) or result!={(r["recording"],r["event"]):(r["file"],int(r["clip_frame"])) for r in rows}:
        raise ValueError("Clip index mismatch")
    return dict(clips=len(packet["clips"]),covered=len(result),remaining_pairs=len(result),
                seconds=round(sum((j["stop"]-j["start"])/j["fps"] for j in packet["clips"]),3),
                limited_by_source=sum(r["full_horizon"]=="False" for r in rows))


def review(root, output, packet_name="compact"):
    baseline={k:read(WORK/"baseline"/k/"review.json") for k in CAMERAS}
    with (WORK/"iteration-01/pair-inspection.csv").open(newline="") as f:
        rows=list(csv.DictReader(f))
    labels={(r["recording"],r["event"]):r["decision"] for r in rows}
    if len(rows)!=len(labels) or set(labels)!={(k,e["id"]) for k,r in baseline.items() for e in r["events"]}:
        raise ValueError("Incomplete visual screen")
    packet=verify_packet(root/packet_name,baseline)
    original=read(WORK/"iteration-01/review/key.json")
    result=dict(original_seconds=sum((j["stop"]-j["start"])/j["fps"] for j in original["clips"] if j["case"]),
                original_cases=original["cases"],compact=packet,packet_name=packet_name,visual_screen=Counter(labels.values()),
                limits="AI screen only. Same actors within 0.5 seconds of baseline onset. No independent event labels.",
                variants={})
    decision=read(root/"inspection/decision.json")
    selected=set(decision["selected"]["traces"]) if decision["selected"] else set()
    selected_events={(x["recording"],e) for x in decision["passages"][decision["primary"]]
                     if x["key"] in selected for e in x["events"]}
    links=[]
    for folder in (WORK/"iteration-01/rider-hold-v3",root/"persistence-20",root/"persistence-26"):
        retained, total, clips, seconds, cases = {},0,0,0.,0
        for k,b in baseline.items():
            v=read(folder/k/"review.json")
            queue=episodes(v,timeline(folder/k))
            cases+=len(v["cases"])
            clips+=len(queue)
            total+=len(v["events"])
            seconds+=sum((j["stop"]-j["start"])/j["fps"] for j in queue)
            retained.update({(k,i):j for i,j in exact_pairs(b,v).items()})
        missing=[(k,e) for (k,e),status in labels.items() if status=="accept" and (k,e) not in retained]
        result["variants"][folder.name]=dict(cues=total,cases=cases,episodes=clips,seconds=round(seconds,3),
            retained=Counter(labels[t] for t in retained),lost_provisional_accepts=missing)
        if folder.name==decision["primary"]:
            with (root/packet_name/"pairs.csv").open(newline="") as f:
                for row in csv.DictReader(f):
                    k=row["recording"]
                    ident=retained.get((k,row["event"]))
                    if (k,ident) in selected_events:
                        links.append(dict(**row,review_event=ident,screen=labels[k,row["event"]]))
    if {(r["recording"],r["review_event"]) for r in links}!=selected_events:
        raise ValueError("Location evidence missing from original packet")
    if links:
        with (output/"inspection-clips.csv").open("x",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(links[0]))
            writer.writeheader()
            writer.writerows(links)
    result["selected_band"]=dict(cues=len(links),clips=sorted({j["file"] for j in links}),
                                  screen=Counter(j["screen"] for j in links))
    return result


def transfer(root):
    result={}
    prior=set()
    for sample,prefix in [("middle","trafficmot-"),("first","trafficmot-first-")]:
        result[sample]={}
        group=None
        for method in ("full","hybrid","fine"):
            folder=root/(prefix+method)
            audit=read(folder/"score.json")
            idx=read(folder/"index.json")
            if group is not None and idx!=group or prior.intersection(idx):
                raise ValueError("Sequence sets changed or overlap")
            group=idx
            if (audit["method"]!=method or audit["score"]!=.4 or
                    any(set(v["samples"])!=set(idx) for v in audit["variants"].values())):
                raise ValueError("Invalid sample protocol")
            stats=audit["variants"]["rider_grouped"]["all"]
            result[sample][method]=dict(**stats,
                recall_95=interval(stats["matches"],stats["reference"]),
                precision_95=interval(stats["matches"],stats["predictions"]),
                score_file=sha(folder/"score.json"),pedestrian=audit["variants"]["rider_grouped"]["by_class"]["pedestrian"])
        prior.update(group)
    return dict(protocol="TrafficMOT. Different sequence IDs may share cameras. Box-level Wilson intervals only. "
                         "One-to-one IoU 0.50 and score 0.40. Seated riders grouped with two-wheelers.",
                sequences=len(prior),results=result)


def clocks(root):
    meta=read_run(root/"speed")
    result=dict(hardware=meta["hardware"],timing=meta["timing"],remote_opencv=meta["opencv"],
                local_opencv=cv2.__version__,weights=meta["weights"],runs={},
                caution="Exact onset frames ignore identity. Actor IDs are local to a replay. "
                        "No remote camera transforms in the first speed test. Cause of discrepancies unresolved.")
    for j in meta["runs"]:
        p=root/("speed-replay-"+str(j["side"]))/j["source"]
        r=read(p/"review.json")
        if r["detector_weights"]!=meta["weights"] or r["source_sha256"]!=CAMERAS[j["source"]].digest:
            raise ValueError("Wrong replay for time comparison")
        def key(e):
            return (e["frame"],e["walker"],e["vehicle"])
        a,b=map(lambda events:Counter(key(e) for e in events),(j["events"],r["events"]))
        x,y=map(lambda events:Counter(e["frame"] for e in events),(j["events"],r["events"]))
        t=np.array(j["milliseconds"])
        result["runs"][j["key"]]=dict(frames=j["frames"],fps=round(j["frames"]/j["elapsed"],3),
            total_ms_p50_p95=np.percentile(t[:,-1],[50,95]).round(3).tolist(),
            remote=len(j["events"]),local=len(r["events"]),same_onset_and_ids=(a&b).total(),
            same_onset=(x&y).total(),remote_only_frames=sorted((x-y).elements()),
            local_only_frames=sorted((y-x).elements()))
    return result


def validate(root,output,packet_name="compact"):
    output.mkdir(parents=True,exist_ok=False)
    report=dict(timing=clocks(root),external=transfer(root),queue=review(root,output,packet_name),
                untested=["independent event precision and recall","lead time","false positives per hour",
                          "separate site, 60 minutes, 30 adjudicated encounters"])
    (output/"validation.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report["queue"])


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--packet",choices=("compact","spatial"),default="compact")
    args=parser.parse_args()
    validate(args.run,args.output,args.packet)

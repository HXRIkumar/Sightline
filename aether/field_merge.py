"""Separate inference streams and retain evidence for agreements and disagreements."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import numpy as np
from scipy.optimize import linear_sum_assignment

from .engine import overlap
from .field_audit import score_frame, totals
from .field_focus import BAND
from .field_labels import ANNOTATIONS
from .field_run import WORK, rows
from .field_tracks import consolidate, role


def combine(large, road):
    """One detection per matched pair. Report the selected score without inflating it."""
    def boxes(items):
        return [(a,b,c-a,d-b) for k,a,b,c,d,*_ in items]
    large = consolidate(large)
    road = consolidate([r for r in road if r[2] > BAND[0]+6 and r[4] < BAND[1]-6])
    if not large or not road:
        return large or road
    iou = overlap(boxes(large),boxes(road))
    same = np.equal.outer([role(r[0]) for r in large],[role(r[0]) for r in road])
    good = (iou>=.43)&same
    ix, jx = linear_sum_assignment(-good.astype(float)*(min(iou.shape)+1+iou))
    merged, taken = list(large),set()
    for i,j in zip(ix,jx):
        if good[i,j]:
            taken.add(j)
            if road[j][5]>large[i][5]:
                merged[i] = road[j]
    merged.extend(r for j,r in enumerate(road) if j not in taken)
    return consolidate(merged)


def samples(whole, focus, side):
    from .field import read_run
    camera,band=read_run(whole),read_run(focus)
    if camera["config"]["videos"]!=band["config"]["videos"]:
        raise ValueError("Different sources")
    reports={}
    for key, labels in ANNOTATIONS.items():
        full={n:r for n,_,_,r in rows(whole,camera,key,side) if n in labels}
        zoom={n:r for n,_,_,r in rows(focus,band,key,band["runs"][0]["side"]) if n in labels}
        if set(full)!=set(labels) or set(zoom)!=set(labels):
            raise ValueError("Incomplete sample")
        paired={n:combine(full[n],zoom[n]) for n in labels}
        reports[key] = {str(p):totals([score_frame(key,n,d,p) for n,d in paired.items()])
                        for p in (.2,.25,.3,.35,.4,.45,.5)}
    return reports


def initial_overlap(ev, alt, match_frames, frame_limit=24):
    if abs(ev["frame"]-alt["frame"])>frame_limit or abs(ev["time"]-alt["time"])>.8:
        return None
    n=max(ev["frame"],alt["frame"])
    scores=[]
    for frame in range(n-7,n+1):
        if frame not in match_frames:
            continue
        first,other=match_frames[frame]
        def actor_iou(name):
            a,b=first.get(ev[name]),other.get(alt[name])
            if a is None or b is None:
                return 0.
            cover=max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))
            return cover/max(1.,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-cover)
        scores.append(min(actor_iou("walker"),actor_iou("vehicle")))
    if sum(x>=.4 for x in scores)<3:
        return None
    return round(sum(scores)/len(scores),4)


def agreement(first,second):
    from .field import timeline
    a,b=[json.loads((folder/"review.json").read_text()) for folder in (first,second)]
    if a["source_sha256"]!=b["source_sha256"] or a["fps"]!=b["fps"] or (a["step"],b["step"])!=(1,1):
        raise ValueError("Need the same full-rate recording")
    needed={n for e in a["events"]+b["events"] for n in range(e["frame"]-7,e["frame"]+1)}
    frames={}
    for left,right in zip(timeline(first),timeline(second),strict=True):
        n=left["n"]
        if n!=right["n"] or left["t"]!=right["t"]:
            raise ValueError("Misaligned tracks")
        if n in needed:
            frames[n]=[{x["id"]:x["box"] for x in row["states"]} for row in (left,right)]
    scores=np.zeros((len(a["events"]),len(b["events"])))
    for i,x in enumerate(a["events"]):
        for j,y in enumerate(b["events"]):
            scores[i,j]=initial_overlap(x,y,frames,round(a["fps"]*.8)) or 0
    ii,jj=linear_sum_assignment(-(scores>0).astype(float)*(min(scores.shape)+1+scores))
    matched=[]
    for i,j in zip(ii,jj):
        if scores[i,j]<=0:
            continue
        p,q=a["events"][i],b["events"][j]
        matched.append(dict(primary=p["id"],secondary=q["id"],case=p["case"],
                            frame=p["frame"],match_frame=q["frame"],same_pair_score=scores[i,j],
                            seconds_apart=round(abs(p["time"]-q["time"]),3)))
    return dict(primary=a["evidence_id"],secondary=b["evidence_id"],source_sha256=a["source_sha256"],
                rule="Cue times within 0.8 s and both actors IoU >= 0.40 on at least three of eight frames ending at the later cue.",
                caveat="Both models saw the same footage. Agreement is not validation.",
                first_pairs=len(a["events"]),second_pairs=len(b["events"]),matched=matched,
                first_only=[e["id"] for e in a["events"] if not any(m["primary"]==e["id"] for m in matched)],
                second_only=[e["id"] for e in b["events"] if not any(m["secondary"]==e["id"] for m in matched)])


def main():
    for key in ("blr3","blr15"):
        path=WORK/"baseline"/key
        check=agreement(path,WORK/"focused"/key)
        (path/"agreement.json").write_text(json.dumps(check,indent=2))
        print(key, len(check["matched"]),[p["frame"] for p in check["matched"]])
    report={str(side):samples(WORK/"market",WORK/"focus",side) for side in (768,1536)}
    (WORK/"comparison.json").write_text(json.dumps(report,indent=2))
    for side, value in report.items():
        for key,series in value.items():
            print(side,key,[(p,r["predictions"],r["matches"]) for p,r in series.items()])


if __name__=="__main__":
    main()

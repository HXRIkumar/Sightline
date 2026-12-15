"""Site-specific path evidence and after-the-fact checks from measured tracks."""
from collections import defaultdict
from dataclasses import dataclass, field
from math import hypot
import numpy as np


@dataclass
class Trail:
    kind: str
    frames: list = field(default_factory=list)
    times: list = field(default_factory=list)
    points: list = field(default_factory=list)
    rider: int = 0

    def record(self,n,t,s):
        self.frames.append(n)
        self.times.append(t)
        self.points.append(s.pos.round(5).tolist())
        self.rider += int(s.rider)


def pair_outcome(event, paths, horizon):
    """Describe observed separation only after logging all decisions."""
    a,b = [paths[event[k]] for k in ("walker","vehicle")]
    onset = event["time"]
    lookup = {n:p for n,t,p in zip(b.frames,b.times,b.points)
              if onset-.0001 <= t <= onset+horizon+.0001}
    seq = []
    for n,t,p in zip(a.frames,a.times,a.points):
        if n in lookup:
            if seq and t-seq[-1][1] > .21:
                break
            seq.append((n,t,hypot(p[0]-lookup[n][0],p[1]-lookup[n][1])))
    if not seq:
        return dict(status="missing_pair", samples=0)
    frame,t_min,dist = min(seq, key=lambda r:r[2])
    bounded = t_min-onset >= .10 and seq[-1][1]-t_min >= .12
    radius = event["forecast"]["radius"]
    status = "within_estimate" if dist <= radius else "above_estimate"
    # Entry to an oriented body and closest approach to its centre are different instants.
    centre = event["forecast"].get("motion","centre")=="centre"
    if not centre:
        status = "centre_distance_only"
    return dict(status=status if bounded else "incomplete", samples=len(seq),
                covered_s=round(seq[-1][1]-onset,3), minimum_frame=frame,
                minimum_road_widths=round(dist,4), to_minimum_s=round(t_min-onset,3) if bounded else None,
                forecast_error_s=round(t_min-onset-event["forecast"]["eta"],3) if bounded and centre else None,
                last_observation=seq[-1][0], min_to_envelope=round(dist/radius,3) if centre else None)


def crossings(paths):
    """Trace lateral movements inside the review polygon. Endpoints are observations only."""
    records = []
    for ident, track in paths.items():
        if track.kind != "person" or len(track.times)<7 or track.rider > .15*len(track.times):
            continue
        points = np.array(track.points)
        times = np.array(track.times)
        start = 0
        # Gaps in coverage and implausible steps cannot establish a continuous path.
        gaps = (np.diff(times)>.21)|(np.linalg.norm(np.diff(points,axis=0),axis=1)>.145)
        for stop in [*(np.flatnonzero(gaps)+1), len(times)]:
            stop = int(stop)
            p = points[start:stop]
            if len(p)>=7 and times[stop-1]-times[start] >= 1.:
                origin, dest = np.median(p[:3],axis=0), np.median(p[-3:],axis=0)
                dx,dy = dest-origin
                seconds = times[stop-1]-times[start]
                if .33 <= abs(dx) <= .6*seconds and abs(dx)>.75*abs(dy):
                    records.append(dict(id=ident, first=track.frames[start], last=track.frames[stop-1],
                                        seconds=round(seconds,3), direction="increasing_x" if dx>0 else "decreasing_x",
                                        start=origin.round(4).tolist(), end=dest.round(4).tolist(),
                                        road_widths=round(float(dx),3), sample_count=stop-start))
            start = stop
    return sorted(records,key=lambda r:r["first"])


def cases(events):
    """One review clip per approaching vehicle and episode, with the original pair timings."""
    result = []
    last = {}
    for e in events:
        key = e["vehicle"]
        parent = last.get(key)
        if not parent or e["time"] - parent["last_s"] > 1.25:
            parent = dict(id=f"C{len(result)+1:03}", vehicle=key, frame=e["frame"], time=e["time"],
                          walkers=[], events=[], reasons=[], last_s=e["time"])
            result.append(parent)
            last[key] = parent
        parent["events"].append(e["id"])
        parent["last_s"] = max(parent["last_s"], e["last_s"])
        if e["walker"] not in parent["walkers"]:
            parent["walkers"].append(e["walker"])
        for kind in ("preceding","obstruction"):
            if e[kind] and kind not in parent["reasons"]:
                parent["reasons"].append(kind)
        e["case"] = parent["id"]
    by_id = {e["id"]: e for e in events}
    for c in result:
        members = [by_id[i] for i in c["events"]]
        c["outcomes"] = [e["outcome"]["status"] for e in members]
        c["review"] = ("traffic_gap" if "preceding" in c["reasons"] else
                       "check_visibility" if c["reasons"] else "crossing")
        c["status"] = "unreviewed"
    return result


def cluster_crossings(routes, paths, events):
    """Count independent passage traces by where they cross the middle third of the road."""
    counts = defaultdict(list)
    for route in routes:
        path = paths[route["id"]]
        pts = [p for n,p in zip(path.frames,path.points) if route["first"]<=n<=route["last"]]
        # A single track may linger at a kerb. It contributes one interpolated crossing only.
        for (x,y),(u,v) in zip(pts,pts[1:]):
            if (x<=.5<u or u<=.5<x) and (u-x)*route["road_widths"]>0:
                depth = y+(.5-x)/(u-x)*(v-y)
                route["midpoint"] = [.5,round(depth,4)]
                counts[int(np.floor(depth/.25))].append(route)
                break
    out = []
    for i, appearances in counts.items():
        hits = {e["case"] for e in events for r in appearances if e["walker"]==r["id"]
                and r["first"] <= e["frame"] <= r["last"]}
        out.append(dict(depth_range=[i*.25,(i+1)*.25],
                        tracks=len(appearances), increasing=sum(r["road_widths"]>0 for r in appearances),
                        decreasing=sum(r["road_widths"]<0 for r in appearances),
                        track_ids=[r["id"] for r in appearances], cases=sorted(hits)))
    return sorted(out, key=lambda x:(-x["tracks"], -len(x["cases"]), x["depth_range"]))

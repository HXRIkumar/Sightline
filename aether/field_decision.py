"""Compare crossing demand and review evidence at the same physical location."""
from argparse import ArgumentParser
from collections import defaultdict
from math import floor, isfinite, sqrt
from pathlib import Path
import csv
import json

import numpy as np

from .field import signature, source, timeline
from .field_flow import Trail, crossings, cluster_crossings
from .field_run import CAMERAS, sha
from .field_site import Site, project_many


def interval(hits, n):
    """Descriptive Wilson interval. Repeated paths need not be independent."""
    if not 0 <= hits <= n:
        raise ValueError("Bad numerator or denominator")
    if not n:
        return None
    z = 1.95996398454
    p = hits/n
    middle = (p + z*z/(2*n))/(1 + z*z/n)
    delta = z*sqrt(p*(1-p)/n + z*z/(4*n*n))/(1 + z*z/n)
    return [round(max(0.,middle-delta),4),round(min(1.,middle+delta),4)]


def check_replay(folder, report):
    key = report["recording"]
    if (key != folder.name or report["step"] != 1 or report["source_sha256"] != sha(source(key))
            or report["reference_sha256"] != sha(source("blr3"))
            or signature([report["identity"],report["timeline_sha256"],report["cases"]]) != report["evidence_id"]):
        raise ValueError("Recording, camera reference or case manifest changed")
    paths, cues = {}, {}
    n = -1
    for n,row in enumerate(timeline(folder)):
        if row["n"] != n or abs(row["t"]-n/report["fps"]) > .002:
            raise ValueError("Discontinuous frame clock")
        for s in row["states"]:
            if s["label"] != 0 or not s["inside"]:
                continue
            tr = paths.setdefault(s["id"], Trail("person"))
            tr.frames.append(n)
            tr.times.append(row["t"])
            tr.points.append(s["road"])
            tr.rider += s["kind"] == "rider"
        for cue in row["cues"]:
            if cue["new"]:
                if cue["id"] in cues:
                    raise ValueError("Duplicate cue onset")
                cues[cue["id"]] = n, cue["walker"], cue["vehicle"]
    expected = {e["id"]:(e["frame"],e["walker"],e["vehicle"]) for e in report["events"]}
    if (n+1 != report["totals"]["sampled"] or n+1 != round(report["fps"]*report["seconds"])
            or cues != expected or len(expected) != len(report["events"])):
        raise ValueError("Missing frames or event mismatch")
    routes = crossings(paths)
    cluster_crossings(routes, paths, report["events"])
    if routes != report["crossing_traces"]:
        raise ValueError("Crossing traces differ from the measured positions")
    return paths


def passages(report):
    """Keep one exposure per continuous middle-line passage, including unflagged ones."""
    by_actor = defaultdict(list)
    traces = []
    key = report["recording"]
    for r in report["crossing_traces"]:
        if "midpoint" not in r:
            continue
        x,y = r["midpoint"]
        if not isfinite(y) or x != .5 or r["last"] < r["first"]:
            raise ValueError("Invalid road midpoint or interval")
        segment = dict(key=f"{key}-{r['id']}-{r['first']}", recording=key, walker=r["id"],
                       first=r["first"], last=r["last"], direction=r["direction"], depth=y,
                       start=r["start"], end=r["end"], events=[], vehicles=[])
        if any(a["last"] >= r["first"] and a["first"] <= r["last"] for a in by_actor[r["id"]]):
            raise ValueError("Overlapping passages for one walker")
        traces.append(segment)
        by_actor[r["id"]].append(segment)
    unlinked = []
    for e in report["events"]:
        match = next((r for r in by_actor[e["walker"]] if r["first"] <= e["frame"] <= r["last"]),None)
        if match is None:
            unlinked.append(e["id"])
            continue
        match["events"].append(e["id"])
        if e["vehicle"] not in match["vehicles"]:
            match["vehicles"].append(e["vehicle"])
    return traces, unlinked


def counts(rows):
    n = len(rows)
    flagged = sum(bool(r["events"]) for r in rows)
    return dict(passages=n, flagged=flagged, actors=len({(r["recording"],r["walker"]) for r in rows}),
                pairs=len({(r["recording"],r["walker"],v) for r in rows for v in r["vehicles"]}),
                cues=sum(len(r["events"]) for r in rows), share=round(flagged/n,4) if n else None,
                descriptive_95=interval(flagged,n),
                increasing=sum(r["direction"]=="increasing_x" for r in rows))


def scan(streams, keys, depth, width=.5, stride=.125, offset=0.):
    """Maximise the weakest detector's count. A flag must recur in each recording."""
    if (not streams or not keys or len(keys)!=len(set(keys))
            or not (0 < stride <= width <= depth) or not (0 <= offset < stride)):
        raise ValueError("Invalid scan settings")
    windows = []
    for i in range(1 + floor((depth-width-offset)/stride)):
        lo = i*stride+offset
        hi = lo+width
        details = {}
        for name, rows in streams.items():
            inside = [r for r in rows if lo <= r["depth"] < hi and r["recording"] in keys]
            details[name] = dict(**counts(inside), by_clip={
                k:counts([r for r in inside if r["recording"]==k]) for k in keys})
        repeated = all(v["flagged"] for d in details.values() for v in d["by_clip"].values())
        windows.append(dict(bounds=[lo,hi], repeated=repeated, models=details,
                            minimum_flagged=min(d["flagged"] for d in details.values()),
                            minimum_passages=min(d["passages"] for d in details.values())))
    windows.sort(key=lambda x:(x["repeated"],x["minimum_flagged"],x["minimum_passages"]), reverse=True)
    if not windows or not windows[0]["repeated"]:
        return dict(status="no_repetition", leaders=[], windows=windows)
    best = windows[0]
    leaders = [w["bounds"] for w in windows if w["repeated"] and
               (w["minimum_flagged"],w["minimum_passages"]) == (best["minimum_flagged"],best["minimum_passages"])]
    return dict(status="candidate" if len(leaders)==1 else "tied", leaders=leaders, windows=windows)


def compare_inputs(reports):
    if len(reports)<2:
        raise ValueError("Need at least two detector runs")
    primary = next(iter(reports.values()))
    first = next(iter(primary.values()))
    for family,clips in reports.items():
        if set(clips)!=set(CAMERAS):
            raise ValueError("All models must have the same two recordings")
        preset = next(iter(clips.values()))
        for key,r in clips.items():
            if (any(r[k] != first[k] for k in ("reference_sha256","geometry","depth_factor",
                                               "policy","start_score","track_gap","step"))
                    or any(r[k]!=primary[key][k] for k in ("source_sha256","fps","seconds","recording"))
                    or any(r[k]!=preset[k] for k in ("detector_weights","side"))):
                raise ValueError("Incompatible recordings, calibration or tracking settings in "+family)
    if len({clips["blr3"]["detector_weights"] for clips in reports.values()})<2:
        raise ValueError("Duplicate detector weights do not establish agreement")
    return first


def decide(models, output):
    reports = {name:{k:json.loads((folder/k/"review.json").read_text()) for k in CAMERAS}
               for name,folder in models.items()}
    first = compare_inputs(reports)
    site = Site(**first["geometry"])
    depth = site.depth*first["depth_factor"]
    streams, details = {}, {}
    for name,clips in reports.items():
        streams[name], details[name] = [], {}
        for key,r in clips.items():
            check_replay(models[name]/key, r)
            traces, unlinked = passages(r)
            streams[name].extend(traces)
            details[name][key] = dict(model=r["detector"],side=r["side"],hash=r["detector_weights"],
                report=sha(models[name]/key/"review.json"),evidence_id=r["evidence_id"],
                source=r["source_sha256"], time_s=r["seconds"], frames=r["totals"]["sampled"],
                partial=len(r["crossing_traces"])-len(traces), registered=r["totals"]["sampled"]-r["totals"]["unregistered"],
                unlinked_events=unlinked, **counts(traces))
    keys = list(CAMERAS)
    main = scan(streams,keys,depth)
    sensitivity = {}
    for name,candidates,recordings,options in [
        ("shifted_grid",streams,keys,dict(offset=.0625)),
        ("fixed_bands",streams,keys,dict(stride=.5)),
        ("double_width",streams,keys,dict(width=1.)),
        *((key,streams,[key],{}) for key in keys),
        *((name,{name:rows},keys,{}) for name,rows in streams.items())]:
        test = scan(candidates,recordings,depth,**options)
        sensitivity[name] = dict(status=test["status"],leaders=test["leaders"])
    primary = next(iter(streams))
    selected = None
    if main["status"] == "candidate":
        lo,hi = main["leaders"][0]
        poly = project_many(np.linalg.inv(site.projection(first["depth_factor"])),[[0,lo],[1,lo],[1,hi],[0,hi]])
        selected = dict(bounds=[lo,hi], polygon_in_reference=poly.round(1).tolist(),
                        traces=[x["key"] for x in streams[primary] if lo<=x["depth"]<hi],
                        check="Walk both kerbs opposite this band. Count where people enter and leave. "
                              "Check whether waiting vehicles screen walking routes from turning traffic. "
                              "Repeat at other times before proposing any street change.")
    decision = dict(site=site.name, reference=first["reference_sha256"], reference_frame=0,
        primary=primary, seconds=round(sum(x["seconds"] for x in reports[primary].values()),3),
        status=main["status"], selected=selected, sensitivity=sensitivity, inputs=details,
        method="Exploratory scan. A passage crosses the modelled road centre during a continuous lateral track. "
               "A flag is a moving-vehicle cue anywhere on that passage. Count each passage once. "
               "Slide a half-road-width band every eighth of a width. Require evidence in each clip and run. "
               "Rank by the smallest flagged count across runs, then the smallest passage count. Abstain on a tie.",
        limits="Two recordings of one street. Counts can split or miss people. Midpoints do not determine kerb entry. "
               "Windows overlap. Wilson intervals describe sample proportions only. "
               "Clips, detector runs and walkers are correlated. No validated conflict rate or safe crossing location.",
        scan=main, passages=streams)
    output.mkdir(parents=True,exist_ok=False)
    (output/"decision.json").write_text(json.dumps(decision,indent=2,allow_nan=False))
    with (output/"passages.csv").open("x",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("model","recording","walker","first_s","last_s","midpoint","direction",
                         "in_selected_band","events","vehicles"))
        for name,rows in streams.items():
            for row in rows:
                fps=reports[name][row["recording"]]["fps"]
                writer.writerow([name,row["recording"],row["walker"],round(row["first"]/fps,3),
                                 round(row["last"]/fps,3),row["depth"],row["direction"],
                                 (lo<=row["depth"]<hi) if selected else "",
                                 " ".join(row["events"])," ".join(map(str,row["vehicles"]))])
    return decision


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("runs",nargs="+",type=Path)
    args=parser.parse_args()
    if len({p.name for p in args.runs})!=len(args.runs):
        parser.error("Use distinct folder names")
    result=decide({p.name:p for p in args.runs},args.output)
    print(result["status"],result["scan"]["leaders"],result["sensitivity"])

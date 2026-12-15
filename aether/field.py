"""Replay a recorded camera into a local, evidence-linked street crossing review."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import csv
import gzip
import json
import tempfile

import cv2
import numpy as np

from .field_audit import timing
from .field_flow import Trail, cases, cluster_crossings, crossings, pair_outcome
from .field_local import DIGEST
from .field_monitor import Monitor, Policy, PREDICTORS
from .field_run import CACHE, CAMERAS, ROOT, WORK, ensure, rows, sha, validate
from .field_site import Site, presets, register
from .field_tracks import CameraTracks


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def signature(value):
    return sha256(encoded(value).encode()).hexdigest()


def align(video, reference, site, info, step, cache):
    if sha(video) != info["sha256"]:
        raise ValueError("The input is not the analysed recording")
    if tuple(site.shape) != (info["width"],info["height"]):
        raise ValueError("Camera dimensions differ from site configuration")
    indices = set(range(0,info["count"],step))
    tag = signature(dict(site=asdict(site), video=info["sha256"], reference=sha(reference),
                         opencv=cv2.__version__, algorithm=sha(Path(__file__).with_name("field_site.py")),
                         count=info["count"], step=step))
    cache.mkdir(exist_ok=True,parents=True)
    target = cache/(tag+".json")
    if target.exists():
        content = json.loads(target.read_text())
        data = content["frames"]
        if content["key"] != tag or content["digest"] != signature(data) or set(map(int,data)) != indices:
            raise ValueError("Registration cache does not match the source")
        return {int(i):r for i,r in data.items()}
    data = register(video, reference, site, indices, info["count"])
    data = {str(i):r for i,r in data.items()}
    if set(map(int,data)) != indices:
        raise ValueError("Incomplete registration")
    with tempfile.NamedTemporaryFile(dir=cache,mode="w",delete=False) as file:
        file.write(encoded(dict(key=tag,digest=signature(data),frames=data)))
    Path(file.name).replace(target)
    return {int(i):r for i,r in data.items()}


def source(key,path=None):
    if path is not None:
        return path
    if key in CAMERAS:
        return ensure(key)
    if key=="murcia":
        return ROOT/"research/sightline/study/drone.mp4"
    if key in ("h2","h230","h700"):
        return CACHE/(key+".mp4")
    raise ValueError("Specify --video and --site for a new camera")


def read_run(folder):
    meta = json.loads((folder/"results.json").read_text())
    if meta["hardware"]=="CPU":
        if meta["weights"]!=DIGEST or meta["precision"]!="FP32":
            raise ValueError("Unexpected local detector")
    else:
        config = json.loads((folder/"config.json").read_text())
        if config.get("profile") == "sequential":
            from .field_speed import validate_speed
            validate_speed(folder,meta,config)
        elif "band" in config:
            from .field_focus import validate_focus
            validate_focus(folder,meta,config)
        else:
            validate(folder,meta,config)
    return meta


def setup(meta,key,side,path=None,site=None,reference=None,cache=None):
    info, = [v for v in meta["config"]["videos"] if v["key"]==key]
    job, = [r for r in meta["runs"] if r["source"]==key and r["side"]==side]
    times = info["timestamps"]
    step = job["step"]
    if (len(times)!=info["count"] or not np.isfinite(times).all() or times[0] != 0
            or min(np.diff(times))<=0 or step/info["fps"] > .2):
        raise ValueError("A continuous source at five or more samples/s is needed")
    video = source(key,path)
    ref = reference or (source("blr3") if key in CAMERAS else video)
    site = site or presets(key)
    if meta["config"].get("profile")=="sequential" and meta["config"].get("registration"):
        from .field_speed import recorded_fits
        if (sha(video)!=info["sha256"] or sha(ref)!=meta["config"]["camera_reference"]
                or site!=presets(key)):
            raise ValueError("Logged transforms require the original camera, site and reference")
        reg = recorded_fits(job)
    else:
        reg = align(video,ref,site,info,step,cache or CACHE/"align")
    return info,job,site,reg,sha(ref)


def timeline(folder):
    report = json.loads((folder/"review.json").read_text())
    path = folder/"tracks.jsonl.gz"
    if sha(path) != report["timeline_sha256"]:
        raise ValueError("Track evidence changed")
    with gzip.open(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def queue_csv(path, report):
    with path.open("w", newline="") as export:
        writer = csv.writer(export)
        writer.writerow(("recording","case","event","frame","cue_seconds","person_track",
                         "vehicle_track","forecast_seconds","prior_vehicle","possible_obstruction",
                         "observed_result","seconds_to_observed_min","source_sha256"))
        for e in report["events"]:
            writer.writerow((report["recording"],e["case"],e["id"],e["frame"],e["time"],
                             e["walker"],e["vehicle"],e["forecast"]["eta"],
                             (e["preceding"] or {}).get("id"),(e["obstruction"] or {}).get("id"),
                             e["outcome"]["status"], e["outcome"].get("to_minimum_s"),report["source_sha256"]))


def analyse(folder, meta, key, side, output, *, site=None, path=None, reference=None,
            policy=Policy(), depth=1., score=.39, track_gap=.20, extra=None, keep=True, motion="centre"):
    cv2.setNumThreads(1)
    info,job,site,reg,ref = setup(meta,key,side,path,site,reference)
    tracker, monitor = CameraTracks(site,score,depth,track_gap), Monitor(policy,motion=motion)
    paths, totals, times, alignment = {}, Counter(), [], []
    identity = dict(source=info["sha256"], reference=ref, site=asdict(site),
                    depth=depth, side=side, step=job["step"], weights=meta["weights"],
                    policy=asdict(policy), start_score=score, track_gap=track_gap,
                    shards=[s[1] for s in job["chunks"]])
    if motion!="centre":
        identity["motion"]=motion
    if "registration_sha256" in job:
        identity["registration"]=job["registration_sha256"]
    if extra is not None:
        folder2, meta2 = extra
        from .field_merge import combine
        v2, = [v for v in meta2["config"]["videos"] if v["key"]==key]
        if v2 != info:
            raise ValueError("Mismatched recordings")
        other, = [s for s in meta2["runs"] if s["source"]==key]
        if job["step"] != other["step"]:
            raise ValueError("Mismatched sampling")
        alt = rows(folder2,meta2,key,other["side"])
        identity.update(extra=meta2["weights"],extra_shards=[s[1] for s in other["chunks"]])
    output.mkdir(exist_ok=True,parents=True)
    begin = perf_counter()
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        tmp = Path(tmp)
        stream = tmp/"tracks.jsonl.gz"
        with stream.open("wb") as file, gzip.GzipFile(fileobj=file, mode="wb", mtime=0, compresslevel=2) as zipped:
            for n, ms, full, raw in rows(folder,meta,key,side):
                fit = reg[n]
                t = info["timestamps"][n]
                if extra is not None:
                    m, _, _, cropped = next(alt)
                    if m!=n:
                        raise ValueError("Frame mismatch in fusion")
                start = perf_counter()
                if extra is not None:
                    raw = combine(raw,cropped)
                states = tracker.update(t,raw,fit[0] if fit else None)
                cues = monitor.update(n,t,states,fit is not None)
                times.append((perf_counter()-start)*1e3)
                if fit:
                    alignment.append(fit[2])
                counts = Counter()
                for s in states:
                    if s.observed>=3:
                        counts[s.category] += 1
                    if s.inside:
                        if s.id not in paths:
                            paths[s.id] = Trail("person" if s.label==0 else s.category)
                        paths[s.id].record(n,t,s)
                totals["sampled"] += 1
                totals["active_peak"] = max(totals["active_peak"],sum(counts.values()))
                totals["co_present"] += int(any(s.inside and s.category=="person" for s in states)
                                          and any(s.inside and s.category in ("cycle","vehicle") for s in states))
                totals["cue_frames"] += bool(cues)
                totals["notifications"] += sum(c["new"] for c in cues)
                totals["unregistered"] += fit is None
                if keep:
                    entry = dict(n=n,t=t,transform=fit[0] if fit else None,
                                 detected=len(raw),counts=counts,states=[s.record() for s in states],
                                 cues=cues,predict_ms=ms)
                    zipped.write((encoded(entry)+"\n").encode())
        if extra is not None and next(alt,None) is not None:
            raise ValueError("Incomplete primary recording")
        if not alignment:
            raise ValueError("Registration failed throughout. No measurements available.")
        monitor.close(n,t)
        if len(monitor.events)!=totals["notifications"]:
            raise ValueError("Duplicate or missing notification")
        remote_agreement = None
        if ("registration_sha256" in job and policy==Policy() and depth==1. and score==.39
                and track_gap==.20 and extra is None and motion=="centre"):
            remote_agreement = monitor.events==job["events"]
            if not remote_agreement:
                raise ValueError("Logged detections and transforms failed exact remote decision replay")
        for event in monitor.events:
            event["outcome"] = pair_outcome(event,paths,policy.horizon)
        routes = crossings(paths)
        groups = cases(monitor.events)
        bands = cluster_crossings(routes,paths,monitor.events)
        report = dict(recording=key, site=site.name, source_sha256=info["sha256"], reference_sha256=ref,
                      identity=signature(identity), detector=meta["model"], fps=info["fps"],
                      seconds=round(info["timestamps"][-1]+1/info["fps"],3), step=job["step"], side=side,
                      detector_weights=meta["weights"], geometry=asdict(site), policy=asdict(policy),
                      start_score=score, track_gap=track_gap, depth_factor=depth, motion=motion,
                      totals=totals, events=monitor.events, cases=groups,
                      crossing_traces=routes, midpoint_bands=bands, cpu_tracking_policy_ms=timing(times),
                      replay_wall_s=round(perf_counter()-begin,3), registration_px=timing(alignment),
                      units="Time in source seconds, positions in approximate road widths. Frame indices start at zero.",
                      qualification="Offline review cues. Inferred routes and view obstruction need on-site confirmation. "
                                    "A recorded outcome does not measure the effect of an intervention.")
        if extra is not None:
            report.update(secondary=meta2["model"],secondary_side=other["side"])
        if remote_agreement is not None:
            report["exact_remote_decisions"]=remote_agreement
        if keep:
            report["timeline_sha256"] = sha(stream)
            report["evidence_id"] = signature([report["identity"],report["timeline_sha256"],groups])
            (tmp/"review.json").write_text(json.dumps(report,indent=2,allow_nan=False))
            queue_csv(tmp/"queue.csv",report)
            for name in ("tracks.jsonl.gz","queue.csv","review.json"):
                (tmp/name).replace(output/name)
        return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=WORK/"market")
    parser.add_argument("--out", type=Path, default=WORK/"analysis")
    parser.add_argument("--site", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--side", type=int)
    parser.add_argument("--key")
    parser.add_argument("--extra",type=Path)
    parser.add_argument("--start-score",type=float,default=.39)
    parser.add_argument("--track-gap",type=float,default=.20)
    parser.add_argument("--motion",choices=PREDICTORS,default="centre")
    args = parser.parse_args()
    if not .14<=args.start_score<=1:
        parser.error("Choose a valid detection score")
    if not .05<=args.track_gap<=.50:
        parser.error("Choose a valid track gap")
    meta = read_run(args.folder)
    other = (args.extra,read_run(args.extra)) if args.extra else None
    keys = [args.key] if args.key else [v["key"] for v in meta["config"]["videos"]]
    side = args.side or meta["runs"][0]["side"]
    for key in keys:
        if key not in {v["key"] for v in meta["config"]["videos"]} or not key.isalnum():
            parser.error("Unknown recording")
        result = analyse(args.folder,meta,key,side,args.out/key,path=args.video,
                         site=Site.read(args.site) if args.site else None,reference=args.reference,
                         score=args.start_score,track_gap=args.track_gap,extra=other,motion=args.motion)
        print(key,dict(result["totals"]),"cases",len(result["cases"]),"routes",len(result["crossing_traces"]),
              "reasons",dict(Counter(c["review"] for c in result["cases"])),flush=True)


if __name__=="__main__":
    main()

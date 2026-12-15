"""Produce masked review assignments and verify the link to each original frame."""
from argparse import ArgumentParser
from collections import defaultdict
from math import dist
from pathlib import Path
import csv
import json
import random
import subprocess
import tempfile

import cv2

from .field import source, timeline
from .field_run import CAMERAS, sha
from .media import ffmpeg


def evidence_bounds(event, report):
    fps = report["fps"]
    pre = round(.5*fps)
    post = round(report["policy"]["horizon"]*fps)
    return (max(0,event["first_candidate"]-pre),
            min(report["totals"]["sampled"],event["last"]+post+1))


def together(left,right,lo,hi,fps,point=None):
    streak=0
    for n in range(lo,hi):
        near=n in left and n in right
        if near:
            near=(dist(left[n],right[n])<=.2 if point is None else
                  max(dist(p,point) for p in (left[n],right[n]))<=.2)
        streak=streak+1 if near else 0
        if streak>=max(3,round(.15*fps)):
            return True
    return False


def spatial_link(a,b,spans,tracks,lo,hi,fps):
    for x,y in ((a,b),(b,a)):
        if together(tracks[x["walker"]],tracks[y["vehicle"]],lo,hi,fps):
            return "shared_passing_space"
    p,q=[e["forecast"]["target"] for e in (a,b)]
    if dist(p,q)>.2:
        return None
    midpoint=[(x+y)*.5 for x,y in zip(p,q,strict=True)]
    # The two pairs must each actually reach the area. Similar forecasts alone are insufficient.
    if all(together(tracks[e["walker"]],tracks[e["vehicle"]],e["frame"],span[1],fps,midpoint)
           for e,span in zip((a,b),spans,strict=True)):
        return "same_observed_area"
    return None


def episode_edges(events, spans, tracks, fps, *, spatial=False):
    """Find overlapping views of the same mover or the same walking group."""
    links = {}
    for j,b in enumerate(events):
        for i in range(j):
            a = events[i]
            lo,hi = max(spans[i][0],spans[j][0]), min(spans[i][1],spans[j][1])
            if hi <= lo:
                continue
            for actor in ("walker","vehicle"):
                if a[actor]!=b[actor]:
                    continue
                points = tracks[a[actor]]
                frames = sorted(n for n in points if a["frame"]<=n<=b["frame"])
                if (frames and frames[0]==a["frame"] and frames[-1]==b["frame"] and
                        all((v-u)/fps<=.21 for u,v in zip(frames,frames[1:]))):
                    links[i,j] = "shared_"+actor
                    break
            if (i,j) in links:
                continue
            x,y = [tracks[e["walker"]] for e in (a,b)]
            # Two simultaneous groups in opposite parts of the camera remain distinct.
            if together(x,y,lo,hi,fps):
                links[i,j] = "co_present_walkers"
            if (i,j) not in links and x and y:
                tail,head = max(x),min(y)
                if (0 < (head-tail)/fps <= .5 and lo<=tail<head<hi
                        and dist(x[tail],y[head]) <= .06 + .35*(head-tail)/fps):
                    links[i,j] = "adjacent_track_ends"
            if spatial and (i,j) not in links:
                link=spatial_link(a,b,(spans[i],spans[j]),tracks,lo,hi,fps)
                if link:
                    links[i,j]=link
    return links


def components(indices,edges):
    unseen = set(indices)
    while unseen:
        seen = {min(unseen)}
        pending = list(seen)
        while pending:
            j = pending.pop()
            for i in unseen - seen:
                if (min(i,j),max(i,j)) in edges:
                    seen.add(i)
                    pending.append(i)
        unseen -= seen
        yield sorted(seen)


def episodes(report, rows, max_seconds=12, *, spatial=False):
    """Keep one uninterrupted camera excerpt per group, preserving every cue."""
    if report["step"]!=1:
        raise ValueError("A continuous full-rate replay is needed")
    events = sorted(report["events"],key=lambda e:e["frame"])
    fps = report["fps"]
    tracks = defaultdict(dict)
    wanted = {e[k] for e in events for k in ("walker","vehicle")}
    for row in rows:
        for s in row["states"]:
            if s["id"] in wanted and s["inside"]:
                tracks[s["id"]][row["n"]] = s["road"]
    for e in events:
        if any(e["frame"] not in tracks[e[k]] for k in ("walker","vehicle")):
            raise ValueError("Actor missing at decision")
    spans = [evidence_bounds(e,report) for e in events]
    if any(hi<=lo or hi-lo>round(max_seconds*fps) for lo,hi in spans):
        raise ValueError("Increase the clip budget to retain all observed evidence")
    edges = episode_edges(events,spans,tracks,fps,spatial=spatial)
    # Two unrelated walkers may interleave. Do not split the first walk at the second's onset.
    groups = [job for group in components(range(len(events)),edges)
              for job in split_episode(report,events,spans,edges,group,max_seconds)]
    return sorted(groups,key=lambda job:job["start"])


def split_episode(report,events,spans,edges,group,max_seconds):
    fps = report["fps"]
    # Minimise replayed frames first. Splitting cannot cut a pair's evidence interval.
    best=[(0,0,[])]
    for stop in range(1,len(group)+1):
        choices=[]
        for start in range(stop-1,-1,-1):
            block=group[start:stop]
            left=min(spans[i][0] for i in block)
            right=max(spans[i][1] for i in block)
            if right-left>round(max_seconds*fps):
                break
            if len(next(components(block,edges)))!=len(block):
                continue
            records=[events[i] for i in block]
            links=[[events[i]["id"],events[j]["id"],edge] for (i,j),edge in edges.items()
                   if i in block and j in block]
            item=dict(recording=report["recording"],start=left,stop=right,fps=fps,
                      events=[e["id"] for e in records],cases=sorted({e["case"] for e in records}),
                      links=links,source_sha256=report["source_sha256"],evidence_id=report["evidence_id"])
            frames,count,prev=best[start]
            choices.append((frames+right-left,count+1,prev+[item]))
        best.append(min(choices,key=lambda c:c[:2]))
    return best[-1][2]


def compact(baseline, out, seed=317, *, spatial=False):
    from .field_decision import check_replay
    jobs=[]
    pairs=[]
    comparisons=[]
    limit=20 if spatial else 12
    for key in CAMERAS:
        folder=baseline/key
        r=json.loads((folder/"review.json").read_text())
        check_replay(folder,r)
        rows=list(timeline(folder))
        items=episodes(r,rows,max_seconds=limit,spatial=spatial)
        if spatial:
            for ceiling in (12,15,20):
                for include_space in (False,True):
                    jobs_at_limit=episodes(r,rows,max_seconds=ceiling,spatial=include_space)
                    comparisons.append(dict(recording=key,maximum_s=ceiling,spatial=include_space,
                                            clips=len(jobs_at_limit),pairs=sum(len(s["events"]) for s in jobs_at_limit),
                                            frames=sum(s["stop"]-s["start"] for s in jobs_at_limit),fps=r["fps"]))
        if sorted(e for it in items for e in it["events"]) != sorted(e["id"] for e in r["events"]):
            raise ValueError("Incomplete compact queue")
        jobs.extend(items)
        for e in r["events"]:
            job,=[it for it in items if e["id"] in it["events"]]
            lo,hi=evidence_bounds(e,r)
            if job["start"]>lo or job["stop"]<hi:
                raise ValueError("Incomplete context for "+e["id"])
            pairs.append((job,e,lo,hi,hi>e["last"]+round(r["fps"]*r["policy"]["horizon"])))
    if out.exists():
        raise FileExistsError("Use a fresh packet directory")
    out.parent.mkdir(parents=True,exist_ok=True)
    random.Random(seed).shuffle(jobs)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/"packet"
        blind=stage/"clips"
        blind.mkdir(parents=True)
        for i,job in enumerate(jobs,1):
            job["file"]=f"P{i:03}.mp4"
        for key in CAMERAS:
            cut(source(key),[it for it in jobs if it["recording"]==key],blind)
        with (stage/"pairs.csv").open("x",newline="") as f:
            writer=csv.writer(f)
            writer.writerow(("file","recording","event","case","walker","vehicle","source_frame","source_s",
                             "clip_frame","first_needed","stop_exclusive","full_horizon"))
            for j,e,lo,hi,full in pairs:
                writer.writerow([j["file"],j["recording"],e["id"],e["case"],e["walker"],e["vehicle"],
                                 e["frame"],e["time"],e["frame"]-j["start"],lo,hi,full])
        manifest=dict(seed=seed,clips=jobs,pairs=len(pairs),
                      original_cases=len({(j["recording"],e["case"]) for j,e,*_ in pairs}),
                      playback_seconds=round(sum((j["stop"]-j["start"])/j["fps"] for j in jobs),3),
                      rule="Half a second before initial evidence through the last forecast horizon or source end. "
                           "Overlapping windows with connected actors. "+(
                           "Includes observed shared areas within 0.2 road widths. Up to 20 seconds per excerpt."
                           if spatial else "Up to 12 seconds per continuous excerpt."),
                      limits="Counts playback only. All pairs still need review. See the original randomised set for controls.")
        if spatial:
            manifest.update(sensitivity=comparisons,maximum_s=limit,spatial=True)
        (stage/"key.json").write_text(json.dumps(manifest,indent=2))
        stage.rename(out)
    print(len(jobs),"excerpts",len(pairs),"pairs",manifest["playback_seconds"],"seconds")


def assignments(report, active_frames, rng, seconds=6):
    fps = report["fps"]
    size = round(seconds * fps)
    count = round(report["seconds"] * fps)
    if report["step"] != 1 or count < size:
        raise ValueError("Need full-rate footage longer than one clip")
    events = {e["id"]: e for e in report["events"]}
    jobs = []
    for case in report["cases"]:
        members = [events[k] for k in case["events"]]
        first = min(e["frame"] for e in members)
        last = max(e["last"] for e in members)
        after = round(fps * report["policy"]["horizon"])
        lo = max(0, min(count, last + after + 1) - size)
        hi = min(first - round(.5 * fps), count-size)
        if hi < lo:
            raise ValueError("Increase clip duration to cover all pair observations")
        start = max(lo, min(hi, first - rng.randint(round(1.2*fps), round(2.8*fps))))
        jobs.append(dict(case=case["id"], events=case["events"], start=start, stop=start+size))
    # Draw disjoint controls from gaps in actual cue frames, including the ends of clips.
    left = 0
    for frame in sorted(set(active_frames) | {count}):
        n = (frame-left)//size
        if n:
            start = left + rng.randint(0, frame-left-n*size)
            for j in range(n):
                jobs.append(dict(case=None, events=[], start=start+j*size, stop=start+(j+1)*size))
        left = frame + 1
    for item in jobs:
        item.update(recording=report["recording"], fps=fps, source_sha256=report["source_sha256"],
                    evidence_id=report["evidence_id"])
    return jobs


def credit(key):
    cam = CAMERAS[key]
    return (cam.author + " / https://commons.wikimedia.org/wiki/File:" + cam.url.rsplit("/", 1)[1] +
            " / " + cam.terms + " https://creativecommons.org/licenses/by-sa/4.0/ / muted excerpt")


def check_clip(path, expected, fps):
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        if not capture.isOpened() or abs(capture.get(cv2.CAP_PROP_FPS)-fps) > .001:
            raise ValueError(f"Invalid rate for {path}")
        n = 0
        while capture.grab():
            n += 1
        if n != expected:
            raise ValueError(f"Frame count {n} differs from {expected} in {path}")
    finally:
        capture.release()


def cut(source_path, items, folder):
    """Trim by decoded frame number. Keep identical encoding and metadata for all cases."""
    for i in range(0, len(items), 5):
        block = items[i:i+5]
        cmd = [ffmpeg(), "-v", "error", "-nostdin", "-threads", "2", "-i", str(source_path)]
        for item in block:
            vf = (f"trim=start_frame={item['start']}:end_frame={item['stop']},"
                  f"setpts=N/({item['fps']}*TB),scale=720:1280:flags=lanczos")
            cmd += ["-map", "0:v:0", "-an", "-map_metadata", "-1", "-vf", vf, "-threads", "1",
                    "-r", str(item["fps"]), "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", "-metadata", "comment="+credit(item["recording"]),
                    str(folder / item["file"])]
        subprocess.run(cmd, check=True)
        for item in block:
            path = folder / item["file"]
            check_clip(path, item["stop"]-item["start"], item["fps"])
            item["sha256"] = sha(path)
        print("Verified", len(block), "excerpts", flush=True)


def prepare(baseline, out, seed):
    rng = random.Random(seed)
    jobs, sources = [], {}
    for key in CAMERAS:
        folder = baseline/key
        report = json.loads((folder/"review.json").read_text())
        path = source(key)
        if report["recording"] != key or sha(path) != report["source_sha256"]:
            raise ValueError("Wrong source for review")
        active = {r["n"] for r in timeline(folder) if r["cues"]}
        sources[key] = path
        jobs.extend(assignments(report, active, rng))
    rng.shuffle(jobs)
    if out.exists():
        raise FileExistsError("Use a fresh folder for the review set")
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/"packet"
        blind = stage/"clips"
        blind.mkdir(parents=True)
        for idx, item in enumerate(jobs, 1):
            item["file"] = f"R{idx:03}.mp4"
        for key, path in sources.items():
            cut(path, sorted([j for j in jobs if j["recording"] == key], key=lambda j:j["start"]), blind)
        with (blind/"observations.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("file", "reviewer_type", "pedestrian_description", "vehicle_description",
                             "first_visible_frame", "closest_frame", "visible_response",
                             "obstruction_evidence", "decision", "uncertainty"))
            writer.writerows([[j["file"]] + [""] * 9 for j in jobs])
        manifest = dict(seed=seed, units="Zero-based frames. Source frame = start + clip frame. Stop excluded.",
                        labels="Record one row per pair. Use accept, reject or uncertain. Leave unknown times blank.",
                        cases=sum(j["case"] is not None for j in jobs), clips=jobs)
        (stage/"key.json").write_text(json.dumps(manifest, indent=2))
        stage.rename(out)
    print("Original cases", manifest["cases"], "total clips", len(jobs))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=317)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--compact",action="store_true")
    mode.add_argument("--spatial",action="store_true")
    args = parser.parse_args()
    if args.compact or args.spatial:
        compact(args.baseline,args.output,args.seed,spatial=args.spatial)
    else:
        prepare(args.baseline,args.output,args.seed)

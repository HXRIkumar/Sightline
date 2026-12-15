"""Common tracker for real detections and explicitly labeled observation replay."""
from collections import defaultdict
from time import perf_counter
import numpy as np

from .engine import Detection, Grid, Scheduler, Tracker, fuse, neighbors
from .metrics import evaluate
from .motion import CameraMotion, SIZE


def from_labels(frame, grid, scan):
    # Strip source IDs. Unselected labels never enter the tracker.
    observations = []
    for _,kind,x,y,w,h in frame:
        if scan.global_pass or grid.cell(x+w/2,y+h/2) in scan.cells:
            observations.append(Detection(kind, (x,y,w,h), 1.0))
    return observations


def process(scene, mode, budget, frames, detector=None, previews=None, threshold=.28):
    if not 1 <= frames <= len(scene["frames"]):
        raise ValueError("Frame count outside this scene")
    grid = Grid(scene["width"], scene["height"])
    tracker = Tracker(grid,threshold)
    scheduler = Scheduler(grid, mode, budget)
    simulation = detector is None
    output, raw, steps, timings = [], [], [], []
    stage = defaultdict(float)
    camera = CameraMotion(grid)
    count = 0
    radius = round(grid.width/30)
    if not simulation:
        import cv2
    start = perf_counter()
    for i in range(frames):
        tick = perf_counter()
        if simulation:
            gray = next(previews) if previews is not None else None
        else:
            frame = detector.frame()
            decoded = perf_counter()
            gray = cv2.cvtColor(cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA),
                                cv2.COLOR_BGR2GRAY)
        shift, motion = (camera.measure(gray) if gray is not None
                         else ((0.,0.),np.zeros(len(grid.tiles))))
        tracker.predict(shift)
        scan = scheduler.plan(i,tracker.tracks,motion)
        planned = perf_counter()
        if simulation:
            obs = from_labels(scene["frames"][i],grid,scan)
        else:
            candidates = list(detector.detect(frame,grid,scan))
            detected = perf_counter()
            obs = fuse(candidates)
            raw.append([[j,d.kind,*[float(v) for v in d.box],round(d.score*1000)]
                        for j,d in enumerate(obs)])
        fused = perf_counter()
        tracks = tracker.update(obs,scan)
        tracked = perf_counter()
        edges = neighbors(tracker.tracks,radius)
        if simulation:
            for track in tracks:
                track[6] = None
        output.append(tracks)
        steps.append(dict(globalPass=scan.global_pass, tiles=scan.cells, weights=scan.scores,
                          ages=scan.ages, components=scan.components, reasons=scan.reasons,
                          observed=len(obs), links=edges, shift=[round(d,2) for d in shift]))
        count += scan.calls
        finished = perf_counter()
        timings.append((finished-tick)*1000)
        if not simulation:
            for name,millis in detector.phase_ms.items():
                stage[name] += millis
            for name,duration in (("videoDecode",decoded-tick),("motionAndPlanning",planned-decoded),
                                  ("detectorTotal",detected-planned),("fusion",fused-detected),
                                  ("association",tracked-fused),("graphAndExport",finished-tracked)):
                stage[name] += duration*1000
        if not simulation and (i+1)%50 == 0:
            print(f"{mode}   {i+1}/{frames} frames", flush=True)
    elapsed = perf_counter() - start
    truth, ignored = scene["frames"][:frames], scene["ignore"][:frames]
    metrics = evaluate(truth,output,ignored)
    metrics.update(peak=max(map(len,output)), observations=sum(s["observed"] for s in steps),
                   peakObserved=max(sum(row[7]==0 for row in frame) for frame in output),
                   peakMatched=max(evaluate([gt],[pred],[mask],identity=False)["tp"]
                                   for gt,pred,mask in zip(truth,output,ignored)),
                   projected=sum(row[7]>0 for frame in output for row in frame))
    report = dict(mode=mode, kind="replay" if simulation else "inference", budget=budget,
                  frames=output, steps=steps, radius=radius, metrics=metrics)
    if not simulation:
        metrics.update(calls=count,seconds=round(elapsed,5),fps=round(frames/elapsed,3),
                       p50=round(float(np.percentile(timings,50)),3),
                       p95=round(float(np.percentile(timings,95)),3),
                       detection=evaluate(truth,[[d for d in frame if d[6]>=round(threshold*1000)] for frame in raw],
                                          ignored,identity=False),
                       stageMs={key:round(value,3) for key,value in stage.items()})
        if count != detector.calls:
            raise ValueError(f"Unexpected model call count {detector.calls} vs {count}")
        report.update(detections=raw, frameMs=[round(t,4) for t in timings])
    return report

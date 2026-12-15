"""Render two matched views from recorded VisDrone frames and frozen tracker traces."""
import json
from collections import deque
from pathlib import Path
from subprocess import PIPE, Popen

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .field_compare import LINES, INTERVAL
from .field_packet import check_clip
from .field_reel import face
from .field_run import ROOT, sha
from .media import ffmpeg

EXAMPLES = {"junction": (57, 720), "crossing": (62, 960)}
BG, WHITE, DIM = (12, 19, 26), (244, 247, 243), (175, 193, 203)
PANELS = (("current", "Current", (101, 239, 208)), ("oc_long", "OC-SORT", (255, 192, 91)))


def changes(path):
    return [n for (_, i), (n, j) in zip(path, path[1:]) if j != i]


def describe(trace, ref, end):
    times = [n for path in trace["links"].values() for n in changes(path)]
    selected = trace["links"][str(ref)]
    return dict(all_changes=len(times), through_line_window=sum(n <= end for n in times),
                selected_changes=changes(selected), matched_frames=len(selected))


def put(draw, x, y, text, size, color=WHITE, right=False, weight=2):
    draw.text((x, y), text, anchor="rm" if right else "lm", fill=color, font=face(size, weight))


def mark(view, rect, points, color, ox, oy, scale, matched):
    x, y, w, h = rect
    a, b = round((x-ox)*scale)-6, round((y-oy)*scale)-6
    c, d = round((x+w-ox)*scale)+6, round((y+h-oy)*scale)+6
    line = ImageDraw.Draw(view)
    if not matched:
        line.rectangle((a,b,c,d), outline=DIM, width=2)
        return
    if len(points) >= 2:
        path = [((px-ox)*scale, (py-oy)*scale) for px,py in points]
        line.line(path, fill=BG, width=7)
        line.line(path, fill=color, width=4)
    line.rectangle((a-1,b-1,c+1,d+1), outline=BG, width=6)
    line.rectangle((a,b,c,d), outline=color, width=4)


def clip(folder, scene, stats, stream):
    ref, span = EXAMPLES[scene]
    extent = span * 3 // 8
    path = ROOT/"web/data"/(scene+".mp4")
    source = stats["source"]
    if sha(path) != source["video"] or sha(path.with_suffix(".json")) != source["labels"]:
        raise ValueError("Media or labels changed")
    labels = json.loads(path.with_suffix(".json").read_text())
    track = [next(r[2:] for r in f if r[0] == ref and r[1] == 1) for f in labels["frames"]]
    if len(track) != source["frames"] or source["fps"] != 20:
        raise ValueError("Unexpected frame count or clock")
    end = INTERVAL*(len(LINES[scene])-1)
    traces, measurements, ids = {}, {}, {}
    for method, _, _ in PANELS:
        f = folder/f"{scene}-{method}.json"
        scores = stats["results"][method]
        if sha(f) != scores["trace_sha256"]:
            raise ValueError("Trace changed")
        traces[method] = json.loads(f.read_text())
        ids[method] = dict(traces[method]["links"][str(ref)])
        measurements[method] = describe(traces[method], ref, end)
        if measurements[method]["all_changes"] != scores["changes"]:
            raise ValueError("ID change total differs from report")

    trails = {key: deque(maxlen=12) for key in traces}
    last = dict.fromkeys(traces)
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        for n, box in enumerate(track):
            ok, frame = cap.read()
            if not ok or frame.shape != (1512, 2688, 3):
                raise ValueError(f"Frame mismatch {scene} {n}")
            # Labels select a shared crop for inspection after both trackers have run.
            x, y, w, h = np.mean(track[max(n-3, 0):n+4], axis=0)
            left = min(max(0, round(x+w/2-span/2)), 2688-span)
            top = min(max(0, round(y+h/2-extent/2)), 1512-extent)
            crop = frame[top:top+extent, left:left+span]
            base = Image.fromarray(cv2.cvtColor(cv2.resize(crop, (1024,384)), cv2.COLOR_BGR2RGB))
            page = Image.new("RGB", (1080,1350), BG)
            draw = ImageDraw.Draw(page)
            put(draw, 30, 40, "SIGHTLINE     /     TRACKING TEST", 26, DIM, weight=0)
            put(draw, 1050, 40, f"{scene.upper()}    /    FRAME {n:03d}", 26, DIM, True)
            put(draw, 28, 106, "Can we keep one ID?", 65, weight=0)
            put(draw, 30, 172, f"Pedestrian {ref}    /    Same footage and detections", 32)
            for row, (key, name, color) in enumerate(PANELS):
                offset = 269 + row*466
                actor = ids[key].get(n)
                if actor is None or actor != last[key]:
                    trails[key].clear()
                last[key] = actor
                if actor is None:
                    rect = box
                else:
                    rect = next(r[2:] for r in traces[key]["tracks"][n] if r[0] == actor)
                    px, py, pw, ph = rect
                    trails[key].append((px+pw/2, py+ph))
                view = base.copy()
                mark(view, rect, trails[key], color, left, top, 1024/span, actor is not None)
                page.paste(view, (28,offset))
                times = measurements[key]["selected_changes"]
                count = sum(t <= n for t in times)
                put(draw, 30, offset-39, name, 37, color, weight=0)
                put(draw, 340, offset-39, f"ID {actor}" if actor is not None else "No match",
                    36, WHITE if actor is not None else DIM, weight=0)
                put(draw, 1050, offset-39, f"{count} ID change" + ("" if count == 1 else "s"),
                    35, color if n in times else WHITE, True)
            draw.rectangle((28,1142,1052,1146), fill=(49,65,73))
            draw.rectangle((28,1142,28+round(1024*(n+1)/len(track)),1146), fill=DIM)
            a,b = [measurements[k]["all_changes"] for k in traces]
            put(draw, 28, 1194, f"All people in this clip    /    {a} vs {b} ID changes", 36, weight=0)
            put(draw, 30, 1252, "Grey box = reference only. Counts include returns after gaps.", 28, DIM)
            put(draw, 30, 1303, f"{labels['source']}    /    {labels['sequence']}    /    20 fps preview", 27, DIM)
            stream.write(page.tobytes())
        if cap.grab():
            raise ValueError("More frames than labels")
    finally:
        cap.release()
    return dict(source=source, reference=ref, last_line_frame=end, measurements=measurements)


def render(folder, dst):
    manifest = dst.with_suffix(".json")
    report = folder/"report.json"
    results = json.loads(report.read_text())
    if dst.exists() or manifest.exists():
        raise FileExistsError(dst)
    cmd = [ffmpeg(), "-nostdin", "-n", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "1080x1350", "-r", "20", "-i", "-", "-an", "-filter_threads", "1",
           "-c:v", "libx264", "-threads", "2", "-crf", "17", "-preset", "veryfast",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-metadata",
           "comment=VisDrone 2019 MOT | https://github.com/VisDrone/VisDrone-Dataset | Sightline tracker comparison",
           str(dst)]
    with Popen(cmd, stdin=PIPE) as proc:
        scenes = {s: clip(folder, s, results["scenes"][s], proc.stdin) for s in EXAMPLES}
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("Could not encode comparison")
    count = sum(r["source"]["frames"] for r in scenes.values())
    check_clip(dst, count, 20)
    data = dict(frames=count, fps=20, video=sha(dst), report=sha(report), code=sha(Path(__file__)),
                notes="Two illustrative pedestrians selected after scoring, shown for the full length of each clip. "
                      "Reference labels select crops and matches at IoU >= 0.50. Grey boxes are labels only. "
                      "Short trails use matched screen coordinates, including camera movement. "
                      "All people includes the separate VisDrone people category. Second method uses max_age=9.",
                scenes=scenes)
    manifest.write_text(json.dumps(data, indent=2))
    print(count, data["video"])


if __name__ == "__main__":
    import sys
    render(Path(sys.argv[1]), Path(sys.argv[2]))

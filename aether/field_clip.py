"""Render an evidence clip from decoded video and the recorded causal replay."""
from argparse import ArgumentParser
from collections import deque
from pathlib import Path
from subprocess import Popen, PIPE
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .field import source, timeline
from .field_run import WORK, sha
from .field_site import Site, project_many
from .media import ffmpeg


def render(folder, event_id, output):
    report = json.loads((folder/"review.json").read_text())
    event, = [e for e in report["events"] if e["id"] == event_id]
    agreement_path = folder/"agreement.json"
    agreement = json.loads(agreement_path.read_text()) if agreement_path.exists() else None
    second = ("SECOND MODEL: MATCHED" if any(m["primary"] == event_id for m in agreement["matched"])
              else "SECOND MODEL: NO MATCH") if agreement else "SECOND MODEL: UNTESTED"
    key = report["recording"]
    if key not in ("blr3", "blr15") or report["step"] != 1:
        raise ValueError("This cut requires a full-rate public Bengaluru replay")
    video = source(key)
    if sha(video) != report["source_sha256"]:
        raise ValueError("Source mismatch")
    decision = event["frame"]
    end = min(round(report["seconds"]*report["fps"])-1, decision+110)
    first = max(0,decision-48)
    data = {r["n"]:r for r in timeline(folder) if first <= r["n"] <= end}
    ground = Site(**report["geometry"]).projection(report["depth_factor"])
    ids = {event["walker"]:("WALKER",(101,255,181)),
           event["vehicle"]:("VEHICLE",(255,200,101))}
    history = {k:deque(maxlen=32) for k in ids}
    crop_top = 360
    crop_h = 1350
    title = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf",54)
    body = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf",29)
    mono = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc",29)
    header = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc",23)
    cap = cv2.VideoCapture(str(video),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    cv2.setNumThreads(1)
    output.parent.mkdir(parents=True,exist_ok=True)
    clip = "02" if key == "blr15" else "01"
    url = f"https://commons.wikimedia.org/wiki/File:Subedar_Chatram_Road,_Gandhi_Nagar,_Bangalore_(2024)_{clip}.webm"
    tmp = output.with_suffix(".part.mp4")
    command = [ffmpeg(),"-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
               "-s",f"1080x{crop_h}","-framerate","15","-i","-","-an","-r","30","-c:v","libx264",
               "-threads","2","-preset","veryfast","-crf","16","-pix_fmt","yuv420p",
               "-movflags","+faststart","-metadata","title=Sightline | Follow the crossing",
               "-metadata",f"comment=Gpkp, {url}, CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/; cropped, muted, slowed and annotated",str(tmp)]
    with Popen(command,stdin=PIPE) as pipe:
        try:
            for n in range(end+1):
                if not cap.grab():
                    raise ValueError("Footage ended early")
                if n < first:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError("Missing video frame")
                row = data[n]
                image = Image.fromarray(cv2.cvtColor(frame[crop_top:crop_top+crop_h],cv2.COLOR_BGR2RGB))
                draw = ImageDraw.Draw(image,"RGBA")
                states = {s["id"]:s for s in row["states"]}
                transform = row["transform"]
                if transform is None:
                    for path in history.values():
                        path.clear()
                else:
                    inverse = np.linalg.inv(ground @ np.asarray(transform))
                    for k,path in history.items():
                        state = states.get(k)
                        if not state:
                            path.clear()
                            continue
                        path.append(state["road"])
                        label,color = ids[k]
                        points = project_many(inverse,list(path)) - [0,crop_top]
                        for i,(a,b) in enumerate(zip(points,points[1:])):
                            if np.isfinite([a,b]).all() and np.max(np.abs([a,b]))<10000:
                                draw.line([tuple(a),tuple(b)],fill=(*color,70+int(185*(i+1)/len(points))),width=8)
                        x,y,u,v = state["box"]
                        y-=crop_top
                        v-=crop_top
                        draw.rectangle((x,y,u,v),outline=(*color,245),width=4)
                    cue = next((c for c in row["cues"] if c["id"]==event_id),None)
                    if cue:
                        for k, field in [(event["walker"],"path_a"),(event["vehicle"],"path_b")]:
                            if k not in states:
                                continue
                            a,b = project_many(inverse,[states[k]["road"],cue[field]])-[0,crop_top]
                            for x,y in np.linspace(a,b,13)[1:]:
                                draw.ellipse((x-4,y-4,x+4,y+4),fill=(*ids[k][1],235))
                draw.rectangle((0,0,1080,180),fill=(10,21,24,236))
                draw.text((36,14),f"SIGHTLINE   /   RECORDED BENGALURU {clip}   /   {row['t']:05.2f} s",font=header,fill="#a6d8ca")
                draw.text((34,46),"Crossing review",font=title,fill="white")
                for pos, (ident, (name, color)) in enumerate(ids.items()):
                    state = states.get(ident)
                    score = f"{state['score']:.2f}" if state else "OUT OF VIEW"
                    draw.rounded_rectangle((35+pos*520,117,515+pos*520,166),radius=9,fill=(31,47,50,255))
                    draw.ellipse((49+pos*520,132,69+pos*520,152),fill=(*color,255))
                    draw.text((82+pos*520,126),f"{name} #{ident}  {score}",font=mono,fill="white")
                draw.rectangle((0,1168,1080,1350),fill=(10,21,24,241))
                status = "OBSERVED  /  Building tracks" if n<decision else (
                    "FORECAST  /  Possible path convergence" if n<decision+35 else "OBSERVED  /  What happened next")
                draw.text((38,1188),status,font=body,fill="#f3fdfb")
                detail = f"Cue {event['time']:.2f}s  ·  Frame {n:04}  ·  {second}" if n >= decision else f"Frame {n:04}  ·  No cue yet"
                draw.text((40,1233),detail,font=mono,fill="#a6d8ca")
                draw.text((40,1271),"Provisional · driver's view unknown",font=mono,fill="#d1dbdf")
                draw.text((40,1307),"Gpkp · Commons · CC BY-SA 4.0 · Edited",font=mono,fill="#d1dbdf")
                pipe.stdin.write(np.asarray(image).tobytes())
        finally:
            cap.release()
            pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError("Video encoding failed")
    tmp.replace(output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("event")
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    render(args.folder,args.event,args.output)

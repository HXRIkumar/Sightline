"""Render the evidence behind one inspection decision on the original camera frames."""
from argparse import ArgumentParser
from collections import deque
from functools import lru_cache
from pathlib import Path
from subprocess import Popen, PIPE
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .field import source, timeline
from .field_decision import check_replay
from .field_packet import check_clip, credit
from .field_run import sha
from .field_site import Site, project_many
from .media import ffmpeg

W,H,TOP,VH = 1080,1350,161,912
INK = (11,23,30)
PAPER = (247,248,238)
WALK = (92,255,212)
AUTO = (255,198,79)
MUTED = (192,207,216)


@lru_cache
def face(size,weight):
    path = Path("/System/Library/Fonts/Avenir Next.ttc")
    if path.exists():
        return ImageFont.truetype(str(path),size,index=weight)
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if weight in (0,8) else "DejaVuSans.ttf",size)


def label(d,y,text,size,color=PAPER,x=42,width=996,weight=2):
    f=face(size,weight)
    while d.textlength(text,font=f)>width:
        size-=1
        if size<27:
            raise ValueError("Copy is too wide for a phone: "+text)
        f=face(size,weight)
    d.text((x,y),text,fill=color,font=f,anchor="lt")


def plate(view,eyebrow,title,topline,main,detail):
    image=Image.new("RGB",(W,H),INK)
    image.paste(view,(0,TOP))
    d=ImageDraw.Draw(image)
    label(d,29,eyebrow,31,WALK,weight=0)
    label(d,79,title,58,weight=0)
    label(d,TOP+VH+27,topline,31,AUTO,weight=0)
    label(d,TOP+VH+78,main,46,weight=0)
    label(d,TOP+VH+144,detail,36,MUTED)
    label(d,H-49,"Gpkp  /  Wikimedia Commons  /  CC BY-SA 4.0  /  Edited",30,MUTED,weight=5)
    return image


def reference_paths(decision,tracked):
    name=decision["primary"]
    paths=[]
    for r in decision["passages"][name]:
        track=tracked[r["recording"]][r["walker"]]
        points=np.array([p for n,p in zip(track.frames,track.points) if r["first"]<=n<=r["last"]])
        if len(points)<7 or not np.isfinite(points).all():
            raise ValueError("Missing reference trajectory")
        paths.append((r["key"],bool(r["events"]),points))
    return paths


def shot(frame,top):
    if frame.shape[:2]!=(1920,W) or not 0<=top<=1920-VH:
        raise ValueError("Unexpected Bengaluru source crop")
    return Image.fromarray(cv2.cvtColor(frame[top:top+VH],cv2.COLOR_BGR2RGB))


def overview(frame,row,decision,paths,projection,closing):
    top=490
    view=shot(frame,top)
    draw=ImageDraw.Draw(view,"RGBA")
    if row["transform"] is None:
        raise ValueError("Cannot align the site overlay")
    inv=np.linalg.inv(projection @ np.asarray(row["transform"]))
    draw.rectangle((0,0,W,VH),fill=(*INK,68))
    lo,hi=decision["selected"]["bounds"]
    band=project_many(inv,[[0,lo],[1,lo],[1,hi],[0,hi]])-[0,top]
    selected=set(decision["selected"]["traces"])
    if closing:
        draw.polygon(list(map(tuple,band)),fill=(*AUTO,52),outline=(*AUTO,240),width=5)
    for key,flag,points in sorted(paths,key=lambda a:a[1]):
        if closing and key not in selected:
            continue
        coords=project_many(inv,points)-[0,top]
        if not np.isfinite(coords).all() or np.max(np.abs(coords))>10000:
            raise ValueError("Unprojectable path")
        color=(*AUTO,235) if closing and flag else (*WALK,150)
        draw.line(list(map(tuple,coords)),fill=color,width=6 if closing and flag else 4)
    if closing:
        stats=decision["scan"]["windows"][0]["models"][decision["primary"]]
        return plate(view,"SIGHTLINE     /     FIELD CHECK     /     PROVISIONAL","Inspect this stretch first",
                     "AMBER    /    PATHS FLAGGED FOR REVIEW",
                     f"{stats['flagged']} of {stats['passages']} paths here drew a flag.",
                     "Can drivers see past the waiting autos?")
    return plate(view,"SIGHTLINE     /     SUBEDAR CHATRAM ROAD, BENGALURU","Where would you put a crossing?",
                 "TRACKS FROM BOTH RECORDINGS",
                 f"{len(paths)} paths crossed the road centre.",
                 f"One market street. {decision['seconds']:.1f} seconds of footage.")


def actor_layer(view,row,projection,top,identities,histories,forecast):
    d=ImageDraw.Draw(view,"RGBA")
    states={s["id"]:s for s in row["states"]}
    if row["transform"] is None or not set(identities)<=states.keys():
        raise ValueError("Missing featured actor or camera registration")
    inv=np.linalg.inv(projection @ np.asarray(row["transform"]))
    for ident,(role,color,field) in identities.items():
        s=states[ident]
        if s["kind"]!=role:
            raise ValueError("Featured actor class changed")
        history=histories[ident]
        history.append(s["road"])
        xy=project_many(inv,list(history))-[0,top]
        for i,(a,b) in enumerate(zip(xy,xy[1:])):
            opacity=round(255*(i+1)/len(xy))
            d.line([tuple(a),tuple(b)],fill=(*INK,opacity),width=9)
            d.line([tuple(a),tuple(b)],fill=(*color,opacity),width=5)
        if forecast:
            a,b=project_many(inv,[forecast[ident],forecast[field]])-[0,top]
            for x,y in np.linspace(a,b,12)[1:]:
                d.ellipse((x-6,y-6,x+6,y+6),fill=(*color,255),outline=(*INK,225),width=2)
        x,y,u,v=s["box"]
        y-=top
        v-=top
        if y<0 or v>VH:
            raise ValueError("Featured bounding box clipped vertically")
        d.rectangle((x-2,y-2,u+2,v+2),outline=(*INK,155),width=7)
        d.rectangle((x-2,y-2,u+2,v+2),outline=(*color,250),width=4)
    return states


def segment(folder,report,key,event_id,agreement,projection,top):
    event,=[e for e in report["events"] if e["id"]==event_id]
    if (agreement["primary"]!=report["evidence_id"] or agreement["source_sha256"]!=report["source_sha256"]):
        raise ValueError("Mismatched model comparison")
    match=any(m["primary"]==event_id for m in agreement["matched"])
    if match!=(key=="blr3") or (not match and event_id not in agreement["first_only"]):
        raise ValueError("Recheck the example and disagreement")
    idx="01" if match else "02"
    at=event["frame"]
    actors={event["walker"]:("person",WALK,"path_a"),event["vehicle"]:("vehicle",AUTO,"path_b")}
    history={k:deque(maxlen=31) for k in actors}
    forecast=None
    start,stop=at-45,at+85
    rows={r["n"]:r for r in timeline(folder/key) if start<=r["n"]<stop}
    cap=cv2.VideoCapture(str(source(key)),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    try:
        for n in range(stop):
            if not cap.grab():
                raise ValueError("Recording ended before selected action")
            if n<start:
                continue
            r=rows[n]
            view=shot(cap.retrieve()[1],top)
            if n==at:
                cue,=[c for c in r["cues"] if c["id"]==event_id and c["new"]]
                forecast={s["id"]:s["road"] for s in r["states"] if s["id"] in actors}
                forecast.update(path_a=cue["path_a"],path_b=cue["path_b"])
            if n==at+35:
                forecast=None
            states=actor_layer(view,r,projection,top,actors,history,forecast)
            if n<at:
                title="Watch the backpack" if match else "Now watch the pink shirt"
                detail="Solid lines trace the last second of motion."
            elif forecast:
                title="The paths may converge"
                detail=f"Dots show the forecast made at {event['time']:.2f} s."
            else:
                title="Both models flagged this pair" if match else "The models disagree"
                detail=("The walker passes behind the auto." if match else
                        "Only the first model flagged this pair.")
            page=plate(view,f"SIGHTLINE     /     BENGALURU {idx}     /     {r['t']:05.2f} s     /     HALF SPEED",
                       title,"", "",detail)
            draw=ImageDraw.Draw(page)
            label(draw,TOP+VH+27,"DETECTOR SCORES     /     PROVISIONAL",30,MUTED,weight=0)
            for i,ident in enumerate(actors):
                role,color,_=actors[ident]
                name="Walker" if role=="person" else "Vehicle"
                label(draw,TOP+VH+79,f"{name} #{ident}    {states[ident]['score']:.2f}",43,color,
                      x=42+500*i,width=485,weight=0)
            yield page,n
    finally:
        cap.release()


def produce(decision_folder,primary,alternate,output):
    decision=json.loads((decision_folder/"decision.json").read_text())
    if not decision["selected"] or primary.name!=decision["primary"]:
        raise ValueError("No unique inspection location for this configuration")
    cv2.setNumThreads(1)
    reports,paths,agreements={},{},{}
    shots=[("blr3","E016",670),("blr15","E015",955)]
    index=[]
    for key,ident,_ in shots:
        path=primary/key/"review.json"
        if (sha(path)!=decision["inputs"][primary.name][key]["report"]
                or sha(alternate/key/"review.json")!=decision["inputs"][alternate.name][key]["report"]):
            raise ValueError("Model replay changed")
        r=reports[key]=json.loads(path.read_text())
        paths[key]=check_replay(primary/key,r)
        a=agreements[key]=json.loads((alternate/key/"against-v3.json").read_text())
        if a["secondary"]!=decision["inputs"][alternate.name][key]["evidence_id"] or r["fps"]!=30:
            raise ValueError("Mismatched comparison or frame rate")
        ev,=[e for e in r["events"] if e["id"]==ident]
        index.append(dict(recording=key,cue=ident,walker=ev["walker"],vehicle=ev["vehicle"],
                          source_frames=[ev["frame"]-45,ev["frame"]+84],cue_frame=ev["frame"],
                          matched=ident not in a["first_only"],comparison=sha(alternate/key/"against-v3.json")))
    projection=Site(**reports["blr3"]["geometry"]).projection(reports["blr3"]["depth_factor"])
    trajectories=reference_paths(decision,paths)
    output.mkdir(parents=True,exist_ok=False)
    dst=output/"Sightline.mp4"
    temp=output/"render.part.mp4"
    sources=" | ".join(credit(k) for k in reports)
    cmd=[ffmpeg(),"-nostdin","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s","1080x1350",
         "-framerate","30","-i","-","-an","-c:v","libx264","-threads","3","-preset","veryfast",
         "-crf","16","-pix_fmt","yuv420p","-movflags","+faststart",
         "-metadata","title=Sightline | Where would you put a crossing?",
         "-metadata","comment="+sources+" | Cropped, annotated, selected actions slowed 2x.",str(temp)]
    count=0
    with Popen(cmd,stdin=PIPE) as pipe:
        def write(page):
            nonlocal count
            pipe.stdin.write(page.tobytes())
            count+=1
        def wide(closing,frames):
            cap=cv2.VideoCapture(str(source("blr3")))
            try:
                for row in timeline(primary/"blr3"):
                    if row["n"]>=frames:
                        break
                    page=overview(cap.read()[1],row,decision,trajectories,projection,closing)
                    if closing and row["n"]==0:
                        page.save(output/"inspection.png")
                    write(page)
            finally:
                cap.release()
        try:
            wide(False,120)
            for item,(key,ident,top) in zip(index,shots):
                item["start"]=count
                for page,n in segment(primary,reports[key],key,ident,agreements[key],projection,top):
                    if n==item["cue_frame"]:
                        item["cue_output_frame"]=count
                    write(page)
                    write(page)
                item["stop"]=count
            wide(True,150)
        finally:
            pipe.stdin.close()
        if pipe.wait() or count!=790:
            raise RuntimeError("Incomplete evidence reel")
    check_clip(temp,count,30)
    temp.rename(dst)
    manifest=dict(video=sha(dst),frames=count,fps=30,decision=sha(decision_folder/"decision.json"),
                  overview="Both maps replay the beginning of recording 01 with aggregate paths from both clips.",
                  examples=index, sources=sources,usage="Provisional review only. No driver visibility or safety conclusion.")
    (output/"evidence.json").write_text(json.dumps(manifest,indent=2))
    print(dst,count,"frames decoded",round(count/30,2),"seconds")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for name in ("inspection","primary","alternate","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    produce(args.inspection,args.primary,args.alternate,args.output)

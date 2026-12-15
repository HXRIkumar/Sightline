"""Stage a fixed Chennai sample and synchronized, separately reported camera clips."""
from argparse import ArgumentParser
from hashlib import md5, sha256
import json
import math
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile, ZipInfo

from .benchmark import PART_BYTES, RUNS, allocated, cli, command, only_one, upload
from .media import ROOT

DATA = ROOT/".aether/sightline"
RESULTS = RUNS/"sightline"
CASES = {"off":[308,310,312,314,316,318,320,322,326,1238,1240,1242,1248,2644,2646,2648,2650,2652],
         "on":[888,890,894,896,898]}
VIEWS = ("car", "drone", "roadside")
SYNC = {"car":0,"drone":262,"roadside":248}
SEEDS = {
    "car":[[333,445],[461,453],[505,448],[540,448],[659,448],[635,458],[774,468]],
    "drone":[[574,203],[535,261],[584,317],[617,373],[470,376],[517,410],[444,504]],
    "roadside":[[479,260],[518,280],[613,261],[688,282],[601,314],[661,321],[718,360]],
}


def sha(path):
    with path.open("rb") as data:
        h = sha256()
        while chunk := data.read(PART_BYTES):
            h.update(chunk)
        return h.hexdigest()


def preview(name):
    manifest = json.loads((DATA/f"{name}.manifest.json").read_text())
    src = DATA/manifest["file"]
    if src.name != name+(".zip" if name=="chennai" else ".mp4") or src.parent!=DATA:
        raise ValueError("Invalid manifest path")
    with src.open("rb") as f:
        for h in manifest["parts"]:
            if sha256(f.read(PART_BYTES)).hexdigest()!=h:
                raise ValueError("Checksum mismatch for "+name)
        if f.read(1):
            raise ValueError("Unexpected number of transfer parts")
    return src, manifest["info"]


def boxes(raw):
    out=[]
    for row in raw.decode().splitlines():
        if not row.strip():
            continue
        kind, *points = row.split()
        if kind!="4":
            continue
        x,y,w,h=map(float,points)
        if not (all(math.isfinite(z) and 0<=z<=1 for z in (x,y,w,h)) and w>0 and h>0):
            raise ValueError("Invalid label")
        out.append([round(limit*max(0,min(1,q)),3) for q,limit in
                    zip((x-w/2,y-h/2,x+w/2,y+h/2),(960,600,960,600))])
    return out


def sample(z, labels):
    rows={}
    for campus,count in [("off",1108),("on",747)]:
        keys=sorted(k for k in z.namelist() if k.startswith(campus+"campus_frame_"))
        if len(keys)!=count or len(set(keys))!=count:
            raise ValueError("Unexpected number of source frames")
        selected={keys[round(i*(len(keys)-1)/99)] for i in range(100)}
        cases={f"{campus}campus_frame_{i:06d}_enh.jpg" for i in CASES[campus]}
        if not cases.issubset(keys) or len(selected)!=100:
            raise ValueError("Incomplete sample")
        for key in sorted(selected | cases):
            label=labels.read("train/"+key[:-4]+".txt")
            rows[key[:-4]] = dict(area=campus,index=int(key.split("_")[2]),sample=key in selected,
                                  case=key in cases,empty_file=not bool(label.strip()),labels=boxes(label))
    return rows


def clip_video(name, start, count, folder):
    import imageio_ffmpeg
    src, info = preview(name)
    p=info["preview"]
    if not (p["width"]==960 and p["height"]==540 and p["avg_frame_rate"]=="15/1"
            and 0<=start<start+count<=int(p["nb_frames"]) and 0<count<=450):
        raise ValueError(f"Invalid preview dimensions or frame range for {name}")
    dst=folder/(name+".mp4")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-y","-i",str(src),
                    "-an","-vf",f"trim=start_frame={start}:end_frame={start+count},setpts=PTS-STARTPTS",
                    "-c:v","libx264","-threads","2","-crf","17","-g","15","-pix_fmt","yuv420p",
                    "-movflags","+faststart",str(dst)],check=True)
    decoded, _ = imageio_ffmpeg.count_frames_and_secs(str(dst))
    if decoded!=count:
        raise ValueError("Trim changed the frame count")
    out = dict(first=start,count=count,fps=15,sha256=sha(dst),source=info)
    i = 394 + SYNC[name] - start
    if 0<=i and i+24<count:
        out["seed"]=dict(index=i,points=SEEDS[name],step=7 if name=="drone" else 11)
    return out


def bundle(folder,windows):
    folder.mkdir(exist_ok=True,parents=True)
    src,info=preview("chennai")
    annotations=DATA/"labels.zip"
    if md5(annotations.read_bytes()).hexdigest()!="1d95151ec845f05a3518ad867613820f":
        raise ValueError("Labels changed")
    if len({rng[1] for rng in windows.values()})>1:
        raise ValueError("Use equal length windows")
    clips={name:clip_video(name,start,count,folder) for name,(start,count) in windows.items()}
    target=folder/"frames.zip"
    with ZipFile(src) as images, ZipFile(annotations) as labels, ZipFile(target,"w") as packed:
        rows=sample(images,labels)
        spec=dict(frames=rows,clips=clips,origin=info,labels_sha256=sha(annotations))
        for key, item in rows.items():
            raw=images.read(key+".jpg")
            item["sha256"]=sha256(raw).hexdigest()
            packed.writestr(ZipInfo(key+".jpg"),raw)
        for name in clips:
            packed.writestr(ZipInfo(name+".mp4"),(folder/(name+".mp4")).read_bytes())
        packed.writestr(ZipInfo("spec.json"),json.dumps(spec,sort_keys=True,separators=(",",":")))
    spec["input"]=sha(target)
    spec["worker"]=sha(ROOT/"aether/sightline_worker.py")
    (folder/"spec.json").write_text(json.dumps(spec,indent=1))
    fixed=[v for v in rows.values() if v["sample"]]
    print("Fixed sample",len(fixed),"frames,",sum(len(row["labels"]) for row in fixed),
          "class-4 boxes. Total",len(rows)+sum(c["count"] for c in clips.values()),
          "frames.",spec["input"],flush=True)
    return spec


def validate(spec, result):
    if result["input"]!=spec["input"] or not result["model_sha256"].startswith("dd69338a"):
        raise ValueError("Mismatched run")
    expected=set(spec["frames"])
    for key,clip in spec["clips"].items():
        expected.update(f"{key}/{i}" for i in range(clip["count"]))
        if "seed" in clip:
            points=result["tracks"][key]
            if len(points)!=25 or points[0]!=SEEDS[key] or any(len(r)!=7 for r in points):
                raise ValueError("Incomplete tracking result")
            if any(p is not None and not (len(p)==2 and 0<=p[0]<960 and 0<=p[1]<540)
                   for row in points for p in row):
                raise ValueError("Invalid flow coordinate")
    if expected!=set(result["results"]):
        raise ValueError("Incomplete inference")
    for key, modes in result["results"].items():
        height=540 if "/" in key else 600
        if set(modes)!={"fp32","amp"}:
            raise ValueError("Incomplete pair")
        for row in modes.values():
            if not all(math.isfinite(row[f]) and row[f]>0 for f in ("mib","ms")):
                raise ValueError("Invalid timing or memory")
            for x1,y1,x2,y2,p in row["people"]:
                if not (0<=x1<x2<=960 and 0<=y1<y2<=height and .149<=p<=1):
                    raise ValueError("Invalid detection")
    return result


def execute(folder, spec):
    if sha(folder/"frames.zip")!=spec["input"] or sha(ROOT/"aether/sightline_worker.py")!=spec["worker"]:
        raise ValueError("Restage the input after source changes")
    with only_one() as state, tempfile.TemporaryDirectory() as tmp, allocated(state) as session:
        local=Path(tmp)
        upload(session,ROOT/"aether/sightline_worker.py","content/sightline_worker.py")
        parts=[]
        with (folder/"frames.zip").open("rb") as src:
            while data:=src.read(PART_BYTES):
                part=f"frames.{len(parts):03d}"
                (local/part).write_bytes(data)
                upload(session,local/part,"content/"+part)
                parts.append(part)
        code=("import os, hashlib\nfrom pathlib import Path\nos.chdir('/content')\n"
              f"assert hashlib.sha256(Path('sightline_worker.py').read_bytes()).hexdigest()=={spec['worker']!r}\n"
              f"with open('frames.zip','wb') as f:\n    for p in {parts!r}: f.write(Path(p).read_bytes())\n"
              "from sightline_worker import process\n"
              f"process(Path('frames.zip'),{spec['input']!r},Path('result.json'))")
        try:
            command(session,local,code,timeout=1200)
        except subprocess.CalledProcessError:
            print("Checking for completed result after interrupted connection",flush=True)
            command(session,local,"from pathlib import Path\nassert Path('/content/result.json').is_file()",timeout=300)
        result=local/"result.json"
        cli("download","-s",session,"content/result.json",result)
        validate(spec,json.loads(result.read_text()))
        (folder/"result.json").write_bytes(result.read_bytes())
        print("Validated outputs",sha(result),flush=True)


def main():
    parser=ArgumentParser()
    parser.add_argument("--clip",action="append",default=[],metavar="CAMERA:FIRST:COUNT")
    parser.add_argument("--stage-only", action="store_true")
    parser.add_argument("--folder",type=Path,default=RESULTS)
    opts=parser.parse_args()
    windows={}
    for item in opts.clip:
        name,start,count=item.split(":")
        if name not in VIEWS or name in windows:
            parser.error("Each camera can be selected once.")
        windows[name]=(int(start),int(count))
    if (opts.folder/"result.json").exists():
        parser.error("A result exists. Choose a fresh folder to run another trial.")
    spec=bundle(opts.folder,windows)
    if not opts.stage_only:
        execute(opts.folder,spec)


if __name__=="__main__":
    main()

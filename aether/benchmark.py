"""Local Colab orchestration and validated benchmark checkpoints."""
from contextlib import contextmanager
import fcntl
import gzip
import hashlib
import json
import math
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import uuid
from zipfile import ZipFile

from .media import DATA, ROOT, digest, write_json

RUNS = ROOT / "runs"
CLI = ROOT / ".venv/bin/colab"
MODES = ("full", "fixed", "rotating", "adaptive")
MODULES = ("__init__", "detector", "engine", "metrics", "motion", "pipeline", "worker")
PART_BYTES = 5 * 1024 * 1024


def reject_nonfinite(value):
    raise ValueError(f"Non-finite JSON value {value}")


def read_json(path):
    return json.loads(path.read_text(), parse_constant=reject_nonfinite)


def sha(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(PART_BYTES), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def expected_calls(mode, count, budget):
    if mode == "full":
        return count
    area_calls = count*6 if mode == "fixed" else 6+(count-1)*budget
    return area_calls + (count-1)//10+1


def scene_spec(key, count=None, budget=2, threshold=.28):
    video, labels = DATA/f"{key}.mp4", DATA/f"{key}.json"
    scene = read_json(labels)
    total = len(scene["frames"])
    if scene["id"] != key or not 1 <= (count if count is not None else total) <= total:
        raise ValueError("Scene or requested frame limit is invalid")
    if not 1 <= budget <= 6 or not total or len(scene["ignore"]) != total:
        raise ValueError("Invalid budget or frame metadata")
    if not .11 <= threshold <= 1 or round(threshold,3) != threshold:
        raise ValueError("Tracker threshold must be between .11 and 1, with up to three decimal places")
    width, height = scene["width"], scene["height"]
    if not (0 < width <= 8192 and 0 < height <= 8192 and 0 < scene["fps"] <= 120):
        raise ValueError("Invalid scene dimensions or playback rate")
    if scene["sha256"] != sha(video):
        raise ValueError("Local video differs from its recorded checksum")
    for frame in scene["frames"]:
        check_boxes(frame, width, height, reference=True)
    modules = {name: sha(ROOT/"aether"/f"{name}.py") for name in MODULES}
    model = next(line.split('"')[1] for line in (ROOT/"aether/detector.py").read_text().splitlines()
                 if line.startswith("MODEL_SHA = "))
    spec = dict(scene=key, count=count if count is not None else total, total=total,
                firstFrame=0, budget=budget, sha256=scene["sha256"], labelSha=sha(labels),
                width=width, height=height, fps=scene["fps"], modules=modules,
                modelSha=model, threshold=threshold, lowScore=.11, refresh=10)
    signature = digest(json.dumps(spec, sort_keys=True).encode())
    spec["signature"] = signature
    return spec


def check_boxes(rows, width, height, reference=False):
    ids = set()
    for row in rows:
        if len(row) < 6 or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in row[:6]):
            raise ValueError("Malformed box")
        identifier, category, x, y, w, h = row[:6]
        # The sparse overhead source uses enclosing boxes for rotated rectangles at the frame edge.
        if (identifier in ids or not 1 <= category <= 10 or min(w,h) <= 0 or
                (not reference and (min(x,y) < -.001 or x+w > width+.001 or y+h > height+.001))):
            raise ValueError("Duplicated identifier, category or box outside the frame")
        ids.add(identifier)
    return ids


def load_result(path, spec, mode):
    with gzip.open(path, "rb") as stream:
        payload = stream.read(70_000_001)
    if len(payload) > 70_000_000:
        raise ValueError("Excessive result size")
    item = json.loads(payload, parse_constant=reject_nonfinite)
    expected = {field:spec[field] for field in ("scene","sha256","signature","budget")}
    expected.update(mode=mode, kind="inference")
    if any(item.get(k) != value for k,value in expected.items()):
        raise ValueError("Mismatched input or result identity")
    if item.get("threshold",.28) != spec["threshold"]:
        raise ValueError("Mismatched tracker threshold")
    hardware = item["hardware"]
    if hardware["modelSha"] != spec["modelSha"] or not hardware["cudaNodes"] or "T4" not in hardware["device"]:
        raise ValueError("Unverified T4 inference")
    count, width, height = spec["count"], spec["width"], spec["height"]
    for field in ("frames","steps","detections","frameMs"):
        if len(item[field]) != count:
            raise ValueError(f"Mismatched frame count in {field}")
    calls = 0
    for rows, detections, step, elapsed in zip(item["frames"],item["detections"],item["steps"],item["frameMs"]):
        ids = check_boxes(rows,width,height)
        check_boxes(detections,width,height)
        tiles = step["tiles"]
        if sorted(set(tiles)) != sorted(tiles) or any(not 0 <= i < 6 for i in tiles):
            raise ValueError("Invalid selected tile")
        calls += len(tiles)+int(step["globalPass"])
        if any(a not in ids or b not in ids or a == b for a,b,*_ in step["links"]):
            raise ValueError("Link references untracked object")
        if any(len(row)!=8 or not 0<=row[6]<=1000 or row[7]<0 for row in rows) or elapsed <= 0:
            raise ValueError("Invalid track or timing")
    if calls != item["metrics"]["calls"] or calls != expected_calls(mode,count,spec["budget"]):
        raise ValueError("Unexpected detector call count")
    return item


def cli(*args, timeout=180):
    subprocess.run([str(CLI),*map(str,args)],stdin=subprocess.DEVNULL,timeout=timeout,check=True)


@contextmanager
def only_one():
    state = ROOT/".aether"
    state.mkdir(exist_ok=True)
    with (state/"benchmark.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("An AETHER Colab benchmark is already running") from exc
        yield state


@contextmanager
def allocated(state):
    marker = state/"owned-session.json"
    if marker.exists():
        raise RuntimeError(f"Another session needs cleanup. Inspect {marker}.")
    name = "aether-"+uuid.uuid4().hex[:10]
    write_json(marker,{"session":name,"stop":f".venv/bin/colab stop -s {name}"})
    owns = False
    try:
        cli("new","-s",name,"--gpu","T4")
        owns = True
        yield name
    finally:
        if owns:
            print(f"Releasing {name}", flush=True)
        # Allocation can succeed before the controller receives its response.
        stopped = subprocess.run([str(CLI),"stop","-s",name],stdin=subprocess.DEVNULL,
                                 capture_output=True,text=True,timeout=100)
        message = stopped.stdout+stopped.stderr
        if stopped.returncode and not (not owns and
                ("not found" in message.lower() or "no active session" in message.lower())):
            raise RuntimeError(f"VM release needs verification. Run .venv/bin/colab stop -s {name}")
        if message.strip():
            print(message.strip(),flush=True)
        marker.unlink()
        try:
            cli("usage",timeout=45)
        except subprocess.TimeoutExpired:
            print("The session was released. Retrying the usage check only.",flush=True)
            cli("usage",timeout=120)


def command(session, local, code, timeout=300):
    path = local/"remote.py"
    path.write_text(code+"\n")
    cli("exec","-s",session,"--timeout",timeout,"-f",path,timeout=timeout+90)


def upload(session, local, remote):
    cli("upload","-s",session,local,remote)


def archive_source(folder, spec):
    archive = folder/"source.zip"
    if archive.is_file():
        with ZipFile(archive) as zipped:
            saved = {name:digest(zipped.read(f"aether/{name}.py")) for name in spec["modules"]}
        if saved != spec["modules"]:
            raise ValueError("Archived source differs from the run manifest")
        return archive
    temporary = archive.with_suffix(".zip.part")
    with ZipFile(temporary,"w") as zipped:
        for name, checksum in spec["modules"].items():
            original = ROOT/"aether"/f"{name}.py"
            raw = original.read_bytes()
            if digest(raw) != checksum:
                raise RuntimeError(f"{original} changed during startup")
            zipped.writestr(f"aether/{name}.py",raw)
    temporary.replace(archive)
    return archive


def stage(session, local, spec, bundle):
    remote = f"content/{session}"
    folder = f"/{remote}"
    command(session,local,"import pathlib\n"
            f"folder = pathlib.Path({folder!r})\nfolder.mkdir()\nprint(folder, flush=True)")
    probe = local/"probe.txt"
    probe.write_text(spec["signature"])
    upload(session,probe,f"{remote}/probe.txt")
    command(session,local,f"from pathlib import Path\nassert Path({folder+'/probe.txt'!r}).read_text() == {spec['signature']!r}\nprint('Upload verified', flush=True)")
    upload(session,bundle,f"{remote}/code.zip")
    key = spec["scene"]
    upload(session,DATA/f"{key}.json",f"{remote}/{key}.json")
    chunks = []
    with (DATA/f"{key}.mp4").open("rb") as stream:
        index = 0
        while part := stream.read(PART_BYTES):
            partfile = local/"video.part"
            partfile.write_bytes(part)
            filename = f"video-{index:03d}.part"
            upload(session,partfile,f"{remote}/{filename}")
            chunks.append(filename)
            index += 1
    command(session,local,"import os, hashlib, shutil, zipfile\nfrom pathlib import Path\n"
            f"os.chdir({folder!r})\n"
            "with zipfile.ZipFile('code.zip') as bundle:\n    bundle.extractall()\n"
            f"assert hashlib.sha256(Path({(key+'.json')!r}).read_bytes()).hexdigest() == {spec['labelSha']!r}\n"
            f"with open({(key+'.mp4')!r},'wb') as output:\n"
            f"    for name in {chunks!r}:\n        with open(name,'rb') as source:\n"
            "            shutil.copyfileobj(source,output)\n        Path(name).unlink()\n"
            f"with open({(key+'.mp4')!r},'rb') as stream:\n"
            f"    assert hashlib.file_digest(stream,'sha256').hexdigest() == {spec['sha256']!r}\n"
            "print('Model input checksums verified', flush=True)")
    return remote, folder


def worker(session, local, folder, *args, timeout=300):
    invocation = ["-u","-m","aether.worker",*map(str,args)]
    command(session,local,"import os, subprocess, sys\n"
            f"env = dict(os.environ, PYTHONPATH={folder+'/runtime'!r})\n"
            f"subprocess.run([sys.executable, *{invocation!r}], cwd={folder!r}, env=env, check=True)",
            timeout=timeout)


def load_cached(target, spec, mode):
    try:
        return load_result(target,spec,mode)
    except FileNotFoundError:
        return None
    except (ValueError,KeyError,TypeError,EOFError,OSError) as error:
        print(f"Ignoring failed checkpoint {target.name}: {error}",flush=True)
        return None


def benchmark(spec, modes, *, dry_run=False, repeat=False):
    kind = "full" if spec["count"] == spec["total"] else "pilot"
    run_id = spec["signature"][:16] + (f"-{uuid.uuid4().hex[:6]}" if repeat else "")
    root = RUNS/spec["scene"]/kind/run_id
    if dry_run:
        key = spec["scene"]
        names = [f"aether/{name}.py" for name in MODULES]+[f"web/data/{key}.{ext}" for ext in ("mp4","json")]
        print(json.dumps({"output":str(root),"upload":names,"config":spec,
                          "calls":{m:expected_calls(m,spec["count"],spec["budget"]) for m in modes}},indent=2))
        return root
    if not CLI.is_file():
        raise RuntimeError("Open Connect Colab.command to install and authenticate the CLI")
    def stop_on_signal(_signum, _frame):
        raise KeyboardInterrupt
    original = signal.signal(signal.SIGTERM,stop_on_signal)
    try:
        with only_one() as state:
            root.mkdir(parents=True,exist_ok=True)
            write_json(root/"manifest.json",spec)
            pending = [m for m in modes if load_cached(root/f"{m}.json.gz",spec,m) is None]
            if not pending:
                print(f"Reused {len(modes)} verified checkpoints from {root}",flush=True)
                return root
            started = time.monotonic()
            source = archive_source(root,spec)
            with allocated(state) as session, tempfile.TemporaryDirectory() as temporary:
                local = Path(temporary)
                remote, folder = stage(session,local,spec,source)
                worker(session,local,folder,"bootstrap")
                worker(session,local,folder,"confirm")
                cli("download","-s",session,f"{remote}/hardware.json",root/"hardware.json")
                for mode in pending:
                    worker(session,local,folder,"run",spec["scene"],mode,spec["budget"],
                           spec["count"],spec["signature"],spec["threshold"])
                    temp = root/f"{mode}.download"
                    cli("download","-s",session,f"{remote}/{mode}.json.gz",temp)
                    result = load_result(temp,spec,mode)
                    temp.replace(root/f"{mode}.json.gz")
                    print(f"Saved {mode}: {result['metrics']['fps']:.2f} FPS to {root}",flush=True)
            write_json(root/"last-job.json",{"elapsedSeconds":round(time.monotonic()-started,2),
                                             "executed":pending,"released":True})
    finally:
        signal.signal(signal.SIGTERM,original)
    return root

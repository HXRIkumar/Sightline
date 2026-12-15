"""Reproducible public camera experiments. Private footage stays on the local path."""
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
import gzip
import json
import math
import re
import signal
import subprocess
import tempfile
from zipfile import ZipFile

from .benchmark import PART_BYTES, RUNS, allocated, cli, command, only_one, upload
from .field_worker import COCO, MIN_SCORE, MODEL_SHA, VERSION, sha
from .media import ROOT

CACHE = ROOT / ".aether/field"
WORK = RUNS / "field"
WORKER = ROOT / "aether/field_worker.py"


@dataclass(frozen=True)
class Camera:
    file: str
    url: str
    digest: str
    author: str
    terms: str


CAMERAS = {
    "blr3": Camera(
        "blr3.webm",
        "https://upload.wikimedia.org/wikipedia/commons/2/29/"
        "Subedar_Chatram_Road,_Gandhi_Nagar,_Bangalore_(2024)_01.webm",
        "7717fd5d249590da2a5a6e9659a6fb1dd5e077805ae99dc30bdb06f1c21708f1",
        "Gpkp", "CC BY-SA 4.0"),
    "blr15": Camera(
        "blr15.webm",
        "https://upload.wikimedia.org/wikipedia/commons/2/22/"
        "Subedar_Chatram_Road,_Gandhi_Nagar,_Bangalore_(2024)_02.webm",
        "53917d26228a651bcf2a3f355c487067d782262819c203f9fb20b7ea2899c7b9",
        "Gpkp", "CC BY-SA 4.0"),
}


def ensure(key):
    source = CAMERAS[key]
    CACHE.mkdir(exist_ok=True, parents=True)
    path = CACHE / source.file
    if not path.is_file():
        temp = path.with_suffix(".download")
        subprocess.run(["curl", "--proto", "=https", "--proto-redir", "=https", "-fSL",
                        "--max-time", "480", "--max-filesize", "355000000",
                        "--user-agent", "AetherField/1.0 (Commons footage analysis)",
                        source.url, "-o", temp], check=True)
        if sha(temp) != source.digest:
            raise ValueError("Unexpected camera input")
        temp.replace(path)
    if sha(path) != source.digest:
        raise ValueError(f"Input {key} has changed")
    return path


def describe(path, key):
    import cv2
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    if not cap.isOpened():
        raise ValueError("Cannot decode input")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width, height = (int(cap.get(i)) for i in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        times = []
        while cap.grab():
            position = cap.get(cv2.CAP_PROP_POS_MSEC)
            if not math.isfinite(position) or not 1 <= fps <= 120:
                raise ValueError("Unusable video clock")
            times.append(round(position*.001, 6))
    finally:
        cap.release()
    n = len(times)
    # An audio stream may outlast the video in a verified public container.
    slack = max(2, round(fps*.5)) if key in CAMERAS and sha(path) == CAMERAS[key].digest else 2
    if n < 2 or abs(n - duration_frames) > slack or any(not 0 < b-a <= .25 for a, b in zip(times, times[1:])):
        raise ValueError(f"Incomplete frames or broken clock. {n}/{duration_frames}")
    elapsed = [round(t-times[0], 6) for t in times]
    worst = max(abs(t*fps-i) for i, t in enumerate(elapsed))
    return dict(key=key, filename=path.name, sha256=sha(path), fps=round(fps, 7),
                count=n, width=width, height=height, timestamps=elapsed,
                clock_error_frames=round(worst, 5))


def rows(folder, meta, key, side):
    run, = [s for s in meta["runs"] if s["source"] == key and s["side"] == side]
    video, = [v for v in meta["config"]["videos"] if v["key"] == key]
    width, height = video["width"], video["height"]
    expected = 0
    for name, digest, count in run["chunks"]:
        if not re.fullmatch(re.escape(f"{key}-{side}-") + r"\d{6}\.json\.gz", name):
            raise ValueError("Invalid shard name")
        path = folder / name
        if sha(path) != digest:
            raise ValueError("Unexpected inference shard")
        with gzip.open(path, "rb") as stream:
            batch = json.loads(stream.read(40_000_000))
        if not 0 < len(batch) == count <= 200:
            raise ValueError("Shard length mismatch")
        for n, dt, elapsed, detections in batch:
            if n != expected or not 0 < dt <= elapsed < 60_000 or len(detections) > 180:
                raise ValueError("Missing frame, bad timing or excessive output")
            for kind, a, b, c, d, p, contour in detections:
                if (kind not in COCO or not 0 <= a < c <= width or not 0 <= b < d <= height
                        or not MIN_SCORE-1e-5 <= p <= 1 or len(contour) % 2 or len(contour) > 84
                        or not all(isinstance(q, int) and 0 <= q <= (height if i%2 else width)
                                   for i, q in enumerate(contour))):
                    raise ValueError(f"Invalid detection at {key} frame {n}")
            yield n, dt, elapsed, detections
            expected += run["step"]
    if run["frames"] != len(range(0, video["count"], run["step"])) or expected != run["frames"] * run["step"]:
        raise ValueError("Incomplete result")


def validate(folder, meta, manifest):
    if (meta["config"] != manifest or meta["worker"] != sha(WORKER)
            or meta["weights"] != MODEL_SHA or meta["ultralytics"] != VERSION
            or not meta["hardware"] or not meta["cuda"]):
        raise ValueError("Detector identity failed")
    expected = [(v["key"], side, stride) for v in manifest["videos"]
                for side, stride in manifest["resolutions"]]
    if [(s["source"], s["side"], s["step"]) for s in meta["runs"]] != expected:
        raise ValueError("Incomplete benchmark")
    for key, side, _ in expected:
        for _ in rows(folder, meta, key, side):
            pass


def get_file(session, name, dest):
    for attempt in range(3):
        try:
            cli("download", "-s", session, "content/" + name, dest, timeout=90)
            return
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
            if attempt == 2:
                raise
            print(f"Transfer interrupted. Retrying {name}", flush=True)


def extract_shards(bundle, local, entries):
    with ZipFile(bundle) as archive:
        if sorted(archive.namelist()) != sorted(entries):
            raise ValueError("Unexpected archive contents")
        for name, digest in entries.items():
            info = archive.getinfo(name)
            if (not re.fullmatch(r"[a-z0-9]+-\d{3,4}-\d{6}\.json\.gz", name)
                    or info.file_size > 5_000_000):
                raise ValueError("Unexpected remote file")
            path = local / name
            path.write_bytes(archive.read(info))
            if sha(path) != digest:
                raise ValueError("Download incomplete")


def collect(session, local, folder, config, check=validate):
    get_file(session, "results.json", local / "results.json")
    meta = json.loads((local / "results.json").read_text())
    entries = {}
    for run in meta["runs"]:
        for name, digest, _ in run["chunks"]:
            if name in entries or not re.fullmatch(r"[a-z0-9]+-\d{3,4}-\d{6}\.json\.gz", name):
                raise ValueError("Unexpected remote file")
            entries[name] = digest
    names = list(entries)
    for i in range(0, len(names), 8):
        group = names[i:i+8]
        name = f"field-{i}.zip"
        command(session, local, "import zipfile\n"
                f"with zipfile.ZipFile('/content/{name}', 'w') as z:\n"
                f"    for p in {group!r}: z.write('/content/'+p,p)\nprint('Ready')")
        get_file(session, name, local / name)
        extract_shards(local / name, local, {k: entries[k] for k in group})
    check(local, meta, config)
    for run in meta["runs"]:
        for name, *_ in run["chunks"]:
            (local / name).replace(folder / name)
    (local / "results.json").replace(folder / "results.json")
    print("Checked all frame and model hashes", folder, flush=True)


def stage(session, local, paths):
    for path in paths:
        if path.stat().st_size < PART_BYTES:
            upload(session, path, "content/" + path.name)
            continue
        names = []
        with path.open("rb") as video:
            while part := video.read(PART_BYTES):
                name = f"chunk-{len(names)}"
                (local / name).write_bytes(part)
                upload(session, local / name, "content/" + name)
                names.append(name)
        command(session, local, "from pathlib import Path\n"
                f"with Path('/content/{path.name}').open('wb') as target:\n"
                f"    for k in {names!r}: target.write((Path('/content') / k).read_bytes())")


def stage_public(session, local, key):
    camera = CAMERAS[key]
    code = (
        "from pathlib import Path\nimport hashlib,subprocess\n"
        f"p=Path('/content/{camera.file}')\n"
        f"subprocess.run(['curl','-fsSL','--proto','=https','--proto-redir','=https',"
        f"'--max-time','170','--max-filesize','355000000','-A','AetherField/1.0 (Commons "
        f"footage analysis)',{camera.url!r},'-o',str(p)],check=True)\n"
        f"with p.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()=={camera.digest!r}\n"
        "print(p.name, 'verified')")
    try:
        command(session,local,code,timeout=185)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        print("Using the verified local copy for", key, flush=True)
        stage(session, local, [ensure(key)])


def launch(keys, folder, resolutions):
    paths = [ensure(key) for key in keys]
    config = dict(videos=[describe(p, k) for k, p in zip(keys, paths)], resolutions=resolutions)
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "results.json"
    if out.exists():
        validate(folder, json.loads(out.read_text()), config)
        print("Reused", out)
        return
    print([{k:v for k,v in spec.items() if k != "timestamps"} for spec in config["videos"]], flush=True)
    (folder / "config.json").write_text(json.dumps(config))
    (folder / "field_worker.py").write_bytes(WORKER.read_bytes())
    with only_one() as state, tempfile.TemporaryDirectory(dir=folder) as tmp, allocated(state) as session:
        local = Path(tmp)
        stage(session, local, [folder / "field_worker.py", folder / "config.json"])
        command(session, local, "import torch\nassert torch.cuda.is_available()\nprint(torch.cuda.get_device_name())")
        for key in keys:
            stage_public(session, local, key)
        code = ("from pathlib import Path\nimport subprocess, sys, hashlib\n"
                f"assert hashlib.sha256(Path('/content/field_worker.py').read_bytes()).hexdigest()=={sha(WORKER)!r}\n"
                "subprocess.run([sys.executable,'-u','field_worker.py'],cwd='/content',check=True)")
        command(session, local, code, timeout=2100)
        collect(session, local, folder, config)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("cameras", nargs="+", choices=tuple(CAMERAS))
    p.add_argument("--out", type=Path, default=WORK)
    p.add_argument("--full-comparison", action="store_true")
    args = p.parse_args()
    if len(set(args.cameras)) != len(args.cameras):
        p.error("Select distinct cameras")
    def finish(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, finish)
    launch(args.cameras, args.out, [[1536, 1], [768, 1 if args.full_comparison else 10]])


if __name__ == "__main__":
    main()

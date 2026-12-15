"""Offline frame inspector for recorded public GPU runs. No server or GPU is needed for playback."""
from argparse import ArgumentParser
import base64
import gzip
import json
import os
from pathlib import Path
from urllib.parse import quote
import webbrowser

from .field_run import CAMERAS, WORK, ensure, rows, validate


def export(folder=WORK/"market"):
    meta = json.loads((folder/"results.json").read_text())
    spec = json.loads((folder/"config.json").read_text())
    validate(folder, meta, spec)
    out = folder/"inspect"
    out.mkdir(exist_ok=True)
    info = {}
    for v in spec["videos"]:
        key = v["key"]
        movie = ensure(key)
        if v["sha256"] != CAMERAS[key].digest or v["clock_error_frames"] > .15:
            raise ValueError("Inspector needs the indexed public source with a uniform clock")
        path = quote(os.path.relpath(movie, out))
        sides = {}
        for run in meta["runs"]:
            if run["source"] != key or run["step"] != 1:
                continue
            side = run["side"]
            sides[side] = round(run["frames"]/run["elapsed"], 2)
            frames = list(rows(folder, meta, key, side))
            raw = json.dumps(frames, separators=(",",":"), allow_nan=False).encode()
            data = base64.b64encode(gzip.compress(raw, 2, mtime=0)).decode()
            (out/f"{key}-{side}.js").write_text(f'loadFrames("{key}",{side},"{data}");')
        if not sides:
            raise ValueError("Choose a run with every frame")
        info[key] = dict(src=path, count=v["count"], fps=v["fps"], sides=sides,
                         part="02" if key == "blr15" else "01",
                         model=meta["model"], hardware=meta["hardware"], precision=meta["precision"])
    page = Path(__file__).with_name("field_inspector.html").read_text()
    dest = out/"Sightline.html"
    dest.write_text(page.replace("/*RUN_DATA*/{}",json.dumps(info).replace("<",r"\u003c")))
    return dest


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=WORK/"market")
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    file = export(args.folder.resolve())
    print(file)
    if args.open:
        webbrowser.open(file.as_uri())

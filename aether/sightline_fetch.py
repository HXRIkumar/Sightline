"""Stage public camera previews on a CPU runtime and verify each returned chunk."""
import hashlib
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import uuid

from .benchmark import cli, command, only_one, upload
from .media import ROOT
from .sightline_source import CAMERAS


def fetch_labels(dest):
    path = dest/"labels.zip"
    digest = "1d95151ec845f05a3518ad867613820f"
    if path.exists() and hashlib.md5(path.read_bytes()).hexdigest() == digest:
        return
    partial = path.with_suffix(".zip.partial")
    subprocess.run(["curl", "-fsSL", "--retry", "2", "--max-time", "90",
                    "--max-filesize", "1500000", "-o", str(partial),
                    "https://zenodo.org/records/21545806/files/train_labels.zip?download=1"],
                   check=True)
    if hashlib.md5(partial.read_bytes()).hexdigest() != digest:
        raise ValueError("Label checksum mismatch")
    partial.replace(path)


def retrieve(session, local, target, name):
    manifest = target/f"{name}.manifest.json"
    cli("download","-s",session,"content/"+manifest.name,manifest)
    data = json.loads(manifest.read_text())
    filename = name + (".zip" if name=="chennai" else ".mp4")
    if data["file"] != filename or not 0<len(data["parts"])<=64:
        raise ValueError("Bad transfer manifest")
    tmp = target/(filename+".partial")
    with tmp.open("wb") as out:
        for i, digest in enumerate(data["parts"]):
            part = f"{name}.{i:03d}.part"
            cli("download","-s",session,"content/"+part,local/part)
            raw = (local/part).read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"Bad part {part}")
            out.write(raw)
    tmp.replace(target/filename)
    print("Verified",filename,flush=True)


def fetch(names):
    if not names or set(names)-set(CAMERAS)-{"chennai"}:
        raise ValueError("Choose chennai, car, drone or roadside")
    failed = []
    with only_one() as state, tempfile.TemporaryDirectory() as folder:
        local = Path(folder)
        dest = state / "sightline"
        dest.mkdir(exist_ok=True)
        if "chennai" in names:
            fetch_labels(dest)
        session = "sightline-"+uuid.uuid4().hex[:9]
        cli("new","-s",session)
        try:
            upload(session,ROOT/"aether/sightline_source.py","content/sightline_source.py")
            for name in names:
                try:
                    try:
                        command(session, local, "import os, sys\nos.chdir('/content')\n"
                                "from sightline_source import prepare\n"
                                f"prepare({name!r})", timeout=2200)
                    except subprocess.CalledProcessError:
                        print("Checking for completed output after interrupted session", flush=True)
                        command(session, local, "from pathlib import Path\n"
                                f"assert Path('/content/{name}.manifest.json').is_file(), "
                                "'No completed camera export'", timeout=1500)
                    retrieve(session,local,dest,name)
                except Exception as error:
                    print("Failed", name, error, flush=True)
                    failed.append(name)
        finally:
            cli("stop","-s",session)
    if failed:
        raise RuntimeError("Incomplete sources: "+", ".join(failed))


if __name__ == "__main__":
    fetch(sys.argv[1:])

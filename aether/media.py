"""Prepare just the selected public sequences, without fetching whole datasets."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "web" / "data"
CLASSES = ["Ignore", "Pedestrian", "People", "Bicycle", "Car", "Van", "Truck",
           "Tricycle", "Awning tricycle", "Bus", "Motorcycle", "Other"]
REV = "1ec3d15d4d5a5b4db3f00f29f93ca8979fbebc91"
MIRROR = f"https://huggingface.co/datasets/vanthanh/VisDrone2019-MOT/resolve/{REV}"
VISDRONE = "https://github.com/VisDrone/VisDrone-Dataset"
SUPERVISELY = "https://github.com/supervisely-ecosystem/oriented-bbox-video-sample-annotated"
SCENES = {
    "junction": dict(
        name="Boulevard junction", split="train", sequence="uav0000138_00000_v", count=213,
        directory=(8076901290, 8080572990),
        index_hash="983fca1885700c6a67f4147a1e2eb2d8edae936f380cbf56f33037f05f559eb2",
        annotation_hash="fc49c4cc6a977662df81528e6315a4b35dce1ffaaa18c3f8614b29e736d9144a"),
    "crossing": dict(
        name="Cycle crossing", split="val", sequence="uav0000137_00458_v", count=233,
        directory=(1601988545, 1602397759),
        index_hash="de29aff4f89021703999f803b68ce2eb8c9874b154919252542edba0044d630e",
        annotation_hash="f055c20516df44a7092500e868830ac3a07f24e02f3241992ff211e3438887cc"),
    "overhead": dict(name="Overhead crossroads", sequence="traffic.mp4", count=419)
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check(data, expected):
    if digest(data) != expected:
        raise ValueError("The public dataset checksum changed. No data was imported.")
    return data


def download(url, size, segment=None):
    args = ["curl", "-fsSL", "--proto", "=https", "--proto-redir", "=https",
            "--retry", "2", "--retry-delay", "1", "--max-time", "90",
            "--max-filesize", str(size)]
    if segment:
        args.extend(["--range", f"{segment[0]}-{segment[1]-1}"])
    data = subprocess.check_output(args + [url])
    if segment and len(data) != size:
        raise ValueError("Incomplete HTTP range response")
    return data


class Section(io.BytesIO):
    """Keep ZIP offsets absolute even while only a small byte range is buffered."""
    def __init__(self, base, data):
        super().__init__(data)
        self.base = base

    def seek(self, offset, whence=0):
        relative = offset if whence else offset - self.base
        return self.base + super().seek(relative, whence)

    def tell(self):
        return self.base + super().tell()


def visdrone_labels(raw, count):
    labels, ignored = [[] for _ in range(count)], [[] for _ in range(count)]
    for row in csv.reader(io.StringIO(raw.decode("utf-8-sig"))):
        frame, tid, x, y, w, h, valid, category = map(int, row[:8])
        if not 1 <= frame <= count or w <= 0 or h <= 0:
            raise ValueError("Invalid VisDrone annotation")
        if valid and 1 <= category <= 10:
            labels[frame-1].append([tid+1, category, x, y, w, h])
        else:
            ignored[frame-1].append([x, y, w, h])
    return labels, ignored


def ffmpeg():
    executable = shutil.which("ffmpeg")
    if not executable:
        try:
            import imageio_ffmpeg
        except ImportError as exc:
            raise SystemExit("Media preparation needs FFmpeg. Run uv run --with imageio-ffmpeg==0.6.0 python -m aether prepare") from exc
        executable = imageio_ffmpeg.get_ffmpeg_exe()
    return executable


def encode(images, filename):
    cmd = [ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "1",
           "-f", "image2pipe", "-framerate", "20", "-vcodec", "mjpeg", "-i", "pipe:0",
           "-an", "-vf", "scale=2688:1512:in_range=full:out_range=tv",
           "-c:v", "libx264", "-threads", "2", "-preset", "veryfast", "-crf", "17",
           "-pix_fmt", "yuv420p", "-g", "20", "-movflags", "+faststart", str(filename)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        try:
            for raw in images:
                encoder.stdin.write(raw)
        finally:
            encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("FFmpeg could not encode the frames")


def drone(scene, video):
    split, seq = scene["split"], scene["sequence"]
    prefix = f"VisDrone2019-MOT-{split}"
    url = f"{MIRROR}/{prefix}.zip"

    def get(start, end):
        if not 0 < end-start < 27_000_000:
            raise ValueError("Unexpected data range")
        return download(url, end-start, (start, end))

    start, end = scene["directory"]
    index = check(get(start, end), scene["index_hash"])
    with ZipFile(Section(start, index)) as archive:
        members = archive.infolist()
        offsets = {a.header_offset: b.header_offset for a,b in zip(members, members[1:])}

        def read(group):
            begin = group[0].header_offset
            stop = offsets.get(group[-1].header_offset, start)
            archive.fp = Section(begin, get(begin, stop))
            for item in group:
                if item.file_size > 2_500_000:
                    raise ValueError("Archive member exceeds demo limits")
                yield archive.read(item)

        ann = archive.getinfo(f"{prefix}/annotations/{seq}.txt")
        raw = check(next(read([ann])), scene["annotation_hash"])
        labels, ignored = visdrone_labels(raw, scene["count"])
        files = [archive.getinfo(f"{prefix}/sequences/{seq}/{i+1:07d}.jpg")
                 for i in range(scene["count"])]

        def chunks():
            for i in range(0, len(files), 32):
                yield from read(files[i:i+32])
                print(f'{seq}  {min(i+32, len(files))}/{len(files)} frames', flush=True)

        encode(chunks(), video)
    return dict(width=2688, height=1512, fps=20, frames=labels, ignore=ignored,
                source="VisDrone 2019 MOT", url=VISDRONE, split=split, rate="preview")


def overhead(scene, video, local=None):
    data = Path(local).read_bytes() if local else download(
        SUPERVISELY + "/releases/download/v1.0.0/project.zip", 7_000_000)
    check(data, "8f3307c3ce70503cde217c53b9ce010472f1e2b6633892007b3f5d8c00b81134")
    with ZipFile(io.BytesIO(data)) as archive:
        video.write_bytes(archive.read("project/ds0/video/traffic.mp4"))
        ann = json.loads(archive.read("project/ds0/ann/traffic.mp4.json"))
    category = dict(Car=4, Trailer=6, Motorcycle=10)
    objects = {o["key"]: (i+1, category[o["classTitle"]]) for i,o in enumerate(ann["objects"])}
    labels = [[] for _ in range(ann["framesCount"])]
    for frame in ann["frames"]:
        for figure in frame["figures"]:
            if figure["geometryType"] != "oriented_bbox":
                raise ValueError("Unexpected box format")
            geometry = figure["geometry"]
            (x1,y1),(x2,y2) = geometry["points"]
            c, s = abs(math.cos(geometry["angle"])), abs(math.sin(geometry["angle"]))
            w, h = abs(x2-x1), abs(y2-y1)
            w, h = w*c + h*s, w*s + h*c
            box = [round((x1+x2-w)/2), round((y1+y2-h)/2), round(w), round(h)]
            labels[frame["index"]].append([*objects[figure["objectKey"]], *box])
    return dict(**ann["size"], frames=labels, ignore=[[] for _ in labels], fps=24,
                source="Supervisely", url=SUPERVISELY, split="sample", rate="video")


def write_json(path, value, prefix=""):
    text = json.dumps(value, separators=(",",":"), allow_nan=False, ensure_ascii=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(prefix + text + (";\n" if prefix else "\n"), encoding="utf-8")
    tmp.replace(path)


def prepare(key, local=None):
    scene = SCENES[key]
    DATA.mkdir(parents=True, exist_ok=True)
    dest, annotations = DATA / (key + ".mp4"), DATA / (key + ".json")
    if annotations.exists() and dest.exists():
        cached = json.loads(annotations.read_text())
        if cached.get("sha256") == digest(dest.read_bytes()):
            return cached
        raise ValueError(f"Changed local video {dest}. Check the file before replacing it.")
    with tempfile.TemporaryDirectory(dir=DATA) as folder:
        video = Path(folder) / (key + ".mp4")
        item = overhead(scene, video, local) if key == "overhead" else drone(scene, video)
        if len(item["frames"]) != scene["count"] or video.stat().st_size < 1000:
            raise ValueError("Incomplete replay")
        item.update(id=key, name=scene["name"], sequence=scene["sequence"],
                    sha256=digest(video.read_bytes()))
        write_json(Path(folder) / annotations.name, item)
        video.replace(dest)
        (Path(folder) / annotations.name).replace(annotations)
    return item

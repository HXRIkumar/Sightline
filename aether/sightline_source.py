"""Fetch public camera data on Colab, retaining native frame indices in small local previews."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from zipfile import ZipFile
import zlib

CHENNAI = "https://zenodo.org/records/21545806/files/train.zip?download=1"
MURCIA = ("https://zenodo.org/records/18375218/files/"
          "Dataset_Multi-perspective%20Traffic%20Video%20Recording.zip?download=1")
CAMERAS = {
    "car": ("Car_2_no_fall.mp4", 3717516142, 426317466, 426292960, 3741228439),
    "drone": ("Drone_2_no_fall.MP4", 4571616794, 884711853, 886288633, 3762942466),
    "roadside": ("RSU_2_no_fall.MOV", 6326058963, 419132171, 421885895, 759230815),
}
PART = 20 * 1024 * 1024


def ranges(url, offset, length):
    """Read bounded chunks in order and reject servers that ignore Range."""
    def get(start):
        stop = min(start + PART, offset + length)
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "chunk"
            hdr = Path(folder) / "header"
            for attempt in range(3):
                result = subprocess.run([
                    "curl", "-fsSL", "--max-time", "150", "--connect-timeout", "12",
                    "--range", f"{start}-{stop-1}", "--max-filesize", str(stop-start),
                    "-D", str(hdr), "-o", str(dest), url if attempt != 1 else url.split("?")[0],
                ])
                if (result.returncode == 0 and dest.stat().st_size == stop-start
                        and f"bytes {start}-{stop-1}/" in hdr.read_text().lower()):
                    return dest.read_bytes()
                print(f"Range {start}-{stop-1} failed on attempt {attempt+1}", flush=True)
        raise IOError(f"Missing bytes at {start}")

    starts = iter(range(offset, offset+length, PART))
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(get, start) for _, start in zip(range(3), starts)]
        while jobs:
            yield jobs.pop(0).result()
            if (start := next(starts, None)) is not None:
                jobs.append(pool.submit(get, start))


def chennai(target):
    digest = hashlib.md5()
    with target.open("wb") as dest:
        for j, chunk in enumerate(ranges(CHENNAI, 0, 679719053)):
            dest.write(chunk)
            digest.update(chunk)
            if j % 4 == 0:
                print(f"Chennai {dest.tell()//1000000} MB", flush=True)
    if digest.hexdigest() != "391cddd5250c9faa0c827ddd8d3c662a":
        raise ValueError("Chennai checksum mismatch")


def extract_camera(camera, target):
    name, offset, packed, size, crc = CAMERAS[camera]
    dec = zlib.decompressobj(-15)
    check = 0
    left = packed
    with target.open("wb") as out:
        for j, block in enumerate(ranges(MURCIA, offset, packed+512)):
            if not j:
                if block[:4] != b"PK\x03\x04" or int.from_bytes(block[8:10],"little") != 8:
                    raise ValueError("Unexpected archive format")
                n, m = struct.unpack("<HH", block[26:30])
                if not block[30:30+n].decode().endswith("/" + name):
                    raise ValueError("Wrong camera file")
                block = block[30+n+m:]
            payload = dec.decompress(block[:left], size-out.tell()+1)
            left -= min(len(block),left)
            if dec.unconsumed_tail or out.tell()+len(payload)>size:
                raise ValueError("Extraction exceeded expected length")
            out.write(payload)
            check = zlib.crc32(payload, check)
            if j%5 == 0:
                print(camera, out.tell()//1000000, "MB", flush=True)
    if left or not dec.eof or check != crc or target.stat().st_size != size:
        raise ValueError(f"Corrupt {camera} data")


def inspect_video(path):
    args = ["ffprobe","-v","error","-select_streams","v:0","-show_entries",
            "stream=width,height,avg_frame_rate,duration,nb_frames,start_time,r_frame_rate",
            "-of","json",str(path)]
    return json.loads(subprocess.check_output(args))["streams"][0]


def preview_camera(name):
    source = Path(name+".source.mp4")
    extract_camera(name, source)
    info = inspect_video(source)
    print(name, info, flush=True)
    output = Path(name+".mp4")
    subprocess.run(["ffmpeg","-nostdin","-v","error","-y","-i",str(source),"-an",
                    "-vf","fps=15,scale=960:-2","-c:v","libx264","-crf","20",
                    "-pix_fmt","yuv420p","-preset","veryfast","-movflags","+faststart",
                    str(output)],check=True)
    return dict(source=info, preview=inspect_video(output), sourceCRC=CAMERAS[name][-1])


def preview_chennai():
    import cv2
    import numpy as np

    chennai(Path("input.zip"))
    with ZipFile("input.zip") as z:
        files = sorted(n for n in z.namelist() if n.endswith("_enh.jpg"))
        if len(files) != 1855:
            raise ValueError("Unexpected file count")
        with ZipFile("chennai.zip","w") as out:
            for i, name in enumerate(files):
                image = cv2.imdecode(np.frombuffer(z.read(name),np.uint8),cv2.IMREAD_REDUCED_COLOR_2)
                if image is None:
                    raise ValueError(name)
                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY,87])
                if not ok:
                    raise ValueError("JPEG encoding failed")
                out.writestr(Path(name).name,encoded.tobytes())
                if i%400 == 0:
                    print(f"Chennai {i} frames",flush=True)
    return dict(count=len(files),preview="half dimensions, JPEG quality 87",sourceMD5="391cddd5250c9faa0c827ddd8d3c662a")


def split(path, meta):
    parts = []
    with path.open("rb") as stream:
        while data := stream.read(5*1024*1024):
            piece = path.with_suffix(f".{len(parts):03d}.part")
            piece.write_bytes(data)
            parts.append(hashlib.sha256(data).hexdigest())
    manifest = {"file":path.name, "info":meta, "parts":parts}
    path.with_suffix(".manifest.json").write_text(json.dumps(manifest))
    print(path.name, path.stat().st_size, "bytes in",len(parts),"parts",flush=True)


def prepare(name):
    if name == "chennai":
        split(Path("chennai.zip"),preview_chennai())
    elif name in CAMERAS:
        split(Path(name+".mp4"),preview_camera(name))
    else:
        raise ValueError("Unknown source")


if __name__ == "__main__":
    if os.getcwd() != "/content":
        raise SystemExit("Run this stage in a fresh Colab session.")
    prepare(sys.argv[1])

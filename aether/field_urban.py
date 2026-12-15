"""Compare an India-specific vehicle detector on a small pinned transfer set."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import json

from .benchmark import allocated, cli, command, only_one, sha, upload
from .field_external import BASE
from .field_labels import ANNOTATIONS


REVISION = "4a22412775adb6f97f22735647afee976b4638a0"
WEIGHTS = "12dbeb8f6fa207d19446fa652fc4313359fbec267027c8c01641004dcf1d0150"
URL = ("https://huggingface.co/iisc-aim/UVH-26/resolve/" + REVISION +
       "/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt")


def source_files(mode):
    if mode == "camera":
        return [(f"camera/{key}-{n}.jpg", BASE.parent/f"{key}-{n}.jpg")
                for key, cases in ANNOTATIONS.items() for n in sorted(cases)]
    files = []
    for split in ("val", "train"):
        selected = sorted((BASE/"images"/split).glob("*.jpg"))
        if split == "train":
            selected = selected[:24]
        files.extend((str(path.relative_to(BASE)), path) for path in selected)
    return files


def run(output, mode="mixed"):
    if mode not in ("mixed", "camera"):
        raise ValueError("Unknown image set")
    if output.exists():
        raise FileExistsError("Choose a fresh output directory")
    files = source_files(mode)
    output.mkdir(parents=True)
    manifest = {name: sha(path) for name, path in files}
    (output/"manifest.json").write_text(json.dumps(dict(model=URL, weights=WEIGHTS,
                                                       images=manifest), indent=2))
    with only_one() as state, TemporaryDirectory(dir=output) as temp, allocated(state) as session:
        local = Path(temp)
        archive = local/"images.zip"
        with ZipFile(archive, "w") as zipped:
            for name, path in files:
                zipped.write(path, name)
        remote = f"content/{session}"
        command(session, local, f"from pathlib import Path\nPath('/{remote}').mkdir()")
        upload(session, archive, remote+"/images.zip")
        code = f'''
import hashlib, json, pathlib, subprocess, sys, urllib.request, zipfile
root = pathlib.Path('/{remote}')
manifest = {manifest!r}
with zipfile.ZipFile(root/'images.zip') as archive:
    archive.extractall(root/'images')
for name, expected in manifest.items():
    assert hashlib.sha256((root/'images'/name).read_bytes()).hexdigest() == expected
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics==8.3.237'], check=True)
import torch
from ultralytics import YOLO
assert torch.cuda.is_available(), 'No CUDA device; refusing CPU fallback'
weights = root/'urban.pt'
urllib.request.urlretrieve({URL!r}, weights)
assert hashlib.sha256(weights.read_bytes()).hexdigest() == {WEIGHTS!r}
model = YOLO(str(weights))
results = {{}}
for side in (640, 1280):
    by_image = {{}}
    for name in sorted(manifest):
        result = model.predict(source=str(root/'images'/name), imgsz=side, conf=.15,
                               device=0, verbose=False, save=False)[0]
        boxes = result.boxes
        by_image[name] = [
            [int(k), *[round(float(v), 3) for v in xy], round(float(p), 5)]
            for xy, p, k in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(),
                                boxes.cls.cpu().numpy())]
    results[str(side)] = by_image
payload = dict(model='iisc-aim/UVH-26 YOLOv11-S', weights_sha256={WEIGHTS!r},
               revision={REVISION!r}, device=torch.cuda.get_device_name(),
               classes=model.names, images=manifest, predictions=results)
(root/'predictions.json').write_text(json.dumps(payload, allow_nan=False))
print('Completed', len(manifest), 'images at two resolutions', payload['device'])
'''
        command(session, local, code, timeout=2100)
        cli("download", "-s", session, remote+"/predictions.json", output/"predictions.json", timeout=120)
    result = json.loads((output/"predictions.json").read_text())
    if result["images"] != manifest or result["weights_sha256"] != WEIGHTS or \
            "T4" not in result["device"] or any(set(rows) != set(manifest) for rows in result["predictions"].values()):
        raise ValueError("Transfer result does not match the source manifest")
    return result


if __name__ == "__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("mixed", "camera"), default="mixed")
    args = parser.parse_args()
    result = run(args.output, args.mode)
    print("Saved", len(result["images"]), "frames", result["device"])

"""Pinned, data-only model files for local crossing experiments."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import subprocess

Z = Path(__file__).resolve().parents[1] / ".aether/field/models"
artifacts = {
    "rf": (
        "Roboflow/rf-detr-medium",
        "1b5b672408f86dd38e05dd3cf3f2e0834e545a59",
        "e52098adc46969794fbdd16e0548a62b81ba0c0f4b14392676edba50be9a69f6",
        134812328,
    ),
    "gd": (
        "IDEA-Research/grounding-dino-tiny",
        "a2bb814dd30d776dcf7e30523b00659f4f141c71",
        "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3",
        689359096,
    ),
    "sam2": (
        "facebook/sam2.1-hiera-tiny",
        "de431c4043854a71d8101e17995dfe596bf101a5",
        "48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7",
        155908064,
    ),
}


def model_path(tag, root=Z, download=False):
    name, rev, sha, size = artifacts[tag]
    dest = root / tag
    files = ["config.json", "preprocessor_config.json", "model.safetensors"]
    files += dict(
        gd=[
            "added_tokens.json",
            "special_tokens_map.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "vocab.txt",
        ],
        sam2=["processor_config.json", "video_preprocessor_config.json"],
    ).get(tag, [])
    if download:
        dest.mkdir(parents=True, exist_ok=True)
    digests = {}
    for filename in files:
        p = dest / filename
        candidate = p
        limit = size if filename == "model.safetensors" else 1_500_000
        if not p.exists() and download:
            candidate = p.with_suffix(p.suffix + ".part")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "--retry",
                    "2",
                    "--max-time",
                    "450",
                    "--max-filesize",
                    str(limit),
                    "-o",
                    str(candidate),
                    f"https://huggingface.co/{name}/resolve/{rev}/{filename}",
                ],
                check=True,
            )
        if not 0 < candidate.stat().st_size <= limit:
            raise ValueError("Unexpected model file size")
        with candidate.open("rb") as f:
            digests[filename] = hashlib.file_digest(f, "sha256").hexdigest()
        if filename == "model.safetensors" and (
            digests[filename] != sha or candidate.stat().st_size != size
        ):
            raise ValueError("Detector weight mismatch")
        if filename.endswith(".json"):
            json.loads(candidate.read_text())
        if candidate != p:
            candidate.replace(p)
    stamp = dest / "checksums.json"
    if download and not stamp.exists():
        with stamp.open("x") as stream:
            json.dump(digests, stream, indent=2)
    if json.loads(stamp.read_text()) != digests:
        raise ValueError("Model configuration changed")
    return dest


def fetch(tags):
    with ThreadPoolExecutor(3) as pool:
        for saved in pool.map(lambda k: model_path(k, download=True), tags):
            print(saved, flush=True)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=artifacts)
    args = parser.parse_args()
    fetch(list(dict.fromkeys(args.models)))

"""Fetch the preselected TrafficMOT evaluation frames from the authors' public release."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import re
import subprocess
import tempfile


SOURCES = {
    "middle": ("1Zo2jSdK_lzhesNBfsAt3vEPDr8bnjUEa", "1LL0soe1y7iQ9vRpQVJ0oLGzRgQRE_kD4", 30),
    "first": ("1kucYpCBpBK5SUMkfLTcfF9MsulsmvvS4", "1npG6EAZ9GKILsGNPNRlhYxaOoB_pTNd2", 0),
}


def fetch(url):
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp)/"payload"
        subprocess.run(["curl","-fsSL","--proto","=https","--proto-redir","=https",
                        "--max-time","90","--retry","2","--max-filesize","12000000",
                        "-o",str(f),url], check=True)
        return f.read_bytes()


def listing(identifier):
    page = fetch("https://drive.google.com/drive/folders/"+identifier).decode()
    chunks = re.split(r'data-id="([a-zA-Z0-9_-]{25,})"',page)
    return {match.group(1):file_id for file_id,html in zip(chunks[1::2],chunks[2::2])
            if (match := re.search('data-tooltip="([^ "]+) ',html))}


def prepare(folder, sample):
    a,b,n = SOURCES[sample]
    images,labels = listing(a),listing(b)
    if set(images)!=set(labels) or len(images)!=27:
        raise ValueError("TrafficMOT release inventory changed")
    selected = set(images)
    if sample=="first":
        selected -= set(listing(SOURCES["middle"][0]))
        if len(selected)!=25:
            raise ValueError("Unexpected sequence overlap")
    folder.mkdir(parents=True,exist_ok=True)

    def download(key):
        if not re.fullmatch(r"[a-zA-Z0-9_]+[.][0-9]+",key):
            raise ValueError("Unexpected sequence name")
        directory = folder/key
        directory.mkdir(exist_ok=True)
        result = {}
        for ext,collection in (("jpg",images),("csv",labels)):
            name = f"frame{n}.{ext}"
            f = directory/name
            index = directory/(ext+".json")
            if not index.exists():
                index.write_text(json.dumps(listing(collection[key])))
            ident = json.loads(index.read_text())[name]
            data = f.read_bytes() if f.exists() else fetch(
                "https://drive.usercontent.google.com/download?id="+ident+"&export=download")
            if ext=="jpg":
                if data.count(b"\xff\xd8")!=1 or not data.endswith(b"\xff\xd9"):
                    raise ValueError(f"Invalid JPEG {key}")
            elif not data.startswith(b"video,imagePath"):
                raise ValueError(f"Invalid CSV {key}")
            if not f.exists():
                f.write_bytes(data)
            result[ext] = dict(id=ident,sha256=sha256(data).hexdigest())
        print(key,flush=True)
        return key,result

    with ThreadPoolExecutor(3) as pool:
        index = dict(pool.map(download,sorted(selected)))
    with (folder/"index.json").open("x") as out:
        json.dump(index,out,indent=2)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("sample",choices=SOURCES)
    parser.add_argument("folder",type=Path)
    args = parser.parse_args()
    prepare(args.folder,args.sample)

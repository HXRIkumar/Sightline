"""Pinned OC-SORT adapter for replay on existing detections."""
from hashlib import sha1
import importlib
from pathlib import Path
import subprocess
import sys

import numpy as np

from .field_tracks import consolidate

REV = "8462e7e729a93ccd3bd995c0a79a890336cb3a0b"
BLOBS = {
    "association.py": "44f57af4857e2fd6e93e2c67c5e00ea92f5b3ecc",
    "kalmanfilter.py": "0922688f5817376450987b240342cab4618b3e47",
    "ocsort.py": "ffccef2bfce163f4a3ab94871eaaf3b8349a3986",
}
BASE = Path(__file__).resolve().parents[1]/".aether"/"oc-deps"
SOURCE = BASE / ("sightline_oc_"+REV)

def check_source(fetch=False):
    if fetch:
        SOURCE.mkdir(parents=True, exist_ok=True)
    for name, expected in BLOBS.items():
        path=SOURCE/name
        if fetch and not path.exists():
            data=subprocess.run(["curl","--proto","=https","-fsS","--retry","2",
                "--max-filesize","250000","--max-time","30",
                f"https://raw.githubusercontent.com/noahcao/OC_SORT/{REV}/trackers/ocsort_tracker/{name}"],
                check=True,stdout=subprocess.PIPE).stdout
        else:
            data=path.read_bytes()
        if sha1(f"blob {len(data)}\0".encode()+data).hexdigest()!=expected:
            raise ValueError(f"Upstream source mismatch in {name}")
        if fetch and not path.exists():
            with path.open("xb") as f:
                f.write(data)

def oc_people(detections,shape,age=9):
    check_source()
    if str(BASE) not in sys.path:
        sys.path.insert(0,str(BASE))
    upstream=importlib.import_module(SOURCE.name+".ocsort")
    # OC-SORT tests strictly greater than threshold. Match the inclusive local cut.
    tracker=upstream.OCSort(det_thresh=np.nextafter(.39,0.),min_hits=0,
                             max_age=age,use_byte=True)
    output=[]
    for frame in detections:
        arr=np.array([r[1:6] for r in consolidate(frame) if r[0]==0],dtype=float).reshape(-1,5)
        obs=tracker.update(arr,shape[::-1],shape[::-1])
        output.append([[int(k),0,float(x),float(y),float(u-x),float(v-y)] for x,y,u,v,k in obs])
    return output

if __name__=="__main__":
    check_source(fetch=True)
    print(REV)

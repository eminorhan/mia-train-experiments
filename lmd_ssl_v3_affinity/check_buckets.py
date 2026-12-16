"""lmd_ssl_v3_affinity: read the metadata of every image and label that a run config reads from a bucket.

submit.sh runs this at the start of every job, with the miao the run imports. A node that cannot reach a bucket
then fails at once, naming the array, instead of stalling in the data loader.

    python check_buckets.py <run config .toml>
"""

import sys
import tomllib

import yaml
from miao.formats import read_metadata
from miao.store import is_url

with open(sys.argv[1], "rb") as f:
    run = tomllib.load(f)
seen = set()
for path in sorted({run[s]["config_path"] for s in ("data", "val_data") if "config_path" in run.get(s, {})}):
    with open(path) as f:
        volumes = yaml.safe_load(f)["volumes"]
    for v in volumes:
        if not is_url(v["path"]):
            continue
        for key in (v["image_key"], v.get("label_key")):
            if key is None or (v["path"], key) in seen:
                continue
            seen.add((v["path"], key))
            meta = read_metadata(v["path"], key, v["format"])
            print(f"[buckets] {v['path']}/{key} reached, {len(meta.scales)} levels", flush=True)
print(f"[buckets] {len(seen)} bucket array(s) in {sys.argv[1]}", flush=True)

"""lmd_ssl_v3_cellmap: the data configs, from mia-evals' task `cellmap_organelle_semantic_v2` and the
lmd_ssl_v3 corpus.

Run it in a bsub job: it reads every fit crop's labels and opens every store through miao and mia-train.

    cd ~/projects/mia-train-experiments && bsub -P miaai -n 4 -W 1:00 \
        -o /nrs/scicompsoft/orhane/mia-train-experiments/lmd_ssl_v3_cellmap/jobs/make_data_configs_%J.log \
        bash lmd_ssl_v3_cellmap/make_data_configs.sh [task] [--no-window]

Writes, in data_configs/:

  train_native.yaml    the task's fit crops at each dataset's native voxel size, without bounding boxes and with
                       labels outside each crop filled with -1 (ignored), minus the crops miao cannot centre a
                       256^3 window on. A crop's `weight` follows what its labels hold (weight_of).
  predict_native.yaml  the task's test crops, each widened by half a window of context and shifted inward at the
                       image faces, so the prediction lattice covers every crop voxel. No label_key: the scorer
                       reads the truth from the store.

With `cellmap_organelle_semantic_v1` as `task` (lmd_ssl_v2_cellmap's task) it writes train_native_task_v1.yaml
and predict_native_task_v1.yaml instead: that experiment's volumes, boxes and weights, so that an lmd_ssl_v3
encoder fine-tuned on them compares with that experiment's rows. `cellmap_organelle_semantic_fewshot_v1`, its
few-shot companion, gives the `_task_fewshot_v1` files the same way.

`WINDOW=384` in the environment writes the same two files for 384^3 training and prediction windows, under names
ending in `_p384` (train_native_p384.yaml, predict_native_p384.yaml): for a fine-tune on the input size of a
384^3 pretraining run. miao then refuses the fit crops it cannot centre a 384^3 window on, and the prediction boxes
grow to the crop plus 192 voxels each side. The comparison with lmd_ssl_v2_cellmap is skipped (256^3 only).

`LABEL_GRID=1` in the environment writes the two files with every crop whose labels are finer than its raw read
at the label array's voxel size, under names ending in `_labelgrid`: miao upsamples the raw and reads the labels at
their finest level, so a model trains and predicts on the label grid. The crops are those of the raw-grid files;
a prediction box is still the crop plus half a window, now half as many raw voxels.

`--no-window` writes the same files with no intensity window on the 8-bit stores, under names ending in
`_nowindow`: for an lmd_ssl_v2 encoder, which pretrained on its 8-bit CellMap volumes as values / 255. A 16-bit
store keeps its window, since it cannot be read without one (seven fit-only datasets of version 2).

Every volume carries the intensity window lmd_ssl_v3 pretrained its tissue with (WINDOWS_FROM). Version 2's
data configs in mia-evals hold the same window, and the script stops if the two differ; version 1's hold none.
It ends by comparing its crops with lmd_ssl_v2_cellmap's native configs (for version 1 the two must hold the
same volumes, boxes and weights), reading one tile of every test crop, and drawing one training window from
each dataset.
"""

from __future__ import annotations

import csv
import hashlib
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.name
OUT = HERE / "data_configs"
MIA_EVALS = Path("/groups/scicompsoft/home/orhane/projects/mia-evals")
TASK = "cellmap_organelle_semantic_v2"
PREVIOUS_TASK = "cellmap_organelle_semantic_v1"      # lmd_ssl_v2_cellmap's task
FEWSHOT_TASK = "cellmap_organelle_semantic_fewshot_v1"   # and its few-shot companion
SUFFIX = {TASK: "", PREVIOUS_TASK: "_task_v1", FEWSHOT_TASK: "_task_fewshot_v1"}   # of a task's files
# lmd_ssl_v2_cellmap's tasks, with the word its native configs carry for each: data/<part>_<word>_native.yaml
V2_SIZE = {PREVIOUS_TASK: "large", FEWSHOT_TASK: "fewshot"}
NO_WINDOW = "_nowindow"                              # added to the names of files written with --no-window
# The config arm 1a of lmd_ssl_v3 pretrained on; every arm's config is derived from it and shares its windows.
WINDOWS_FROM = HERE.parent / "lmd_ssl_v3" / "data_configs" / "ext_8nm_p256_swe0.4_min1e8_up8_census20261116.yaml"
V2_DATA = HERE.parent / "lmd_ssl_v2_cellmap" / "data"
LMD = "/groups/miaai/miaai/lmd-v0.0.1/data/"
CELLMAP = Path("/nrs/cellmap/data")
# CellMap's class table: the copy every lmd store of the first 22 datasets carries (the newer stores carry none).
CLASSES_CSV = Path(LMD) / "em-mouse-CellMap-jrc-mus-liver/crop-001_fullvol_tissuecrop.zarr/classes.csv"
CLASSES_SHA256 = "61fea48f0278f95281b752855b46d69ec367b1c367df24d979e0c16608c01958"
# The training and prediction window in voxels. 256 unless WINDOW is set in the environment: WINDOW=384 writes
# the same two files for 384^3 inputs, under names ending in _p384.
WINDOW = int(os.environ.get("WINDOW", "256"))
SIZE = "" if WINDOW == 256 else f"_p{WINDOW}"
# LABEL_GRID=1 asks miao for each crop at its label array's voxel size where that is finer than the raw's: the raw
# is upsampled and the model predicts on the label grid. Files end in _labelgrid.
LABEL_GRID = os.environ.get("LABEL_GRID", "") == "1"
GRID = "_labelgrid" if LABEL_GRID else ""
AT_LABEL_GRID: dict[str, list[float]] = {}           # entry name -> the label voxel size it is read at (zyx)
PARTIAL_WEIGHT = 0.25

sys.path.insert(0, str(MIA_EVALS / "src"))
from truth.cellmap_v2 import REANNOTATED, TESTED  # noqa: E402  the task's own lists


def git_commit(repo: Path) -> str:
    out = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(repo), "status", "--short", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    return out.stdout.strip() + (" (dirty)" if dirty else "")


# A fit entry's name: a CellMap crop (`<dataset>_crop<N>`), or a label layer of an annotation crop that is not one
# (`<dataset>_mito<N>` / `_nucleus<N>`, plus `_chromatin` for the crop's second layer; mia-evals' builder, `LAYERS`).
NAME = re.compile(r"(?P<dataset>.+)_(?P<crop>crop\d+|mito\d+|nucleus\d+)(?P<layer>_chromatin)?")


def parts_of(name: str) -> re.Match:
    match = NAME.fullmatch(name)
    assert match, f"{name}: neither a CellMap crop nor a label layer of an annotation crop"
    return match


def dataset_of(name: str) -> str:
    return parts_of(name)["dataset"]


def is_layer(name: str) -> bool:
    return not parts_of(name)["crop"].startswith("crop")


def crop_of(name: str) -> int:
    return int(parts_of(name)["crop"][len("crop"):])


# ----------------------------------------------------------------------------------------------------- labels

def read_classes() -> tuple[dict[str, int], set[int]]:
    """CellMap's ids by name, and the composite ones (whole organelles: sets of part-level ids)."""
    text = CLASSES_CSV.read_bytes()
    assert hashlib.sha256(text).hexdigest() == CLASSES_SHA256, "classes.csv is not the one the task was built from"
    rows = list(csv.reader(text.decode().splitlines()))
    return {name: int(cid) for name, cid, _ in rows}, {int(cid) for _, cid, members in rows if members}


def describe(volume: dict, ids: dict[str, int], composites: set[int], task: str = TASK) -> dict:
    """What a fit crop's labels hold: its kind, and from it the weight training draws it with."""
    import zarr

    counts = np.bincount(np.asarray(zarr.open_array(f"{volume['path']}/{volume['label_key']}/s0", mode="r")[:]).ravel(),
                         minlength=256)
    present = {int(i) for i in np.flatnonzero(counts) if i}
    parts = sum(int(counts[i]) for i in present if i not in composites)
    if is_layer(volume["name"]):     # not a CellMap crop: one layer of an annotation crop, the rest unannotated
        return {"kind": "label layer", "weight": PARTIAL_WEIGHT}
    dataset, crop = dataset_of(volume["name"]), crop_of(volume["name"])
    source = sorted(CELLMAP.glob(f"{dataset}/{dataset}.zarr/recon-*/labels/groundtruth/crop{crop}"))
    assert len(source) == 1, volume["name"]
    complete = set(TESTED) <= set(os.listdir(source[0]))
    if complete:
        kind = "fully annotated" if parts else "fully annotated, whole organelles only"
    elif present <= {ids["ecs"], ids["cell"], ids["bm"]}:
        kind = "cell outline"
    elif not parts:
        kind = "whole organelles"
    elif parts >= counts.sum() / 2:
        kind = "dense, not all 48 classes"
    else:
        kind = "single structure"
    if task in V2_SIZE:            # lmd_ssl_v2_cellmap's rule: only a crop without a part-level voxel weighs less
        return {"kind": kind, "weight": 1.0 if parts else PARTIAL_WEIGHT}
    return {"kind": kind, "weight": 1.0 if kind in ("fully annotated", "dense, not all 48 classes") else PARTIAL_WEIGHT}


def region_shares(names: list[str]) -> dict[str, int]:
    """Crop name -> how many annotations of its re-annotated region the list holds (they share one weight)."""
    shares = {}
    for dataset, crops in REANNOTATED:
        held = [f"{dataset}_crop{n}" for n in crops if f"{dataset}_crop{n}" in names]
        shares.update({name: len(held) for name in held})
    return shares


def layer_shares(names: list[str]) -> dict[str, int]:
    """Label-layer name -> how many layers of its annotation crop the list holds (they share the crop's weight)."""
    crop = {name: (dataset_of(name), parts_of(name)["crop"]) for name in names if is_layer(name)}
    held = Counter(crop.values())
    return {name: held[key] for name, key in crop.items()}


# ----------------------------------------------------------------------------------------------------- windows

class Windows:
    """The window lmd_ssl_v3 pretrained a crop's tissue with: the full volume's where the corpus holds the
    dataset's full volume, else the lmd store's the corpus holds. A crop read from CellMap's own tree takes the
    window of the corpus entry that holds the same array (the full volume, or the dataset's one lmd store, a
    cut-out of it): probes/labeled_crops_20261129/raw_equal.txt and prelim_v2_*.log on /nrs show equal values."""

    def __init__(self) -> None:
        self.stores: dict[str, tuple] = {}
        self.by_dataset: dict[str, set] = defaultdict(set)
        full: dict[str, set] = defaultdict(set)
        for v in yaml.safe_load(open(WINDOWS_FROM))["volumes"]:
            window = (v["normalize_min"], v["normalize_max"])
            match = re.search(r"/nrs/cellmap/data/([^/]+)/", v["path"])
            if match:
                full[match.group(1)].add(window)     # one entry per tissue box, all with the volume's window
            else:
                self.stores[v["path"]] = window
                folder = re.search(r"-CellMap-([^/]+)/", v["path"])
                if folder:
                    self.by_dataset[folder.group(1)].add(window)
        assert all(len(w) == 1 for w in full.values()), "a full volume's boxes disagree about its window"
        self.full = {dataset: next(iter(w)) for dataset, w in full.items()}
        self.used: Counter = Counter()

    def of(self, volume: dict) -> tuple:
        dataset = dataset_of(volume["name"])
        if dataset in self.full:
            assert volume["path"] not in self.stores, f"{volume['name']}: the corpus holds its tissue twice"
            self.used["full volume"] += 1
            window = self.full[dataset]
        elif volume["path"] in self.stores:
            self.used["lmd store"] += 1
            window = self.stores[volume["path"]]
        else:
            held = self.by_dataset[dataset.replace("_", "-")]
            assert len(held) == 1, f"{volume['name']}: {len(held)} corpus windows for {dataset}"
            self.used["lmd store of the dataset"] += 1
            window = next(iter(held))
        if "normalize_min" in volume:      # version 1's task configs hold no window
            task = (volume["normalize_min"], volume["normalize_max"])
            assert window == task, f"{volume['name']}: pretrained with {window}, the task's config holds {task}"
        return window


# ----------------------------------------------------------------------------------------------------- miao

def miao_config(volumes: list[dict], output_axes: str, window: int = WINDOW):
    from miao.config import MiaoConfig

    return MiaoConfig(volumes=volumes, resolutions=[[8.0, 8.0, 8.0]], output_axes=output_axes,
                      patch_size=[window] * 3)


def resolved(volume: dict, output_axes: str, window: int = WINDOW):
    """miao's resolved entry for one volume (its levels, read shapes, offsets), or the error refusing it."""
    from miao.dataset import VolumeDataset

    try:
        return VolumeDataset(miao_config([volume], output_axes, window))._volumes[0]
    except ValueError as error:
        return str(error).splitlines()[0]


def xyz(values: list) -> list:
    """A zyx triple (mia-evals' task YAMLs) in the training YAML's xyz order."""
    return list(reversed(values))


def label_voxel(name: str, info) -> list[float] | None:
    """The label array's finest voxel size (zyx) where it is finer than the raw's on every axis, else None.
    `info` is the volume resolved with its label_key."""
    assert info.img_spatial_axes == "zyx" and info.lbl_spatial_axes == "zyx", name
    raw = np.asarray(info.img_level_voxels[0], float)
    levels = info.lbl_level_voxels
    finest = np.asarray(levels[min(levels, key=lambda lvl: float(np.prod(levels[lvl])))], float)
    return [float(v) for v in finest] if np.all(finest < raw - 1e-9) else None


def at_label_grid(name: str, entry: dict, fine: list[float], output_axes: str):
    """Resolve `entry` at the label voxel size `fine`: miao must read the raw's level 0 (and upsample it) and, with
    a label_key, the label level that has exactly that voxel size."""
    info = resolved(entry, output_axes)
    assert not isinstance(info, str), f"{name} at its label grid: {info}"
    assert info.scales.chosen_levels[0] == 0, f"{name}: image level {info.scales.chosen_levels[0]} at the label grid"
    if info.scales.label_chosen_levels is not None:
        level = info.scales.label_chosen_levels[0]
        assert np.allclose(info.lbl_level_voxels[level], fine), f"{name}: label level {level} is not the finest"
    AT_LABEL_GRID[name] = fine
    return info


# ----------------------------------------------------------------------------------------------------- training

def eight_bit(info) -> bool:
    """Whether a resolved volume's image is 8-bit. Without a window miao divides by the type's largest value,
    which suits such a store (values / 255) and no other."""
    return np.dtype(info.image_meta.scales[0].dtype) == np.uint8


def training_volumes(fit: list[dict], described: dict[str, dict], windows: Windows, no_window: bool = False
                     ) -> tuple[list[dict], list[str]]:
    """`no_window` leaves the window off the 8-bit stores; a store of another type keeps its window."""
    volumes, refused, plain = [], [], set()
    for v in fit:
        entry = {"name": v["name"], "path": v["path"], "image_key": v["image_key"], "label_key": v["label_key"],
                 "format": v["format"], "label_fill": -1, "resolutions": [xyz(r) for r in v["resolutions"]]}
        info = resolved(entry, "lcxyz")
        if isinstance(info, str):
            refused.append(f"{v['name']}: {info}")
            continue
        level = info.scales.chosen_levels[0]     # the override must reach miao as the raw's own voxel size
        assert level == 0 and np.allclose(info.img_level_voxels[level], v["resolutions"][0]), v["name"]
        fine = label_voxel(v["name"], info) if LABEL_GRID else None
        if fine is not None:                     # same crops as at the raw grid: refusals were decided above
            entry["resolutions"] = [xyz(fine)]
            info = at_label_grid(v["name"], entry, fine, "lcxyz")
        volumes.append(entry)
        if no_window and eight_bit(info):
            plain.add(v["name"])
    shares = region_shares([v["name"] for v in volumes])
    layers = layer_shares([v["name"] for v in volumes])
    for entry in volumes:
        weight = described[entry["name"]]["weight"] / shares.get(entry["name"], 1) / layers.get(entry["name"], 1)
        if weight != 1.0:
            entry["weight"] = round(weight, 4)
        if entry["name"] not in plain:
            entry["normalize_min"], entry["normalize_max"] = windows.of(next(v for v in fit if v["name"] == entry["name"]))
    return volumes, refused


# ----------------------------------------------------------------------------------------------------- prediction

def prediction_box(crop: list[list[int]], info) -> list[list[int]]:
    """The level-0 box (storage order) predicting one test crop: the read level's voxels touching the crop plus half a
    window each side, a whole number of half-window steps long, shifted inward at the image's faces.

    In miao's frame level-0 voxel j is reference coordinate j and voxel i of the read level is `i * f - o`, `f` wide
    (`VolumeGrid._at_image_level` inverts the box conversion made here). At native resolution the read level is
    level 0, f = 1 and o = 0; the general form is lmd_ssl_v2_cellmap's, kept so the two generators stay one rule.
    """
    factor = np.asarray(info.scales.relative_scale_factors[0], float)
    offsets = info.scales.image_center_offsets
    offset = np.asarray(offsets[0], float) if offsets is not None else np.zeros(3)
    reads = np.asarray(info.scales.read_shapes[0], int)
    level = int(info.scales.chosen_levels[0])
    image = np.asarray(info.image_meta.scales[level].shape, int)[info.img_spatial_idx]
    box = []
    for (lo, hi), f, o, r, size in zip(crop, factor, offset, reads, image, strict=True):
        read = int(r + r % 2)                               # VolumeGrid's even read
        step = read // 2
        touch_lo = int(np.floor((lo - 0.5 + o) / f - 0.5 - 1e-9)) + 1
        touch_hi = int(np.ceil((hi - 0.5 + o) / f + 0.5 + 1e-9))
        first, last = 0, int(size)
        span = touch_hi - touch_lo
        n = read + int(np.ceil(span / step)) * step         # >= the crop plus half a window each side
        while n > last - first and n - step >= max(read, span):
            n -= step
        # A one-window lattice above level 0 needs one voxel of slack (miao compares the box with voxel centres
        # there); VolumeGrid leaves it past its tail.
        slack = 1 if n == read else 0
        if n + slack > last - first or n < span:
            raise SystemExit(f"no whole-step lattice of {read} fits the crop {lo}:{hi} in an image of {size}")
        start = min(max(touch_lo - (n - span) // 2, first), last - n - slack)
        box.append([int(np.floor((start - 0.5) * f + 0.5 - o + 1e-9)),
                    int(np.ceil((start + n + slack - 0.5) * f + 0.5 - o - 1e-9))])
    return box


def grid_of(entry: dict):
    from prediction.grid import VolumeGrid

    return VolumeGrid(miao_config([entry], "lczyx"), entry["name"], [WINDOW] * 3, cover_box=True)


def check_coverage(entry: dict, crop: list[list[int]]) -> str:
    """Build the real prediction lattice and confirm it covers the crop; one line for the log."""
    grid = grid_of(entry)
    covered = []
    for (a, b), f, o in zip(grid.native_box(), grid.level_factor, grid.level_offset, strict=True):
        covered.append([a * f - o - f / 2, b * f - o - f / 2])   # reference coordinates
    inside = all(c0 <= lo - 0.5 + 1e-6 and hi - 0.5 <= c1 + 1e-6
                 for (lo, hi), (c0, c1) in zip(crop, covered, strict=True))
    assert inside, f"{entry['name']}: lattice {grid.native_box()} at level {grid.image_level} misses crop {crop}"
    assert grid.image_level == 0, f"{entry['name']}: read at level {grid.image_level}, not at its native voxel size"
    return (f"read {grid.read}, voxel {[round(v, 3) for v in grid.effective_voxel]} nm, "
            f"{len(grid.tiles)} tiles, flush {grid.covers_full_box}")


def prediction_volumes(test: list[dict], windows: Windows, no_window: bool = False) -> list[dict]:
    volumes = []
    for v in test:
        entry = {"name": v["name"], "path": v["path"], "image_key": v["image_key"], "format": v["format"],
                 "resolutions": v["resolutions"]}
        info = resolved(entry, "lczyx")
        assert not isinstance(info, str), f"{v['name']}: {info}"
        assert info.img_spatial_axes == "zyx", v["name"]
        if LABEL_GRID:      # the written entry has no label_key: resolve one that has it, for its label levels
            # only (an 8-voxel window: a full window need not fit inside a test crop's labels)
            labelled = resolved({**entry, "label_key": v["label_key"]}, "lczyx", window=8)
            assert not isinstance(labelled, str), f"{v['name']}: {labelled}"
            fine = label_voxel(v["name"], labelled)
            if fine is not None:
                entry["resolutions"] = [fine]
                info = at_label_grid(v["name"], entry, fine, "lczyx")
        entry["bounding_box"] = prediction_box(v["bounding_box"], info)
        if not (no_window and eight_bit(info)):
            entry["normalize_min"], entry["normalize_max"] = windows.of(v)
        print(f"   {v['name']}: crop {v['bounding_box']} -> box {entry['bounding_box']}; "
              f"{check_coverage(entry, v['bounding_box'])}")
        volumes.append(entry)
    return volumes


def grid_ratio(name: str, split: list[dict]) -> str:
    """Raw voxel over label voxel of a label-grid entry, per axis (zyx), e.g. '2x2x2'."""
    raw = next(v for v in split if v["name"] == name)["resolutions"][0]
    return "x".join(f"{r / f:g}" for r, f in zip(raw, AT_LABEL_GRID[name], strict=True))


def blockiness(label: np.ndarray) -> float:
    """The largest share, over the eight 2-voxel alignments, of 2^3 blocks that hold one value: 1.0 for labels
    repeated from a grid twice as coarse, lower for labels painted at this grid."""
    vol = np.asarray(label).reshape(label.shape[-3:])
    best = 0.0
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                part = vol[dz:, dy:, dx:]
                n = [side // 2 * 2 for side in part.shape]
                blocks = part[:n[0], :n[1], :n[2]].reshape(n[0] // 2, 2, n[1] // 2, 2, n[2] // 2, 2)
                best = max(best, float((blocks.max(axis=(1, 3, 5)) == blocks.min(axis=(1, 3, 5))).mean()))
    return best


# ----------------------------------------------------------------------------------------------------- writing

class _Dumper(yaml.SafeDumper):
    """mia-evals' layout: one block per volume, boxes and voxel sizes inline."""


def _sequence(dumper: yaml.SafeDumper, data: list) -> yaml.Node:
    inline = all(not isinstance(x, dict) for x in data)
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=inline)


_Dumper.add_representer(list, _sequence)


def write_yaml(path: Path, header: str, output_axes: str, volumes: list[dict]) -> None:
    body = yaml.dump({"resolutions": [[8.0, 8.0, 8.0]], "output_axes": output_axes,
                      "patch_size": [WINDOW] * 3, "volumes": volumes},
                     Dumper=_Dumper, sort_keys=False, width=120, default_flow_style=False)
    path.write_text("".join(f"# {line}\n".replace("# \n", "#\n") for line in header.strip().splitlines()) + body)


# ----------------------------------------------------------------------------------------------------- checks

def compare_with_v2(part: str, volumes: list[dict], same: bool = False, size: str = "large") -> None:
    """The crops this config shares with lmd_ssl_v2_cellmap's native config of the same split must be the same
    volumes there: same store, keys, voxel size and box. The format key, the windows and the weights may differ.
    With `same` (version 1 of the task) the two configs must also hold the same crops at the same weights."""
    old = {v["name"]: v for v in yaml.safe_load(open(V2_DATA / f"{part}_{size}_native.yaml"))["volumes"]}
    new = {v["name"]: v for v in volumes}

    def core(v: dict) -> dict:
        v = {k: x for k, x in v.items() if k not in ("normalize_min", "normalize_max", "weight")}
        v["format"] = v.pop("zarr_version", v.get("format"))
        return v

    shared = sorted(old.keys() & new.keys())
    differing = [n for n in shared if core(old[n]) != core(new[n])]
    reweighted = [f"{n} {old[n].get('weight', 1.0)} -> {new[n].get('weight', 1.0)}" for n in shared
                  if old[n].get("weight", 1.0) != new[n].get("weight", 1.0)]
    print(f"[v2] {part}: {len(new)} volumes here, {len(old)} in lmd_ssl_v2_cellmap; {len(new) - len(shared)} only "
          f"here, only there {sorted(old.keys() - new.keys())}; of the {len(shared)} shared, "
          f"{len(shared) - len(differing)} are the same volume and box, {len(differing)} differ {differing}; "
          f"weights changed for {len(reweighted)}: {reweighted}")
    assert not differing and not old.keys() - new.keys(), f"{part}: lmd_ssl_v2_cellmap's volumes changed"
    assert not same or (old.keys() == new.keys() and not reweighted), f"{part}: not lmd_ssl_v2_cellmap's config"


def intensity_check(volumes: list[dict]) -> None:
    """One tile per test crop as prediction feeds it: where the window puts the values."""
    by_dataset = defaultdict(list)
    for entry in volumes:
        grid = grid_of(entry)
        tile = grid.read_image(grid.image_handle(), grid.tiles[len(grid.tiles) // 2][0])
        by_dataset[dataset_of(entry["name"])].append(
            (float(tile.mean()), float(tile.std()), float(((tile <= 0) | (tile >= 1)).mean()),
             entry.get("normalize_min", 0), entry.get("normalize_max", 255)))    # no window: 8-bit / 255
    print(f"\n== one {WINDOW}^3 tile per test crop, normalized as prediction feeds it")
    print(f"   {'dataset':30s} crops  window        mean   std    clipped   std at value/255")
    for dataset, rows in sorted(by_dataset.items()):
        mean, std, clipped, lo, hi = (np.mean([r[i] for r in rows]) for i in range(5))
        print(f"   {dataset:30s} {len(rows):5d}  [{lo:3.0f}, {hi:3.0f}]   {mean:.3f}  {std:.3f}  {clipped:7.2%}   "
              f"{std * (hi - lo) / 255:.3f}")


def sample_check(volumes: list[dict], described: dict[str, dict]) -> None:
    """One training window per dataset and store, drawn by miao from the written entry: the image through its
    window, the labels through label_fill. Shows the 16-bit stores and the crops read from CellMap's tree."""
    from miao.dataset import VolumeDataset

    seen, rows = set(), []
    for entry in volumes:
        key = (dataset_of(entry["name"]), entry["path"], described[entry["name"]]["kind"])
        if key in seen:
            continue
        seen.add(key)
        np.random.seed(0)
        sample = VolumeDataset(miao_config([entry], "lcxyz"))[0]
        image, label = np.asarray(sample["img"], dtype=np.float32), np.asarray(sample["label"])
        assert image.shape[-3:] == (WINDOW,) * 3 and label.shape[-3:] == (WINDOW,) * 3, entry["name"]
        inside = label >= 0
        rows.append((entry["name"], described[entry["name"]]["kind"], "lmd" if entry["path"].startswith(LMD) else "CellMap",
                     entry.get("normalize_min", 0), entry.get("normalize_max", 255), float(image.min()), float(image.max()),
                     float(image.mean()), float(image.std()), float(inside.mean()), float((label > 0).mean()),
                     sorted(int(i) for i in np.unique(label[inside]))[:12], blockiness(label),
                     entry["name"] in AT_LABEL_GRID))
    print(f"\n== one training window per dataset, store and kind of crop ({len(rows)}), as miao delivers it")
    print(f"   {'crop':48s} {'kind':38s} read from  window            image min / max / mean / std     "
          f"in crop  labelled  uniform 2^3 blocks  ids (first 12)")
    for name, kind, where, lo, hi, vmin, vmax, mean, std, inside, labelled, ids, blocks, fine in rows:
        print(f"   {name:48s} {kind:38s} {where:8s}  [{lo:6.0f}, {hi:6.0f}]  {vmin:.3f} / {vmax:.3f} / {mean:.3f} / "
              f"{std:.3f}   {inside:6.1%}  {labelled:7.1%}  {blocks:8.4f}{' fine' if fine else '     '}     {ids}")
        assert 0.0 <= vmin and vmax <= 1.0 and std > 0, f"{name}: image outside [0, 1] or flat"
        # A label-grid window with more than one id must not be a coarser labelling repeated 2x.
        assert not (fine and len(ids) > 1 and blocks >= 1.0), f"{name}: labels at the label grid are 2^3 blocks"


def load_written(path: Path, expected: int) -> None:
    """The written file through the calls mia-train's `miao_volumes` dataset makes, as one config."""
    from miao.config import load_config
    from miao.dataset import VolumeDataset

    volumes = VolumeDataset(load_config(path))._volumes
    assert len(volumes) == expected, f"{path.name}: miao holds {len(volumes)} volumes of {expected}"
    print(f"[make_data_configs] {path.name} loads as one miao config: {len(volumes)} volumes, every one with a "
          f"window: {all(v.config.normalize_min is not None for v in volumes)}")


def main() -> None:
    import miao
    import prediction.grid

    # Python skips a missing PYTHONPATH entry without a word: make sure the pinned copies are the ones imported.
    assert miao.__file__.startswith(os.environ["MIAO_SRC"]), miao.__file__
    assert prediction.grid.__file__.startswith(os.environ["MIA_TRAIN"]), prediction.grid.__file__
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = set(sys.argv[1:]) - set(names)
    assert flags <= {"--no-window"} and len(names) <= 1, f"usage: make_data_configs.py [task] [--no-window], got {sys.argv[1:]}"
    task = names[0] if names else TASK
    assert task in SUFFIX, f"{task}: not one of {sorted(SUFFIX)}"
    previous = task in V2_SIZE
    # --no-window: the files for an lmd_ssl_v2 encoder, which pretrained on 8-bit volumes without a window.
    no_window = "--no-window" in flags
    suffix = SUFFIX[task] + SIZE + GRID + (NO_WINDOW if no_window else "")
    train_file, predict_file = (OUT / f"{part}_native{suffix}.yaml" for part in ("train", "predict"))
    evals_commit = git_commit(MIA_EVALS)
    print(f"[make_data_configs] miao {miao.__file__}\n"
          f"[make_data_configs] mia-train {prediction.grid.__file__}\n"
          f"[make_data_configs] mia-evals {evals_commit}, task {task}; "
          f"windows from {WINDOWS_FROM.name}" + (", none on 8-bit stores" if no_window else ""))
    split = {part: yaml.safe_load(open(MIA_EVALS / "configs" / task / "data" / f"{part}.yaml"))["volumes"]
             for part in ("fit", "test")}
    ids, composites = read_classes()
    fit = split["fit"]
    described = {v["name"]: describe(v, ids, composites, task) for v in fit}

    today = date.today().isoformat()
    OUT.mkdir(exist_ok=True)
    windows = Windows()
    volumes, refused = training_volumes(fit, described, windows, no_window)
    total = sum(v.get("weight", 1.0) for v in volumes)
    used = dict(windows.used)
    print(f"\n== train: {len(volumes)} of {len(fit)} fit entries; refused {len(refused)}; windows {used}")
    for line in refused:
        print(f"   refused {line}")
    print(f"   {'kind':40s} crops  read from CellMap  weight of one   share of draws")
    kinds = Counter(described[v["name"]]["kind"] for v in volumes)
    for kind, count in kinds.most_common():
        own = [v for v in volumes if described[v["name"]]["kind"] == kind]
        weights = sorted({v.get("weight", 1.0) for v in own})
        print(f"   {kind:40s} {count:5d}  {sum(not v['path'].startswith(LMD) for v in own):17d}  "
              f"{' / '.join(f'{w:g}' for w in weights):>13s}   {sum(v.get('weight', 1.0) for v in own) / total:6.1%}")
    shared = [v for v in volumes if v["name"] in region_shares([x["name"] for x in volumes])]
    partial = [v for v in volumes if described[v["name"]]["weight"] != 1.0]
    layered = layer_shares([v["name"] for v in volumes])
    paired = [name for name, count in layered.items() if count > 1]
    size = V2_SIZE.get(task, "large")     # which of lmd_ssl_v2_cellmap's native configs these are compared with
    # The last lines of a previous task's two headers: how the volumes' intensities are read.
    unwindowed = ("No normalize_min / normalize_max: miao divides the 8-bit values by 255. lmd_ssl_v2_cellmap read these\n"
                  "volumes that way, and lmd_ssl_v2 pretrained on these datasets that way.")
    changes = "miao 0.5.0's `format` key" + ("" if no_window else " and an intensity window on every volume")
    header = f"""
{EXPERIMENT} training crops: {TASK}'s fit entries at each dataset's native voxel size ({len(volumes)} of {len(fit)}).
Generated by make_data_configs.py on {today} from mia-evals {evals_commit} configs/{TASK}/data/fit.yaml;
edit the generator, not this file.
No bounding boxes: each window is centred on a crop and labels outside it are -1 (label_fill), which
semantic_seg ignores. Refused by miao (no centred {WINDOW}^3 window inside the image): {len(refused)}.
weight: a crop with dense part-level labels (fully annotated, or part-level classes on at least half of
its voxels) weighs 1; a crop that paints only whole organelles, only the cell outline or a single structure
weighs {PARTIAL_WEIGHT}, and so does an annotation crop that enters as label layers ({len(partial)} entries in all,
{sum(v.get('weight', 1.0) for v in partial) / total:.1%} of the draws). The {len(shared)} annotations of the six re-annotated regions share one crop's weight
per region, and the two label layers of one annotation crop share its weight ({len(paired)} of the {len(layered)} layer entries).
normalize_min / normalize_max: the window lmd_ssl_v3 pretrained that tissue with, from
lmd_ssl_v3/data_configs/{WINDOWS_FROM.name}: the full
volume's where the corpus holds that ({used.get('full volume', 0)} crops), else the lmd store's
({used.get('lmd store', 0) + used.get('lmd store of the dataset', 0)})."""
    kept = sum("normalize_min" in v for v in volumes)      # with --no-window: the volumes of 16-bit stores
    if no_window and not previous:
        header = header[:header.index("normalize_min / normalize_max:")] + (
            f"No normalize_min / normalize_max on the {len(volumes) - kept} volumes of 8-bit stores: miao divides their values by\n"
            f"255, as lmd_ssl_v2 pretrained on its 8-bit CellMap volumes. The {kept} volumes of 16-bit stores keep the\n"
            f"window of train_native.yaml: such a store cannot be read without one.")
    if previous:
        header = f"""
{EXPERIMENT} training crops on a task of lmd_ssl_v2_cellmap: {task}'s fit crops at each dataset's native voxel size ({len(volumes)} of {len(fit)}).
Generated by make_data_configs.py on {today} from mia-evals {evals_commit} configs/{task}/data/fit.yaml;
edit the generator, not this file.
The volumes and weights of lmd_ssl_v2_cellmap/data/train_{size}_native.yaml (the generator stops if they
differ), with {changes}.
No bounding boxes: each window is centred on a crop and labels outside it are -1 (label_fill), which
semantic_seg ignores. Refused by miao (no centred {WINDOW}^3 window inside the image): {len(refused)}.
weight: a crop without a part-level voxel (whole-organelle ids only) weighs {PARTIAL_WEIGHT} ({len(partial)} crops,
{sum(v.get('weight', 1.0) for v in partial) / total:.1%} of the draws); every other crop weighs 1.
""" + (unwindowed if no_window else f"""normalize_min / normalize_max: the window lmd_ssl_v3 pretrained that tissue with, from
lmd_ssl_v3/data_configs/{WINDOWS_FROM.name}: the full
volume's where the corpus holds that ({used.get('full volume', 0)} crops), else the lmd store's
({used.get('lmd store', 0) + used.get('lmd store of the dataset', 0)}). lmd_ssl_v2_cellmap read these volumes without a window (8-bit values / 255).""")
    fine = [v["name"] for v in volumes if v["name"] in AT_LABEL_GRID]
    if LABEL_GRID:
        print(f"   label grid: {len(fine)} of {len(volumes)} entries are read at their label voxel size; ratios "
              f"{dict(Counter(grid_ratio(n, fit) for n in fine))}")
        header += f"""
Label grid: {len(fine)} of the {len(volumes)} entries ask for their label array's voxel size, finer than the raw's: miao
upsamples the raw and reads the labels at their finest level. The others keep the raw's voxel size."""
    write_yaml(train_file, header, "lcxyz", volumes)
    if WINDOW == 256 and not LABEL_GRID:   # lmd_ssl_v2_cellmap's configs are 256^3 windows on the raw grid
        compare_with_v2("train", volumes, previous, size)
    else:
        print(f"[v2] train: not compared with lmd_ssl_v2_cellmap (its configs are 256^3 windows on the raw grid)")

    windows.used.clear()
    test = split["test"]
    print(f"\n== predict: {len(test)} test crops")
    pred = prediction_volumes(test, windows, no_window)
    used = dict(windows.used)
    print(f"   windows {used}")
    header = f"""
{EXPERIMENT} prediction crops: {TASK}'s {len(pred)} test crops at each dataset's native voxel size.
Generated by make_data_configs.py on {today} from mia-evals {evals_commit} configs/{TASK}/data/test.yaml;
edit the generator, not this file.
Each bounding_box (zyx, level-0 voxels) is the crop plus half a window of context, shifted inward at the
image faces, so the lattice covers every crop voxel. No label_key: predict with --no-truth; the scorer reads
the store's labels.
normalize_min / normalize_max: as in train_native.yaml (the full volume's window for
{used.get('full volume', 0)} crops, the lmd store's for {used.get('lmd store', 0) + used.get('lmd store of the dataset', 0)})."""
    kept = sum("normalize_min" in v for v in pred)
    if no_window and not previous:
        header = header[:header.index("normalize_min / normalize_max:")] + (
            f"No normalize_min / normalize_max on the {len(pred) - kept} crops of 8-bit stores, as in {train_file.name}"
            + (f"; the {kept} crops of 16-bit stores keep their window." if kept else "."))
    if previous:
        header = f"""
{EXPERIMENT} prediction crops on a task of lmd_ssl_v2_cellmap: {task}'s {len(pred)} test crops at each dataset's native voxel size.
Generated by make_data_configs.py on {today} from mia-evals {evals_commit} configs/{task}/data/test.yaml;
edit the generator, not this file.
The volumes and boxes of lmd_ssl_v2_cellmap/data/predict_{size}_native.yaml (the generator stops if they
differ), with {changes}.
Each bounding_box (zyx, level-0 voxels) is the crop plus half a window of context, shifted inward at the
image faces, so the lattice covers every crop voxel. No label_key: predict with --no-truth; the scorer reads
the store's labels.
""" + (unwindowed if no_window else f"""normalize_min / normalize_max: as in {train_file.name} (the full volume's window for
{used.get('full volume', 0)} crops, the lmd store's for {used.get('lmd store', 0) + used.get('lmd store of the dataset', 0)}).""")
    fine = [v["name"] for v in pred if v["name"] in AT_LABEL_GRID]
    if LABEL_GRID:
        print(f"   label grid: {len(fine)} of {len(pred)} crops are predicted at their label voxel size; ratios "
              f"{dict(Counter(grid_ratio(n, test) for n in fine))}")
        header += f"""
Label grid: {len(fine)} of the {len(pred)} crops are predicted at their label array's voxel size (the raw upsampled), so
the artifact is on the grid the scorer reads. A box holds half as many raw voxels of context per side there."""
    write_yaml(predict_file, header, "lczyx", pred)
    if WINDOW == 256 and not LABEL_GRID:   # a box is its crop plus half a window of raw voxels
        compare_with_v2("predict", pred, previous, size)
    else:
        print(f"[v2] predict: not compared with lmd_ssl_v2_cellmap (its boxes are 256^3 windows on the raw grid)")
    intensity_check(pred)
    sample_check(volumes, described)
    print()
    load_written(train_file, len(volumes))
    load_written(predict_file, len(pred))
    print(f"[make_data_configs] wrote {train_file} and {predict_file.name}")


if __name__ == "__main__":
    main()

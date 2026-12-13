"""lmd_ssl_v3_muvit2: the data configs. Each is the two-level version of a config another experiment already
runs on, so its volumes, boxes, intensity windows and weights are that experiment's.

    data_configs/pretrain_8nm_32nm_p64.yaml    lmd_ssl_v3 arm 1l's pretraining volumes, at 8 nm and 32 nm
    data_configs/cellmap_fit_native_p64.yaml   cellmap_organelle_semantic_v2's fit volumes, as lmd_ssl_v3_cellmap
                                               trains on them: each at its own voxel size and 4 times that
    data_configs/cellmap_test_native_p64.yaml  the task's 45 test crops, for prediction, read the same way

What two levels change. A sample is two windows of 64^3 voxels around one point, the second at 4 times the voxel
size of the first, so 4 times as wide. miao must find a place where both lie inside the volume, and inside an
entry's bounding box where it has one. Entries where it finds none are left out and named in the config's header.

  - Pretraining reads every entry at 8 nm and 32 nm, as arm 1l reads every entry at 8 nm. The wide window is
    2,048 nm, as wide as 1l's 256^3 window. A per-volume `resolutions` of the source is dropped. Datasets are
    also left out on purpose (`LEFT_OUT` below, each with its reason).
  - Fine-tuning and prediction read every volume at its own voxel size, as lmd_ssl_v3_cellmap does. The wide
    window is 256 of the volume's voxels, as wide as that experiment's 256^3 window. The model is not told a
    volume's voxel size, as lmd_ssl_v3_cellmap's models are not: its `voxel_sizes` stay 8 and 32 nm. What it
    needs is that the second level is 4 times as coarse as the first.

The README's "Entries left out" lists every exclusion, with its share of the draws.

A prediction box is the test crop with context around it: at least half a window on each side, and at least as
long as the wide window needs. A crop that cannot be predicted with 64^3 windows is written to a second file
with a smaller window.

Run it as a job, with make_data_configs.sh: it opens every store through miao and mia-train.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import subprocess
import sys
import textwrap
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import yaml
from miao.config import MiaoConfig
from miao.dataset import VolumeDataset

HERE = Path(__file__).resolve().parent
OUT = HERE / "data_configs"
MIA_EVALS = Path("/groups/scicompsoft/home/orhane/projects/mia-evals")
TASK = "cellmap_organelle_semantic_v2"
PRETRAIN_SOURCE = (HERE.parent / "lmd_ssl_v3" / "data_configs"
                   / "ext_no-flyliconn-dual_8nm_p256_swe0.4_min1e8_up8_census20261116_miao0.5.yaml")
FIT_SOURCE = HERE.parent / "lmd_ssl_v3_cellmap" / "data_configs" / "train_native.yaml"
TEST_SOURCE = MIA_EVALS / "configs" / TASK / "data" / "test.yaml"

LEVELS = [[8.0, 8.0, 8.0], [32.0, 32.0, 32.0]]      # nm; the model's `voxel_sizes`, and what pretraining reads
RATIO = 4                                            # the second level's voxel size over the first's
WINDOW = 64                                          # voxels per axis, on both levels
SMALLER_WINDOWS = (48, 40, 32)                       # for a test crop that cannot be predicted with WINDOW
assert all(coarse == RATIO * fine for fine, coarse in zip(*LEVELS, strict=True))

# Pretraining datasets left out on purpose -> why. Delete a line and rerun to bring its entries back.
_BLOCKS = "an N5 store with 1024^3 gzip blocks: one crop takes 6.2 s to read, the median volume 0.02 s"
LEFT_OUT = {
    "em-drosophila-flyem-cns-mito-gt-v6":
        "the stores give the 8 nm level the crop's position in the CNS volume and the coarser levels none, so "
        "miao finds no place for both windows. Reported to LMD's maintainer on 2026-12-13",
    "em-cuttlefish-reiser-mpi-s-dec-5a": _BLOCKS,
    "em-cuttlefish-reiser-mpi-s1a": _BLOCKS,
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def construct(volumes: list[dict], settings: dict):
    """The entries in miao, or None and the first line of miao's refusal."""
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return VolumeDataset(MiaoConfig(volumes=volumes, **settings)), ""
    except ValueError as error:                      # how miao refuses a window that does not fit
        return None, str(error).splitlines()[0]


def two_level(settings: dict, window: int = WINDOW) -> dict:
    """A source's own settings with the two levels and the window in place of its resolution and patch size."""
    return {**settings, "resolutions": LEVELS, "patch_size": [window] * 3}


def native_levels(volume: dict) -> list[list[float]]:
    """The voxel size a source entry is read at there, and RATIO times it: an entry's own two levels."""
    (fine,) = volume["resolutions"]
    return [[float(v) for v in fine], [RATIO * float(v) for v in fine]]


def dataset_of(name: str) -> str:
    """`em-fly-x/crop-001` -> `em-fly-x` (lmd), `jrc_hela-2_crop7` -> `jrc_hela-2` (CellMap)."""
    return name.split("/")[0].rsplit("_crop", 1)[0].rsplit("_mito", 1)[0].rsplit("_nucleus", 1)[0]


# ------------------------------------------------------------------------------------------------- writing

class _Dumper(yaml.SafeDumper):
    """One block per volume, boxes and voxel sizes inline."""


def _sequence(dumper: yaml.SafeDumper, data: list) -> yaml.Node:
    inline = all(not isinstance(x, dict) for x in data)
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=inline)


_Dumper.add_representer(list, _sequence)


def write_yaml(path: Path, header: str, settings: dict, volumes: list[dict]) -> None:
    body = yaml.dump({**settings, "volumes": volumes}, Dumper=_Dumper, sort_keys=False, width=120,
                     default_flow_style=False)
    path.write_text("".join(f"# {line}\n".replace("# \n", "#\n") for line in header.strip().splitlines()) + body)
    loaded = yaml.safe_load(path.read_text())
    whole, error = construct(loaded.pop("volumes"), loaded)
    assert whole is not None, f"{path.name} does not load: {error}"
    print(f"== wrote {path.name}: {len(volumes)} entries, loads in miao", flush=True)


def wrapped(counts: Counter, width: int = 108) -> str:
    """`3 name, 2 name, ...` on lines of about `width` characters, each indented for a header."""
    lines, line = [], ""
    for name, n in sorted(counts.items()):
        item = f"{n} {name}, "
        if line and len(line) + len(item) > width:
            lines.append(line.rstrip())
            line = ""
        line += item
    lines.append(line.rstrip().rstrip(","))
    return "\n".join("  " + text for text in lines)


# ------------------------------------------------------------------------------------------------- training

def training_config(source: Path, out: Path, title: str, left_out: dict[str, str] | None = None,
                    native: bool = False) -> None:
    """A source config's entries that can hold both windows, with the source's settings otherwise. Datasets
    named in `left_out` are left out first, whatever miao would say of them. With `native` every entry is read
    at the voxel size the source reads it at and RATIO times that; without, at LEVELS."""
    left_out = left_out or {}
    config = yaml.safe_load(source.read_text())
    volumes = config.pop("volumes")
    whole, error = construct(volumes, config)
    assert whole is not None, f"{source} does not load: {error}"
    share = {vi.config.name: float(p) for vi, p in zip(whole._volumes, whole._probabilities, strict=True)}

    settings = two_level(config)
    kept, excluded, lost, far_reads = [], [], [], 0
    for volume in volumes:
        if dataset_of(volume["name"]) in left_out:
            excluded.append(volume["name"])
            continue
        if native:
            entry = {key: native_levels(volume) if key == "resolutions" else value for key, value in volume.items()}
        else:
            entry = {key: value for key, value in volume.items() if key != "resolutions"}
        ds, error = construct([entry], settings)
        if ds is not None and not np.all(ds._volumes[0].max_center - ds._volumes[0].min_center > 0):
            ds, error = None, "admits a single patch centre"
        if ds is None:
            lost.append(volume["name"])
            continue
        kept.append(entry)
        far_reads += max(int(r) for r in ds._volumes[0].scales.read_shapes[-1]) > 2 * WINDOW
    unused = sorted(set(left_out) - {dataset_of(name) for name in excluded})
    assert not unused, f"LEFT_OUT names datasets that {source.name} does not hold: {unused}"

    def percent(names: list[str]) -> float:
        return 100 * sum(share[name] for name in names)

    on_purpose = ""
    if excluded:
        lines = []
        for dataset, n in sorted(Counter(dataset_of(name) for name in excluded).items()):
            held = percent([name for name in excluded if dataset_of(name) == dataset])
            lines += textwrap.wrap(f"{n} of {dataset} ({held:.2f}% of the source's draws): {left_out[dataset]}.",
                                   width=108, initial_indent="  ", subsequent_indent="    ")
        on_purpose = (f"Left out on purpose: {len(excluded)} entries, {percent(excluded):.2f}% of the source's draws "
                      "(README, \"Entries left out\").\n" + "\n".join(lines) + "\n")
    refused = f"miao finds a place for both windows in every {'other ' if excluded else ''}entry of the source."
    if lost:
        refused = (f"Left out because miao finds no place for both windows: {len(lost)} entries, "
                   f"{percent(lost):.2f}% of the source's draws\n(README, \"Entries left out\"). By dataset (entries):\n"
                   + wrapped(Counter(dataset_of(name) for name in lost)))
    if native:
        levels = (f"Every sample is two {WINDOW}^3 windows around one point: one at the voxel size the source reads "
                  f"the volume at,\none at {RATIO} times that (each volume's `resolutions`).")
    else:
        overrides = sum("resolutions" in volume for volume in volumes)
        levels = (f"Every sample is two {WINDOW}^3 windows around one point, at 8 nm and at 32 nm (`resolutions`): the "
                  f"{overrides}\nper-volume `resolutions` of the source are dropped.")
    header = f"""
{title}
Generated by make_data_configs.py on {date.today()} from
  {source}  sha256:{sha256(source)}
Edit the generator, not this file.

{levels}
The volumes, boxes, intensity windows and weights are the source's. {len(kept)} of its {len(volumes)} entries are here.
{on_purpose}{refused}
{far_reads} entries have no stored level near the second voxel size and read that window from a finer one.
"""
    write_yaml(out, header, settings, kept)
    print(f"   {len(kept)} of {len(volumes)} entries kept; left out on purpose {len(excluded)} "
          f"({percent(excluded):.3f}% of the source's draws); no place for both windows {len(lost)} "
          f"({percent(lost):.3f}%); {far_reads} read the second window from a finer level", flush=True)
    for dataset, n in sorted(Counter(dataset_of(name) for name in excluded + lost).items()):
        names = [name for name in excluded + lost if dataset_of(name) == dataset]
        print(f"      {n:3d}  {percent(names):6.3f}%  {dataset}"
              f"{'  (on purpose)' if dataset in left_out else ''}", flush=True)


# ------------------------------------------------------------------------------------------------- prediction

def prediction_box(crop: list[list[int]], info) -> list[list[int]]:
    """The level-0 box (storage order) one test crop is predicted in: lmd_ssl_v3_cellmap's rule, plus the room the
    coarsest level needs.

    In miao's frame level-0 voxel j is reference coordinate j and voxel i of a read level is `i * f - o`, `f` wide.
    The box is the first level's voxels touching the crop plus at least half a window each side, a whole number of
    half-window steps long, shifted inward at the image's faces. It is also no shorter than the wide window plus
    two of its voxels: miao keeps every level's read inside the box, with a voxel of slack on each side.
    """
    scales = info.scales
    factor = np.asarray(scales.relative_scale_factors[0], float)
    offsets = scales.image_center_offsets
    offset = np.asarray(offsets[0], float) if offsets is not None else np.zeros(3)
    reads = np.asarray(scales.read_shapes[0], int)
    level = int(scales.chosen_levels[0])
    image = np.asarray(info.image_meta.scales[level].shape, int)[info.img_spatial_idx]
    coarse = (np.asarray(scales.read_shapes[-1], float) + 2) * np.asarray(scales.relative_scale_factors[-1], float)
    least = np.ceil(coarse / factor).astype(int)                # in voxels of the first level's read level
    box = []
    for (lo, hi), f, o, r, size, need in zip(crop, factor, offset, reads, image, least, strict=True):
        read = int(r + r % 2)                                   # VolumeGrid's even read
        step = read // 2
        touch_lo = int(np.floor((lo - 0.5 + o) / f - 0.5 - 1e-9)) + 1
        touch_hi = int(np.ceil((hi - 0.5 + o) / f + 0.5 + 1e-9))
        span = touch_hi - touch_lo
        n = read + int(np.ceil(max(span, int(need) - read) / step)) * step
        while n > size and n - step >= max(read, span, int(need)):
            n -= step
        slack = 1 if n == read else 0
        if n + slack > size or n < span:
            raise ValueError(f"no lattice of {read}-voxel windows fits the crop {lo}:{hi} with its context in an "
                             f"image of {int(size)} voxels")
        start = min(max(touch_lo - (n - span) // 2, 0), int(size) - n - slack)
        box.append([int(np.floor((start - 0.5) * f + 0.5 - o + 1e-9)),
                    int(np.ceil((start + n + slack - 0.5) * f + 0.5 - o - 1e-9))])
    return box


def coverage(entry: dict, crop: list[list[int]], window: int) -> str:
    """Build the real prediction lattice and confirm it covers the crop; one line for the log."""
    from prediction.grid import VolumeGrid

    config = MiaoConfig(volumes=[entry], resolutions=LEVELS, output_axes="lczyx", patch_size=[window] * 3)
    with contextlib.redirect_stdout(io.StringIO()):
        grid = VolumeGrid(config, entry["name"], [window] * 3, cover_box=True)
    covered = [[a * f - o - f / 2, b * f - o - f / 2]            # reference coordinates
               for (a, b), f, o in zip(grid.native_box(), grid.level_factor, grid.level_offset, strict=True)]
    inside = all(c0 <= lo - 0.5 + 1e-6 and hi - 0.5 <= c1 + 1e-6
                 for (lo, hi), (c0, c1) in zip(crop, covered, strict=True))
    if not inside:
        raise ValueError(f"lattice {grid.native_box()} at level {grid.image_level} misses crop {crop}")
    assert len(grid.context_levels) == 1, entry["name"]
    return (f"read {grid.read} at level {grid.image_level}, context from level {grid.context_levels[0]['level']}, "
            f"{len(grid.tiles)} tiles")


def prediction_configs(source: Path) -> None:
    """The test crops, each in the file of the largest window it can be predicted with."""
    config = yaml.safe_load(source.read_text())
    by_window: dict[int, list[dict]] = {}
    for volume in config["volumes"]:
        tried = []
        for window in (WINDOW, *SMALLER_WINDOWS):
            entry = {key: volume[key] for key in ("name", "path", "image_key", "format")}
            entry["resolutions"] = native_levels(volume)
            settings = {"resolutions": LEVELS, "output_axes": "lczyx", "patch_size": [window] * 3}
            ds, error = construct([entry], settings)
            if ds is None:
                tried.append(f"{window}: {error[:80]}")
                continue
            try:
                entry["bounding_box"] = prediction_box(volume["bounding_box"], ds._volumes[0])
                entry["normalize_min"], entry["normalize_max"] = volume["normalize_min"], volume["normalize_max"]
                line = coverage(entry, volume["bounding_box"], window)
            except (ValueError, SystemExit) as error:
                tried.append(f"{window}: {str(error).splitlines()[0][:80]}")
                continue
            by_window.setdefault(window, []).append(entry)
            print(f"   {volume['name']}: window {window}, crop {volume['bounding_box']} -> box "
                  f"{entry['bounding_box']}; {line}" + (f"   [not with {'; '.join(tried)}]" if tried else ""),
                  flush=True)
            break
        else:
            sys.exit(f"{volume['name']} cannot be predicted with any window: {tried}")

    commit = subprocess.run(["git", "-C", str(MIA_EVALS), "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True, check=True).stdout.strip()
    total = sum(len(entries) for entries in by_window.values())
    for window, entries in sorted(by_window.items(), reverse=True):
        others = ", ".join(f"{len(v)} in cellmap_test_native_p{w}.yaml" for w, v in sorted(by_window.items())
                           if w != window)
        header = f"""
lmd_ssl_v3_muvit2 prediction crops: {len(entries)} of {TASK}'s {total} test crops, for {window}^3 windows.
Generated by make_data_configs.py on {date.today()} from mia-evals {commit}
  {source}  sha256:{sha256(source)}
Edit the generator, not this file.{f' The other crops: {others}.' if others else ''}

Every tile is two {window}^3 windows around one point: one at the volume's own voxel size (the task's), one at
{RATIO} times that (each volume's `resolutions`). Each bounding_box (zyx, level-0 voxels) is the crop with context
around it: at least half a window each side, and no shorter than the wide window needs, shifted inward at the
image's faces. No label_key: predict with --no-truth; the scorer reads the store's labels. normalize_min /
normalize_max are the task's.
"""
        settings = {"resolutions": LEVELS, "output_axes": "lczyx", "patch_size": [window] * 3}
        write_yaml(OUT / f"cellmap_test_native_p{window}.yaml", header, settings, entries)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    print(f"== miao {sys.modules['miao'].__file__}", flush=True)
    training_config(PRETRAIN_SOURCE, OUT / f"pretrain_8nm_32nm_p{WINDOW}.yaml",
                    "lmd_ssl_v3_muvit2 pretraining data: lmd_ssl_v3 arm 1l's volumes, for a two-level model.",
                    left_out=LEFT_OUT)
    training_config(FIT_SOURCE, OUT / f"cellmap_fit_native_p{WINDOW}.yaml",
                    f"lmd_ssl_v3_muvit2 fine-tuning data: {TASK}'s fit volumes as lmd_ssl_v3_cellmap trains on them "
                    "(train_native.yaml), for a two-level model.", native=True)
    prediction_configs(TEST_SOURCE)


if __name__ == "__main__":
    main()

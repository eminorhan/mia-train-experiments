"""One prediction job's share of a prediction data config.

score.sh uses it when several jobs predict one checkpoint's test crops (PREDICT_PARTS): every volume of the
config goes to exactly one of `parts` shares, balanced by the number of tiles each volume needs, and each job
writes its share to a file of its own and predicts that.

    python predict_part.py <predict config.yaml> <part, from 0> <parts> <file to write.yaml>
    python predict_part.py <predict config.yaml> --check <parts>      # print every share; write nothing
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import yaml


def tiles(volume: dict, patch: list[int]) -> int:
    """The windows a volume's box needs at half-window steps, as a lattice at native resolution has. It only
    balances the shares; predict.py builds the real lattice."""
    box = volume.get("bounding_box")
    if not box:
        return 1
    return math.prod(max(1, math.ceil((high - low - size) / (size // 2)) + 1)
                     for (low, high), size in zip(box, patch, strict=True))


def shares(config: dict, parts: int) -> list[list[dict]]:
    """The config's volumes in `parts` shares: largest first, each to the share with the fewest tiles so far.
    A share keeps the config's order."""
    volumes, patch = config["volumes"], config["patch_size"]
    assert 1 <= parts <= len(volumes), f"{parts} shares for {len(volumes)} volumes"
    cost = {v["name"]: tiles(v, patch) for v in volumes}
    assert len(cost) == len(volumes), "a volume name repeats"
    load, share_of = [0] * parts, {}
    for name in sorted(cost, key=lambda n: (-cost[n], n)):
        part = min(range(parts), key=lambda p: (load[p], p))
        load[part] += cost[name]
        share_of[name] = part
    return [[v for v in volumes if share_of[v["name"]] == part] for part in range(parts)]


def main() -> None:
    args = sys.argv[1:]
    config = yaml.safe_load(Path(args[0]).read_text())
    patch = config["patch_size"]
    if args[1] == "--check":
        split = shares(config, int(args[2]))
        names = [v["name"] for share in split for v in share]
        assert sorted(names) == sorted(v["name"] for v in config["volumes"]), "the shares are not the config"
        for part, share in enumerate(split):
            print(f"part {part} of {len(split)}: {len(share)} volumes, {sum(tiles(v, patch) for v in share)} tiles")
        print(f"all: {len(names)} volumes, {sum(tiles(v, patch) for v in config['volumes'])} tiles")
        return
    part, parts, out = int(args[1]), int(args[2]), Path(args[3])
    share = shares(config, parts)[part]
    out.write_text(yaml.safe_dump({**config, "volumes": share}, sort_keys=False))
    print(f"[predict_part] part {part} of {parts}: {len(share)} of {len(config['volumes'])} volumes, "
          f"{sum(tiles(v, patch) for v in share)} tiles -> {out}", flush=True)


if __name__ == "__main__":
    main()

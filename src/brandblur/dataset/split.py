"""Split a COCO dataset into train, val and test by race, never by frame.

Frames of one race are near duplicates: a frame-level split would leak them
across splits and inflate test scores.

Usage: python -m brandblur.dataset.split --coco data/annotations.json --out data/splits
"""

import argparse
import logging
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

from brandblur.dataset.coco import Coco, load_coco, save_coco
from brandblur.dataset.naming import race_of

log = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")


def assign_races(frames_per_race: Mapping[str, int], ratios: Mapping[str, float]) -> dict[str, str]:
    """Race -> split. Deterministic greedy: biggest race first, to the split furthest below target.

    Every split with a positive ratio gets at least one race.
    """
    wanted = [s for s in SPLITS if ratios.get(s, 0) > 0]
    if len(frames_per_race) < len(wanted):
        msg = f"{len(frames_per_race)} races for {len(wanted)} splits: need one race per split"
        raise ValueError(msg)
    total = sum(frames_per_race.values())
    norm = sum(ratios[s] for s in wanted)
    target = {s: total * ratios[s] / norm for s in wanted}
    filled = dict.fromkeys(wanted, 0)
    races = sorted(frames_per_race, key=lambda r: (-frames_per_race[r], r))
    out: dict[str, str] = {}
    for i, race in enumerate(races):
        empty = [s for s in wanted if filled[s] == 0]
        # Reserve: once races left == empty splits, each remaining race goes to an empty split.
        pool = empty if len(races) - i <= len(empty) else wanted
        split = max(pool, key=lambda s: (target[s] - filled[s], -wanted.index(s)))
        out[race] = split
        filled[split] += frames_per_race[race]
    return out


def split_coco(coco: Coco, assignment: Mapping[str, str]) -> dict[str, Coco]:
    """One COCO per split, ids and categories kept as in the source."""
    image_split = {img["id"]: assignment[race_of(img["file_name"])] for img in coco["images"]}
    parts: dict[str, Coco] = {
        s: {"images": [], "annotations": [], "categories": coco["categories"]}
        for s in set(assignment.values())
    }
    for img in coco["images"]:
        parts[image_split[img["id"]]]["images"].append(img)
    for ann in coco["annotations"]:
        parts[image_split[ann["image_id"]]]["annotations"].append(ann)
    return parts


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--coco", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("data/splits"))
    p.add_argument("--ratios", type=float, nargs=3, default=(0.7, 0.15, 0.15))
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    coco = load_coco(args.coco)
    counts = Counter(race_of(img["file_name"]) for img in coco["images"])
    assignment = assign_races(counts, dict(zip(SPLITS, args.ratios, strict=True)))
    for split, part in split_coco(coco, assignment).items():
        save_coco(part, args.out / f"{split}.json")
        races = sorted(r for r, s in assignment.items() if s == split)
        log.info("%s: %d frames, races %s", split, len(part["images"]), races)


if __name__ == "__main__":
    main()

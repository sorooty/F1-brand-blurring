from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from brandblur.dataset.coco import BoxLabel, CocoBuilder, load_coco, save_coco
from brandblur.dataset.extract import extract
from brandblur.dataset.naming import frame_name, race_of
from brandblur.dataset.split import assign_races, split_coco
from brandblur.geometry import Box
from brandblur.video import write_video

RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}


@pytest.mark.parametrize("race", ["../etc", "Monaco", "a__b", ""])
def test_race_ids_are_slugs(race: str) -> None:
    with pytest.raises(ValueError, match="race"):
        frame_name(race, 0)


def test_race_survives_paths() -> None:
    assert race_of("frames/2026-monaco/" + frame_name("2026-monaco", 12)) == "2026-monaco"


def test_extract_names_frames_by_race(tmp_path: Path) -> None:
    video = tmp_path / "v.mp4"
    write_video(video, (np.zeros((32, 32, 3), np.uint8) for _ in range(6)), fps=25)
    assert extract(video, "2026-spa", every=2, out_dir=tmp_path / "frames") == 3
    names = sorted(p.name for p in (tmp_path / "frames" / "2026-spa").iterdir())
    assert names == [frame_name("2026-spa", i) for i in (0, 2, 4)]


def test_coco_round_trip(tmp_path: Path) -> None:
    b = CocoBuilder(["logo"])
    b.add_image("x.jpg", 100, 50, [BoxLabel("logo", Box(10, 5, 30, 25), 0.9)])
    save_coco(b.build(), tmp_path / "c.json")
    coco = load_coco(tmp_path / "c.json")
    assert coco["annotations"][0]["bbox"] == [10, 5, 20, 20]
    assert coco["annotations"][0]["category_id"] == coco["categories"][0]["id"] == 1


def test_load_coco_rejects_malformed(tmp_path: Path) -> None:
    (tmp_path / "bad.json").write_text('{"images": [{"id": "x"}]}')
    with pytest.raises(ValueError, match="validation"):
        load_coco(tmp_path / "bad.json")


def test_assign_races_fills_every_split_deterministically() -> None:
    counts = {"r1": 500, "r2": 400, "r3": 300, "r4": 200, "r5": 100, "r6": 100}
    a = assign_races(counts, RATIOS)
    assert a == assign_races(dict(reversed(counts.items())), RATIOS)
    assert set(a.values()) == {"train", "val", "test"}
    share = Counter[str]()
    for race, split in a.items():
        share[split] += counts[race]
    assert share["train"] > share["val"] and share["train"] > share["test"]


def test_assign_races_needs_one_race_per_split() -> None:
    with pytest.raises(ValueError, match="one race per split"):
        assign_races({"r1": 10, "r2": 10}, RATIOS)


def test_split_has_no_race_leakage() -> None:
    b = CocoBuilder(["logo"])
    for race in ("a", "b", "c", "d"):
        for i in range(3):
            b.add_image(frame_name(race, i), 10, 10, [BoxLabel("logo", Box(0, 0, 5, 5), 1.0)])
    coco = b.build()
    parts = split_coco(coco, assign_races(dict.fromkeys("abcd", 3), RATIOS))
    races = {s: {race_of(i["file_name"]) for i in p["images"]} for s, p in parts.items()}
    seen = [r for rs in races.values() for r in rs]
    assert len(seen) == len(set(seen)) == 4
    assert sum(len(p["annotations"]) for p in parts.values()) == len(coco["annotations"])
    for p in parts.values():
        ids = {i["id"] for i in p["images"]}
        assert all(a["image_id"] in ids for a in p["annotations"])

"""Class-agnostic quality of OWLv2 pre-labels on synthetic frames (brand is set in CVAT).

Usage: uv run --group label python bench/run_prelabel.py --frames 100 --seed 0
"""

from collections.abc import Mapping
from pathlib import Path

import torch
from run_baseline import Predict, print_table

from brandblur.dataset.prelabel import PrelabelConfig, Prelabeler
from brandblur.geometry import Detection, Image, box_to_quad


def build(_: Mapping[str, Image]) -> Predict:
    """Text prompts only: the reference logos are not used."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    labeler = Prelabeler(PrelabelConfig.load(Path("configs/prelabel.yaml")), device)

    def predict(frame: Image) -> list[Detection]:
        return [Detection(b.category, box_to_quad(b.box), b.score) for b in labeler.predict(frame)]

    return predict


if __name__ == "__main__":
    print_table("OWLv2 pre-labels, scenario", build, 100, agnostic=True)

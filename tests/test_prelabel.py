from pathlib import Path

import numpy as np
import pytest

from brandblur.dataset.prelabel import PrelabelConfig, Prelabeler
from brandblur.geometry import iou, quad_to_box
from brandblur.synth import SynthConfig, generate, make_logo

CONFIG = Path(__file__).parents[1] / "configs" / "prelabel.yaml"


def test_config_loads_and_rejects_duplicate_prompts() -> None:
    cfg = PrelabelConfig.load(CONFIG)
    assert cfg.classes
    with pytest.raises(ValueError, match="unique"):
        PrelabelConfig.model_validate(
            cfg.model_dump() | {"classes": {"a": ["logo"], "b": ["logo"]}}
        )


@pytest.mark.model
def test_owlv2_finds_synthetic_logos() -> None:
    import torch

    logos = {"VELTRA": make_logo("VELTRA", np.random.default_rng(0))}
    cfg = SynthConfig(logos_per_frame=(1, 1), max_blur_px=0, max_occlusion=0.0)
    sample = next(generate(logos, cfg, 1))
    labeler = Prelabeler(
        PrelabelConfig.load(CONFIG), "cuda" if torch.cuda.is_available() else "cpu"
    )
    boxes = [b.box for b in labeler.predict(sample.frame)]
    best = max(iou(b, quad_to_box(sample.truths[0].quad)) for b in boxes)
    assert best > 0.7

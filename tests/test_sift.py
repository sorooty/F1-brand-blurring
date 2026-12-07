import numpy as np

from brandblur.detect.sift import SiftDetector
from brandblur.geometry import iou, quad_to_box
from brandblur.synth import SynthConfig, generate, make_logo

EASY = SynthConfig(
    width=640,
    height=480,
    logos_per_frame=(1, 1),
    logo_scale=(0.3, 0.35),
    max_perspective=0.05,
    max_blur_px=1,
    max_occlusion=0.0,
    jpeg_quality=(95, 95),
)


def test_finds_clean_logo() -> None:
    logos = {"VELTRA": make_logo("VELTRA", np.random.default_rng(0))}
    sample = next(generate(logos, EASY, 1))
    found = SiftDetector(logos).detect(sample.frame)
    assert len(found) == 1
    assert found[0].brand == "VELTRA"
    assert iou(quad_to_box(found[0].quad), quad_to_box(sample.truths[0].quad)) > 0.8


def test_blank_frame_gives_nothing() -> None:
    logos = {"VELTRA": make_logo("VELTRA", np.random.default_rng(0))}
    assert SiftDetector(logos).detect(np.zeros((480, 640, 3), np.uint8)) == []

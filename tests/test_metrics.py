import numpy as np
import pytest

from brandblur.geometry import Detection
from brandblur.metrics import FrameStats, frame_stats, match, summarize


def det(brand: str, x0: float, y0: float, x1: float, y1: float) -> Detection:
    q = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], dtype=np.float32)
    return Detection(brand, q)


def test_match_is_one_to_one_and_brand_aware() -> None:
    truths = [det("a", 0, 0, 10, 10)]
    preds = [det("a", 0, 0, 10, 10), det("a", 1, 1, 10, 10), det("b", 0, 0, 10, 10)]
    assert match(preds, truths) == [(0, 0, pytest.approx(1.0))]


def test_frame_stats_counts_misses_and_false_positives() -> None:
    truths = [det("a", 0, 0, 10, 10), det("b", 50, 50, 60, 60)]
    preds = [det("a", 0, 0, 10, 10), det("c", 80, 80, 90, 90)]
    s = frame_stats(preds, truths, (100, 100))
    assert (s.tp, s.fp, s.fn) == (1, 1, 1)
    # Pixel counts depend on the rasterizer boundary rule, so check the ratio.
    assert s.gt_px > 0
    assert s.covered_px * 2 == s.gt_px


def test_summarize_micro_average() -> None:
    stats = [FrameStats(1, 0, 1, 0.8, 50, 100), FrameStats(1, 1, 0, 0.6, 100, 100)]
    r = summarize(stats, elapsed_s=0.5, n_frames=2)
    assert r.recall == pytest.approx(2 / 3)
    assert r.precision == pytest.approx(2 / 3)
    assert r.mean_iou == pytest.approx(0.7)
    assert r.coverage == pytest.approx(0.75)
    assert r.ms_per_frame == pytest.approx(250)


def test_summarize_empty_is_zero_not_crash() -> None:
    r = summarize([], elapsed_s=0.0, n_frames=0)
    assert (r.recall, r.precision, r.mean_iou, r.coverage, r.ms_per_frame) == (0, 0, 0, 0, 0)

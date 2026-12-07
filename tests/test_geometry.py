import numpy as np
import pytest

from brandblur.geometry import Box, box_to_quad, iou, quad_mask, quad_to_box


def quad(*pts: tuple[float, float]) -> np.ndarray:
    return np.array(pts, dtype=np.float32)


def test_box_area_never_negative() -> None:
    assert Box(10, 10, 5, 5).area == 0


def test_quad_to_box_is_tight() -> None:
    assert quad_to_box(quad((2, 1), (8, 3), (7, 9), (1, 6))) == Box(1, 1, 8, 9)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (Box(0, 0, 10, 10), Box(0, 0, 10, 10), 1.0),
        (Box(0, 0, 10, 10), Box(20, 20, 30, 30), 0.0),
        (Box(0, 0, 10, 10), Box(5, 0, 15, 10), 50 / 150),
        (Box(0, 0, 0, 0), Box(0, 0, 0, 0), 0.0),
    ],
)
def test_iou(a: Box, b: Box, expected: float) -> None:
    assert iou(a, b) == pytest.approx(expected)


def test_quad_mask_clipped_to_frame() -> None:
    mask = quad_mask(quad((-5, -5), (4, -5), (4, 4), (-5, 4)), (10, 10))
    assert mask.shape == (10, 10)
    assert mask.dtype == np.bool_
    assert mask[:4, :4].all()
    assert not mask[6:, 6:].any()


def test_box_to_quad_round_trip() -> None:
    assert quad_to_box(box_to_quad(Box(1, 2, 3, 4))) == Box(1, 2, 3, 4)

"""Boxes, quads and masks. Pure functions, no I/O."""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

type Image = NDArray[np.uint8]
type Quad = NDArray[np.float32]
"""Four (x, y) corners, shape (4, 2), clockwise from top-left of the logo."""
type Mask = NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class Box:
    """Axis-aligned box, pixel coords, x1 and y1 exclusive."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def area(self) -> float:
        return max(0.0, self.x1 - self.x0) * max(0.0, self.y1 - self.y0)


@dataclass(frozen=True, slots=True)
class Detection:
    """One logo instance. Ground truth uses score 1.0."""

    brand: str
    quad: Quad
    score: float = 1.0


def image_corners(image: Image) -> Quad:
    """Corners of an image in quad order: TL, TR, BR, BL."""
    h, w = image.shape[:2]
    return np.array([(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)], dtype=np.float32)


def quad_to_box(quad: Quad) -> Box:
    """Tightest axis-aligned box around the quad."""
    (x0, y0), (x1, y1) = quad.min(axis=0), quad.max(axis=0)
    return Box(float(x0), float(y0), float(x1), float(y1))


def box_to_quad(box: Box) -> Quad:
    """Box corners in quad order: TL, TR, BR, BL."""
    x0, y0, x1, y1 = box.x0, box.y0, box.x1, box.y1
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], dtype=np.float32)


def iou(a: Box, b: Box) -> float:
    """Intersection over union, 0.0 when disjoint or both empty."""
    inter = Box(max(a.x0, b.x0), max(a.y0, b.y0), min(a.x1, b.x1), min(a.y1, b.y1)).area
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def quad_mask(quad: Quad, shape: tuple[int, int]) -> Mask:
    """Boolean mask (h, w) of the pixels inside the quad, clipped to the frame."""
    canvas = np.zeros(shape, dtype=np.uint8)
    cv2.fillConvexPoly(canvas, np.rint(quad).astype(np.int32), 1)
    return canvas.astype(np.bool_)

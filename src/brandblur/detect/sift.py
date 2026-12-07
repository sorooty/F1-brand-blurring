"""Baseline detector: SIFT features + ratio test + RANSAC homography. No training."""

from collections.abc import Mapping
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from brandblur.geometry import Detection, Image, Quad, image_corners

MIN_QUAD_AREA_PX = 100.0


@dataclass(frozen=True, slots=True)
class _Template:
    brand: str
    points: NDArray[np.float32]
    descriptors: NDArray[np.float32]
    corners: Quad


def _gray(image: Image) -> Image:
    return np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), dtype=np.uint8)


class SiftDetector:
    """Finds at most one instance per brand per frame (known limit of the baseline)."""

    def __init__(
        self,
        templates: Mapping[str, Image],
        ratio: float = 0.75,
        min_inliers: int = 10,
        ransac_px: float = 5.0,
    ) -> None:
        self._sift = cv2.SIFT.create()
        # Brute force is exact and deterministic; templates have few hundred descriptors.
        self._matcher = cv2.BFMatcher(cv2.NORM_L2)
        self._ratio = ratio
        self._min_inliers = min_inliers
        self._ransac_px = ransac_px
        self._templates: list[_Template] = []
        for brand, image in templates.items():
            feats = self._features(image)
            if feats is None or len(feats[0]) < min_inliers:
                continue
            self._templates.append(_Template(brand, *feats, image_corners(image)))

    def _features(self, image: Image) -> tuple[NDArray[np.float32], NDArray[np.float32]] | None:
        """Keypoint coordinates and descriptors, None when SIFT finds nothing."""
        kps, des = self._sift.detectAndCompute(_gray(image), None)
        if des is None or len(kps) < 2:
            return None
        points = np.array([k.pt for k in kps], dtype=np.float32)
        return points, np.asarray(des, dtype=np.float32)

    def detect(self, frame: Image) -> list[Detection]:
        """Detections for every template found in the frame.

        Per brand: knnMatch k=2, Lowe ratio test, findHomography(RANSAC),
        reject if inliers < min_inliers or the projected quad is not convex.
        Score = inlier ratio.
        """
        feats = self._features(frame)
        if feats is None:
            return []
        found = (self._locate(t, *feats) for t in self._templates)
        return [d for d in found if d is not None]

    def _locate(
        self, t: _Template, frame_points: NDArray[np.float32], frame_des: NDArray[np.float32]
    ) -> Detection | None:
        pairs = self._matcher.knnMatch(t.descriptors, frame_des, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < self._ratio * p[1].distance]
        if len(good) < self._min_inliers:
            return None
        src = t.points[[m.queryIdx for m in good]]
        dst = frame_points[[m.trainIdx for m in good]]
        h, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, self._ransac_px)
        if h is None:
            return None
        inliers = int(inlier_mask.sum())
        if inliers < self._min_inliers:
            return None
        projected = cv2.perspectiveTransform(t.corners.reshape(-1, 1, 2), h)
        quad: Quad = np.asarray(projected, dtype=np.float32).reshape(4, 2)
        if not cv2.isContourConvex(quad) or cv2.contourArea(quad) < MIN_QUAD_AREA_PX:
            return None
        return Detection(t.brand, quad, inliers / len(good))

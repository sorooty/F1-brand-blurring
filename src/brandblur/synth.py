"""Synthetic frames with fictitious brands and exact ground truth.

Each hardship from the real problem has a knob: perspective (changing angles),
motion blur (fast cars), occlusion (partly hidden logos), JPEG (broadcast compression).
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import cv2
import numpy as np

from brandblur.geometry import Detection, Image, Quad, image_corners


@dataclass(frozen=True, slots=True)
class SynthConfig:
    width: int = 1280
    height: int = 720
    logos_per_frame: tuple[int, int] = (1, 3)
    logo_scale: tuple[float, float] = (0.08, 0.25)
    """Logo width as a fraction of frame width."""
    max_perspective: float = 0.25
    """Max corner jitter as a fraction of logo size."""
    max_blur_px: int = 15
    max_occlusion: float = 0.4
    """Max fraction of the logo box covered by an occluder."""
    jpeg_quality: tuple[int, int] = (40, 95)
    seed: int = 0


@dataclass(frozen=True, slots=True)
class Sample:
    frame: Image
    truths: list[Detection]


def _color(rng: np.random.Generator) -> tuple[int, int, int]:
    b, g, r = rng.integers(0, 256, size=3)
    return int(b), int(g), int(r)


def make_logo(name: str, rng: np.random.Generator, size: tuple[int, int] = (240, 96)) -> Image:
    """Render a fictitious brand logo (BGR): colored background, shapes, the name as text.

    Must be textured enough for SIFT: high-contrast edges and corners.
    """
    w, h = size
    bg = _color(rng)
    logo = np.full((h, w, 3), bg, dtype=np.uint8)
    for _ in range(6):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        r = int(rng.integers(h // 8, h // 3))
        if rng.random() < 0.5:
            cv2.circle(logo, (x, y), r, _color(rng), -1, cv2.LINE_AA)
        else:
            cv2.rectangle(logo, (x - r, y - r), (x + r, y + r // 2), _color(rng), -1)
    # Contrasting text: inverse of the background color.
    ink = (255 - bg[0], 255 - bg[1], 255 - bg[2])
    font = cv2.FONT_HERSHEY_DUPLEX
    (tw, th), _ = cv2.getTextSize(name, font, 1.0, 2)
    scale = min(0.9 * w / tw, 0.6 * h / th)
    (tw, th), _ = cv2.getTextSize(name, font, scale, 2)
    org = ((w - tw) // 2, (h + th) // 2)
    cv2.putText(logo, name, org, font, scale, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(logo, name, org, font, scale, ink, 2, cv2.LINE_AA)
    cv2.rectangle(logo, (0, 0), (w - 1, h - 1), (0, 0, 0), 3)
    return logo


def random_quad(rng: np.random.Generator, cfg: SynthConfig, logo_hw: tuple[int, int]) -> Quad:
    """Destination quad inside the frame: random scale, position, perspective jitter."""
    lh, lw = logo_hw
    w = rng.uniform(*cfg.logo_scale) * cfg.width
    h = min(w * lh / lw, 0.9 * cfg.height)
    w = h * lw / lh
    x = rng.uniform(0, cfg.width - w)
    y = rng.uniform(0, cfg.height - h)
    rect = np.array([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], dtype=np.float32)
    jitter = rng.uniform(-cfg.max_perspective, cfg.max_perspective, size=(4, 2)) * (w, h)
    quad = rect + jitter.astype(np.float32)
    np.clip(quad[:, 0], 0, cfg.width - 1, out=quad[:, 0])
    np.clip(quad[:, 1], 0, cfg.height - 1, out=quad[:, 1])
    return quad


def paste(frame: Image, logo: Image, quad: Quad) -> None:
    """Warp the logo onto the quad in place (cv2.getPerspectiveTransform + warpPerspective)."""
    m = cv2.getPerspectiveTransform(image_corners(logo), quad)
    size = (frame.shape[1], frame.shape[0])
    warped = cv2.warpPerspective(logo, m, size)
    alpha = cv2.warpPerspective(np.full(logo.shape[:2], 255, np.uint8), m, size)
    inside = alpha > 127
    frame[inside] = warped[inside]


def motion_blur(frame: Image, rng: np.random.Generator, max_px: int) -> Image:
    """Linear motion blur with random length and angle (line kernel + cv2.filter2D)."""
    length = int(rng.integers(1, max(max_px, 1) + 1))
    if length < 3:
        return frame
    kernel = np.zeros((length, length), dtype=np.float32)
    c = (length - 1) / 2
    angle = rng.uniform(0, np.pi)
    dx, dy = c * np.cos(angle), c * np.sin(angle)
    p0 = (round(c - dx), round(c - dy))
    p1 = (round(c + dx), round(c + dy))
    cv2.line(kernel, p0, p1, 1.0, 1)
    kernel /= kernel.sum()
    return np.asarray(cv2.filter2D(frame, -1, kernel), dtype=np.uint8)


def occlude(frame: Image, quad: Quad, rng: np.random.Generator, max_frac: float) -> None:
    """Draw a random solid rectangle over part of the quad's box, in place."""
    if max_frac <= 0:
        return
    x0, y0 = quad.min(axis=0)
    x1, y1 = quad.max(axis=0)
    bw, bh = x1 - x0, y1 - y0
    frac = rng.uniform(0, max_frac)
    aspect = rng.uniform(0.3, 1.0)
    ow, oh = bw * min(1.0, np.sqrt(frac / aspect)), bh * min(1.0, np.sqrt(frac * aspect))
    ox, oy = x0 + rng.uniform(0, bw - ow), y0 + rng.uniform(0, bh - oh)
    cv2.rectangle(frame, (int(ox), int(oy)), (int(ox + ow), int(oy + oh)), _color(rng), -1)


def jpeg(frame: Image, quality: int) -> Image:
    """Encode then decode as JPEG to add compression artifacts."""
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else None
    if decoded is None:
        msg = "JPEG round trip failed"
        raise RuntimeError(msg)
    return np.asarray(decoded, dtype=np.uint8)


def background(rng: np.random.Generator, cfg: SynthConfig) -> Image:
    """Noisy textured background with distractor shapes, so SIFT has false matches to reject."""
    frame = np.empty((cfg.height, cfg.width, 3), dtype=np.uint8)
    frame[:] = _color(rng)
    noise = rng.normal(0, 12, size=frame.shape)
    frame = np.clip(frame + noise, 0, 255).astype(np.uint8)
    for _ in range(12):
        p0 = (int(rng.integers(0, cfg.width)), int(rng.integers(0, cfg.height)))
        p1 = (int(rng.integers(0, cfg.width)), int(rng.integers(0, cfg.height)))
        cv2.line(frame, p0, p1, _color(rng), int(rng.integers(1, 8)))
    return frame


def generate(logos: Mapping[str, Image], cfg: SynthConfig, n_frames: int) -> Iterator[Sample]:
    """Yield n_frames samples, one at a time. Same seed, same output.

    Ground truth is the full quad, occluded part included: we must blur what we cannot see.
    """
    rng = np.random.default_rng(cfg.seed)
    names = sorted(logos)
    lo, hi = cfg.logos_per_frame
    for _ in range(n_frames):
        frame = background(rng, cfg)
        k = int(rng.integers(lo, hi + 1))
        truths: list[Detection] = []
        for name in rng.choice(names, size=k, replace=k > len(names)):
            logo = logos[str(name)]
            quad = random_quad(rng, cfg, logo.shape[:2])
            paste(frame, logo, quad)
            occlude(frame, quad, rng, cfg.max_occlusion)
            truths.append(Detection(str(name), quad))
        frame = motion_blur(frame, rng, cfg.max_blur_px)
        frame = jpeg(frame, int(rng.integers(cfg.jpeg_quality[0], cfg.jpeg_quality[1] + 1)))
        yield Sample(frame, truths)

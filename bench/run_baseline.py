"""Benchmark the SIFT baseline on synthetic frames, print README table rows.

Usage: uv run python bench/run_baseline.py --frames 200 --seed 0
"""

import argparse
import time
from collections.abc import Callable, Mapping
from dataclasses import replace

import numpy as np

from brandblur.detect.sift import SiftDetector
from brandblur.geometry import Detection, Image
from brandblur.metrics import FrameStats, Report, frame_stats, summarize
from brandblur.synth import SynthConfig, generate, make_logo

type Predict = Callable[[Image], list[Detection]]
type Build = Callable[[Mapping[str, Image]], Predict]

BRANDS = ("VELTRA", "KORVO", "NAMBRA", "QUILLO", "ZEFIRA", "ORDANE", "LUMVEX", "TARSIK")

# Each scenario turns on one more hardship, to show where a detector breaks.
SCENARIOS = {
    "clean": SynthConfig(
        max_perspective=0.0, max_blur_px=0, max_occlusion=0.0, jpeg_quality=(95, 95)
    ),
    "+ perspective": SynthConfig(max_blur_px=0, max_occlusion=0.0, jpeg_quality=(95, 95)),
    "+ motion blur": SynthConfig(max_occlusion=0.0, jpeg_quality=(95, 95)),
    "+ occlusion": SynthConfig(jpeg_quality=(95, 95)),
    "+ JPEG (full)": SynthConfig(),
}


def run(cfg: SynthConfig, n_frames: int, build: Build, agnostic: bool = False) -> Report:
    """Generate, predict, accumulate FrameStats while streaming; time prediction only.

    agnostic: ignore brands when matching (pre-labels get their brand in CVAT).
    """
    rng = np.random.default_rng(cfg.seed)
    logos = {name: make_logo(name, rng) for name in BRANDS}
    predict = build(logos)
    stats: list[FrameStats] = []
    elapsed = 0.0
    for sample in generate(logos, cfg, n_frames):
        t0 = time.perf_counter()
        preds = predict(sample.frame)
        elapsed += time.perf_counter() - t0
        truths = sample.truths
        if agnostic:
            preds = [replace(d, brand="") for d in preds]
            truths = [replace(d, brand="") for d in truths]
        stats.append(frame_stats(preds, truths, sample.frame.shape[:2]))
    return summarize(stats, elapsed, n_frames)


def to_markdown_row(name: str, r: Report) -> str:
    """| clean | 0.91 | 0.88 | 0.79 | 0.85 | 42 |"""
    cells = (r.recall, r.precision, r.mean_iou, r.coverage)
    return f"| {name} | " + " | ".join(f"{c:.2f}" for c in cells) + f" | {r.ms_per_frame:.0f} |"


def print_table(title: str, build: Build, default_frames: int, agnostic: bool = False) -> None:
    """CLI shared by bench scripts: one row per scenario."""
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=int, default=default_frames)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    print(f"| {title} | Recall | Precision | Mean IoU | Masked coverage | ms/frame |")
    print("|---|---|---|---|---|---|")
    for name, cfg in SCENARIOS.items():
        report = run(replace(cfg, seed=args.seed), args.frames, build, agnostic)
        print(to_markdown_row(name, report), flush=True)


if __name__ == "__main__":
    print_table("SIFT + RANSAC, scenario", lambda logos: SiftDetector(logos).detect, 200)

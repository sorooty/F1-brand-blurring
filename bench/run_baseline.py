"""Benchmark the SIFT baseline on synthetic frames, print README table rows.

Usage: uv run python bench/run_baseline.py --frames 200 --seed 0
"""

import argparse
import time
from dataclasses import replace

import numpy as np

from brandblur.detect.sift import SiftDetector
from brandblur.metrics import FrameStats, Report, frame_stats, summarize
from brandblur.synth import SynthConfig, generate, make_logo

BRANDS = ("VELTRA", "KORVO", "NAMBRA", "QUILLO", "ZEFIRA", "ORDANE", "LUMVEX", "TARSIK")

# Each scenario turns on one more hardship, to show where the baseline breaks.
SCENARIOS = {
    "clean": SynthConfig(
        max_perspective=0.0, max_blur_px=0, max_occlusion=0.0, jpeg_quality=(95, 95)
    ),
    "+ perspective": SynthConfig(max_blur_px=0, max_occlusion=0.0, jpeg_quality=(95, 95)),
    "+ motion blur": SynthConfig(max_occlusion=0.0, jpeg_quality=(95, 95)),
    "+ occlusion": SynthConfig(jpeg_quality=(95, 95)),
    "+ JPEG (full)": SynthConfig(),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--brands", type=int, default=len(BRANDS), choices=range(1, len(BRANDS) + 1))
    return p.parse_args()


def run(cfg: SynthConfig, n_frames: int, n_brands: int) -> Report:
    """Generate, detect, accumulate FrameStats while streaming; time detection only."""
    rng = np.random.default_rng(cfg.seed)
    logos = {name: make_logo(name, rng) for name in BRANDS[:n_brands]}
    detector = SiftDetector(logos)
    stats: list[FrameStats] = []
    elapsed = 0.0
    for sample in generate(logos, cfg, n_frames):
        t0 = time.perf_counter()
        preds = detector.detect(sample.frame)
        elapsed += time.perf_counter() - t0
        stats.append(frame_stats(preds, sample.truths, sample.frame.shape[:2]))
    return summarize(stats, elapsed, n_frames)


def to_markdown_row(name: str, r: Report) -> str:
    """| SIFT + RANSAC | 0.91 | 0.88 | 0.79 | 0.85 | 42 |"""
    cells = (r.recall, r.precision, r.mean_iou, r.coverage)
    return f"| {name} | " + " | ".join(f"{c:.2f}" for c in cells) + f" | {r.ms_per_frame:.0f} |"


if __name__ == "__main__":
    args = parse_args()
    print(
        "| SIFT + RANSAC, scenario | Recall | Precision | Mean IoU | Masked coverage | ms/frame |"
    )
    print("|---|---|---|---|---|---|")
    for name, cfg in SCENARIOS.items():
        report = run(replace(cfg, seed=args.seed), args.frames, args.brands)
        print(to_markdown_row(name, report), flush=True)

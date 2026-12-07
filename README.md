# F1 Brand Blurring

![F1 Brand Blurring: detect, track and blur regulated brands in race footage](docs/cover.svg)

Detect, track and blur alcohol and tobacco brands in Formula 1 footage so broadcasts comply with the French Evin law.

## Problem

A legal and editorial policy lists the brands to mask for each broadcast. Logos move fast, change angle and are often partly hidden. A missed logo is a legal risk; a wrongly blurred sponsor is a commercial problem. The pipeline optimizes recall first, then precision.

## Pipeline

```mermaid
flowchart LR
    V[Recorded video] --> D[Detect]
    P[policy.yaml] --> D
    D --> T[Track]
    T --> B[Blur]
    B --> R[Review]
    R -->|corrected tracks| B
    B --> O[Compliant video]
```

## Results

Synthetic benchmark, 1280x720, 8 fictitious brands, 1 to 3 logos per frame, 200 frames per row, seed 0. A detection is a true positive at box IoU >= 0.5 with the right brand. Masked coverage is the share of ground-truth logo pixels inside a predicted quad. Each row adds one hardship to the previous one.

| SIFT + RANSAC, scenario | Recall | Precision | Mean IoU | Masked coverage | ms/frame |
|---|---|---|---|---|---|
| clean | 0.99 | 0.84 | 0.98 | 0.99 | 101 |
| + perspective | 0.62 | 0.94 | 0.95 | 0.63 | 100 |
| + motion blur | 0.37 | 0.98 | 0.93 | 0.46 | 96 |
| + occlusion | 0.18 | 0.97 | 0.90 | 0.23 | 92 |
| + JPEG (full) | 0.15 | 0.97 | 0.89 | 0.18 | 91 |

Reproduce: `uv run python bench/run_baseline.py --frames 200 --seed 0`. Timings on a laptop CPU, single thread.

Pre-labels for the dataset (OWLv2 text prompts, class-agnostic, so brand errors are not counted), 100 frames per row, RTX 4050:

| OWLv2 pre-labels, scenario | Recall | Precision | Mean IoU | Masked coverage | ms/frame |
|---|---|---|---|---|---|
| clean | 0.98 | 0.99 | 0.95 | 0.99 | 707 |
| + perspective | 0.99 | 0.94 | 0.94 | 1.00 | 698 |
| + motion blur | 0.95 | 0.97 | 0.92 | 0.99 | 719 |
| + occlusion | 0.80 | 0.98 | 0.94 | 0.83 | 755 |
| + JPEG (full) | 0.80 | 0.95 | 0.92 | 0.88 | 783 |

Reproduce: `uv run python bench/run_prelabel.py --frames 100 --seed 0`.

## Limits

Baseline (SIFT + RANSAC):

- Recall collapses under the conditions that matter: strong perspective, motion blur and occlusion leave too few matched keypoints for a homography.
- Logos that share letters and fonts get confused (clean precision 0.84): a match on one brand's text fires on another.
- At most one instance per brand per frame.
- About 100 ms per 720p frame with 8 templates, too slow for a full race at 50 fps without batching.

These limits set the bar for the trained detector.

Pre-labeling (OWLv2): finds logos, not brands; occlusion is its main failure; about 0.7 s per frame, so it labels sampled frames, not full races.

## Dataset

Frames from local footage, OWLv2 pre-labels, correction in CVAT, COCO export, split by race (no near-duplicate leakage), versioned with DVC. See [docs/dataset.md](docs/dataset.md) and [ADR 0004](docs/adr/0004-dataset.md).

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Docker.

```bash
uv sync --all-groups         # .venv from uv.lock, ML and data tools included
uv run pre-commit install    # run the gates on every commit
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
docker build -f docker/Dockerfile -t brandblur .
```

Design decisions live in [`docs/adr/`](docs/adr/).

## Data policy

The repo uses synthetic data, public logo datasets and fictitious brands only. See [ADR 0003](docs/adr/0003-data-policy.md).

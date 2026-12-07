# F1 Brand Blurring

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

TODO: Phase 2, baseline vs trained detector on the synthetic benchmark.

| Detector | Recall | Precision | Mean IoU | Masked coverage | ms/frame |
|---|---|---|---|---|---|

## Limits

TODO

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Docker.

```bash
uv sync                      # create .venv from uv.lock
uv run pre-commit install    # run the gates on every commit
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
docker build -f docker/Dockerfile -t brandblur .
```

Design decisions live in [`docs/adr/`](docs/adr/).

## Data policy

The repo uses synthetic data, public logo datasets and fictitious brands only. See [ADR 0003](docs/adr/0003-data-policy.md).

# 0004. Dataset building

Status: accepted. Date: 2026-12-07.

## Context

Training needs boxes on real F1 frames. Labeling from scratch is slow; test scores must not be inflated by near-duplicate frames.

## Decision

- Frames sampled with PyAV (1 out of N), file names carry the race id: `<race>__<frame>.jpg`. Any tool that keeps the file name keeps the race.
- Pre-labels: OWLv2 (`google/owlv2-base-patch16-ensemble`, Apache-2.0, revision pinned, safetensors only) with generic text prompts, class-agnostic. On the synthetic benchmark it reaches 0.80 recall in the full-hardship scenario where SIFT reaches 0.15. Image-guided OWLv2 queries were tried and rejected: many duplicate boxes and poor brand discrimination.
- The brand is assigned by the operator in CVAT. COCO 1.0 is the exchange format in both directions.
- Splits by race, deterministic greedy fill toward 70/15/15 of frames.
- DVC tracks `data/frames` and `data/annotations.json`; `dvc.yaml` runs pre-labeling and the split. Analytics disabled.
- torch comes from the PyTorch CUDA 13.0 index on Windows (local GPU) and the CPU index on Linux (CI). ML deps live in the `label` dependency group, out of the runtime image.

## Consequences

Pre-labeling runs at about 0.7 s per 720p frame on an RTX 4050: fine for thousands of sampled frames, not for full races. Brand-specific pre-labels for real brands can be added in a local config without code changes.

# 0003. Data policy

Status: accepted. Date: 2026-12-07.

## Context

F1 broadcast footage and real brand logos are copyrighted. The repo is public.

## Decision

- Public repo: code, synthetic data, public logo datasets that allow redistribution, fictitious brands.
- Local only: real footage, frames extracted from it, real logos, annotations and models trained on them.
- `data/`, `models/`, `mlruns/` and video files are git-ignored. The Docker context is an allowlist (`.dockerignore`).
- DVC tracks private datasets with a private remote; only `.dvc` pointer files are committed.
- Published results, figures and demo GIFs come from synthetic data only.

## Consequences

Benchmarks in the README are reproducible by anyone from the synthetic generator. Results on real footage are reported as numbers only, without frames.

# 0001. Technology stack

Status: accepted. Date: 2026-12-07.

## Context

Batch post-production pipeline: detect, track, blur, review. Must be reproducible, portable from a laptop to cloud batch jobs, and safe to publish.

## Decision

| Concern | Choice | Reason |
|---|---|---|
| Language, deps | Python 3.12, uv, `pyproject.toml`, `uv.lock` | Fast, locked, one tool for envs and builds. 3.12 has the widest ML wheel support. |
| Video IO | PyAV | Frame-accurate decode and encode, keeps audio and codecs. |
| Baseline detector | OpenCV SIFT + RANSAC homography | No training; sets the bar. |
| Trained detector | RF-DETR (Apache-2.0 sizes) or RT-DETR | Commercial use allowed. See 0002. |
| Pre-labeling | OWLv2 or Grounding DINO | Bootstrap boxes from text prompts. |
| Annotation | CVAT self-hosted, COCO export | Standard, private data stays local. |
| Tracking | ByteTrack via supervision | ID persistence under fast motion. |
| Occlusion | SAM 2, optional | Masks for partly hidden logos. |
| Experiments, data | MLflow, DVC | Traceable runs and datasets. |
| Inference | ONNX + ONNX Runtime (CPU, CUDA) | Portable, no training stack at runtime. |
| Service | FastAPI jobs API + batch worker | Upload, process, download. |
| Config | pydantic-settings, `policy.yaml` | Legal rules as data, not code. |
| Quality | ruff, mypy strict, pytest, pre-commit | Same gates locally and in CI. |
| Containers | Docker multi-stage, non-root, digest-pinned bases | Same runtime everywhere. |
| Cloud | GCP Cloud Run Jobs + GCS, Terraform | Pay per job. Azure Container Apps Jobs as fallback. |
| CI/CD | GitHub Actions pinned by SHA | Supply chain. |

## Consequences

Each library enters `pyproject.toml` only in the phase that uses it. Versions come from `uv.lock`; pre-commit reuses them through local hooks.

# 0002. Licenses

Status: accepted. Date: 2026-12-07.

## Context

The pipeline targets commercial broadcast use. Any dependency, model or weight with a copyleft or platform-bound license can block that.

## Decision

Allowed by default: MIT, BSD, Apache-2.0. LGPL only when dynamically linked and replaceable. AGPL, GPL and platform-bound model licenses are excluded unless a commercial license is bought and recorded in a new ADR.

| Component | License | Note |
|---|---|---|
| RF-DETR, `rfdetr` package (Nano to Large detection) | Apache-2.0 | Install `rfdetr` only, never `rfdetr[plus]`: Atto, Femto, Pico, XL, 2XL are under Roboflow PML 1.0 (self-hosting needs an enterprise license). |
| RT-DETR | Apache-2.0 | Fallback detector. |
| Ultralytics YOLO | AGPL-3.0 | Excluded. |
| Grounding DINO, OWLv2, SAM 2 | Apache-2.0 | Check weight licenses at download. |
| supervision, CVAT, ONNX Runtime | MIT | |
| PyAV | BSD-3-Clause | PyPI wheels (19.0.2) bundle FFmpeg libraries reported as LGPL-3.0+, but also expose `libx264` and `libx265` (GPL). Use LGPL or BSD encoders (`mpeg4`, `libsvtav1`, `libvpx-vp9`, `h264_nvenc`) until a legal review of the wheel build. |
| OpenCV | Apache-2.0 | SIFT patent expired in 2020. |
| MLflow, DVC | Apache-2.0 | |
| PyTorch, torchvision, transformers | BSD-style, Apache-2.0 | |
| OWLv2 weights (`google/owlv2-base-patch16-ensemble`) | Apache-2.0 | |

## Consequences

Every new dependency or model checks this table first. Fine-tuned weights inherit the base model license.

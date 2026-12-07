# Dataset workflow

Real footage and everything derived from it stays in `data/` (git-ignored, see ADR 0003). DVC versions it against a private remote.

## One-time setup

```bash
uv sync --all-groups
uv run dvc remote add -d private <path-or-bucket-you-control>
```

CVAT, self-hosted: follow the [installation guide](https://docs.cvat.ai/docs/administration/basics/installation/) (`docker compose up -d` from a CVAT release tag), then open http://localhost:8080.

## Steps

1. **Extract frames**, one race at a time. Race ids are slugs (`2026-monaco`); they drive the split.
   ```bash
   uv run python -m brandblur.dataset.extract footage/monaco.mp4 --race 2026-monaco --every 25
   uv run dvc add data/frames
   ```
2. **Pre-label** with OWLv2 text prompts (`configs/prelabel.yaml`). Class-agnostic `logo` boxes, threshold tuned for recall.
   ```bash
   uv run dvc repro prelabel
   ```
3. **Correct in CVAT**: create a project with one label per brand plus `logo`; create a task per race with its frames; Actions > Upload annotations > `COCO 1.0` > `data/prelabels.json`. Fix boxes, set the brand label, add misses. Delete boxes on non-policy content.
4. **Export** from CVAT: Export annotations > `COCO 1.0`, save as `data/annotations.json`.
   ```bash
   uv run dvc add data/annotations.json
   ```
5. **Split by race** (70/15/15 by frames, whole races only):
   ```bash
   uv run dvc repro split
   uv run dvc push && git add data/*.dvc dvc.lock && git commit -m "data: ..."
   ```

## Rules

- Never split by frame: neighbouring frames are near duplicates and would leak into test.
- Each split needs at least one race; keep at least 5 races before training.
- Real brand prompts go in `configs/prelabel.local.yaml` (git-ignored), passed with `--config`.

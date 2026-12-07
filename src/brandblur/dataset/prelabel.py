"""Pre-label frames with OWLv2 text queries and write COCO for CVAT.

Boxes are proposals tuned for recall (low threshold); an operator fixes them in CVAT.

Usage: python -m brandblur.dataset.prelabel --frames data/frames --out data/prelabels.json
"""

import argparse
import logging
from pathlib import Path
from typing import Self

import cv2
import numpy as np
import torch
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torchvision.ops import nms
from transformers import Owlv2ForObjectDetection, Owlv2Processor

from brandblur.dataset.coco import BoxLabel, CocoBuilder, save_coco
from brandblur.geometry import Box, Image

log = logging.getLogger(__name__)


class PrelabelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    checkpoint: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$", description="Pinned model commit.")
    threshold: float = Field(gt=0, lt=1)
    nms_iou: float = Field(gt=0, le=1)
    classes: dict[str, list[str]] = Field(min_length=1)
    """Category -> text prompts. Prompts must be unique across categories."""

    @model_validator(mode="after")
    def _unique_prompts(self) -> Self:
        prompts = [p for ps in self.classes.values() for p in ps]
        if len(prompts) != len(set(prompts)) or not all(prompts):
            msg = "prompts must be non-empty and unique across classes"
            raise ValueError(msg)
        return self

    @classmethod
    def load(cls, path: Path) -> Self:
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


class Prelabeler:
    def __init__(self, cfg: PrelabelConfig, device: str) -> None:
        self._cfg = cfg
        self._device = device
        self._prompts = [[p for ps in cfg.classes.values() for p in ps]]
        self._prompt_class = {p: c for c, ps in cfg.classes.items() for p in ps}
        # Safetensors only: never unpickle downloaded weights. from_pretrained returns eval mode.
        self._processor = Owlv2Processor.from_pretrained(cfg.checkpoint, revision=cfg.revision)
        model = Owlv2ForObjectDetection.from_pretrained(
            cfg.checkpoint, revision=cfg.revision, use_safetensors=True
        )
        # transformers wraps .to() with functools.wraps, which mypy reads as unbound.
        self._model = model.to(device)  # type: ignore[arg-type]

    @torch.inference_mode()
    def predict(self, image: Image) -> list[BoxLabel]:
        """Boxes for one BGR frame, class-agnostic NMS across prompts."""
        rgb = np.ascontiguousarray(image[..., ::-1])
        inputs = self._processor(text=self._prompts, images=rgb, return_tensors="pt")
        outputs = self._model(**inputs.to(self._device))
        result = self._processor.post_process_grounded_object_detection(
            outputs=outputs,
            target_sizes=[image.shape[:2]],
            threshold=self._cfg.threshold,
            text_labels=self._prompts,
        )[0]
        keep = nms(result["boxes"], result["scores"], self._cfg.nms_iou).tolist()
        boxes = result["boxes"].cpu().tolist()
        scores = result["scores"].cpu().tolist()
        labels = result["text_labels"]
        return [
            BoxLabel(self._prompt_class[labels[i]], Box(*boxes[i]), float(scores[i])) for i in keep
        ]


def prelabel(frames_dir: Path, cfg: PrelabelConfig, device: str) -> CocoBuilder:
    """Stream frames one at a time; only the COCO records stay in memory."""
    labeler = Prelabeler(cfg, device)
    coco = CocoBuilder(list(cfg.classes))
    paths = sorted(frames_dir.rglob("*.jpg"))
    for n, path in enumerate(paths, start=1):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            msg = f"cannot read {path}"
            raise OSError(msg)
        h, w = image.shape[:2]
        coco.add_image(path.name, w, h, labeler.predict(np.asarray(image, dtype=np.uint8)))
        if n % 100 == 0 or n == len(paths):
            log.info("pre-labeled %d/%d frames", n, len(paths))
    return coco


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames", type=Path, default=Path("data/frames"))
    p.add_argument("--config", type=Path, default=Path("configs/prelabel.yaml"))
    p.add_argument("--out", type=Path, default=Path("data/prelabels.json"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    coco = prelabel(args.frames, PrelabelConfig.load(args.config), args.device)
    save_coco(coco.build(), args.out)


if __name__ == "__main__":
    main()

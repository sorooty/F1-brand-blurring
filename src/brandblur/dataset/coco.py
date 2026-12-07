"""COCO detection format, the exchange format with CVAT."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from pydantic import TypeAdapter

from brandblur.geometry import Box


class CocoImage(TypedDict):
    id: int
    file_name: str
    width: int
    height: int


class CocoAnnotation(TypedDict):
    id: int
    image_id: int
    category_id: int
    bbox: list[float]
    """x, y, width, height."""
    area: float
    iscrowd: int


class CocoCategory(TypedDict):
    id: int
    name: str
    supercategory: str


class Coco(TypedDict):
    images: list[CocoImage]
    annotations: list[CocoAnnotation]
    categories: list[CocoCategory]


_COCO = TypeAdapter(Coco)


@dataclass(frozen=True, slots=True)
class BoxLabel:
    category: str
    box: Box
    score: float


class CocoBuilder:
    """Accumulates images and boxes, assigns 1-based ids like CVAT exports."""

    def __init__(self, categories: Sequence[str]) -> None:
        self._cat_ids = {name: i for i, name in enumerate(categories, start=1)}
        self._coco: Coco = {
            "images": [],
            "annotations": [],
            "categories": [
                {"id": i, "name": n, "supercategory": ""} for n, i in self._cat_ids.items()
            ],
        }

    def add_image(
        self, file_name: str, width: int, height: int, labels: Sequence[BoxLabel]
    ) -> None:
        image_id = len(self._coco["images"]) + 1
        self._coco["images"].append(
            {"id": image_id, "file_name": file_name, "width": width, "height": height}
        )
        anns = self._coco["annotations"]
        for label in labels:
            b = label.box
            anns.append(
                {
                    "id": len(anns) + 1,
                    "image_id": image_id,
                    "category_id": self._cat_ids[label.category],
                    "bbox": [b.x0, b.y0, b.x1 - b.x0, b.y1 - b.y0],
                    "area": b.area,
                    "iscrowd": 0,
                }
            )

    def build(self) -> Coco:
        return self._coco


def load_coco(path: Path) -> Coco:
    """Read and validate a COCO file (it may come from an external tool)."""
    return _COCO.validate_json(path.read_bytes())


def save_coco(coco: Coco, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(coco, indent=1), encoding="utf-8")

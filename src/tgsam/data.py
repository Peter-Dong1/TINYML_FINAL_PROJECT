"""Pair loading, ground-truth masks, and IoU helpers shared by every experiment."""

import json
from functools import lru_cache

import numpy as np
from PIL import Image
from pycocotools.coco import COCO

from .paths import ANNOTATIONS, PAIRS, TEACHER_BOXES, image_path


def load_pairs(split: str) -> list[dict]:
    with open(PAIRS / f"{split}.jsonl") as f:
        return [json.loads(line) for line in f]


def load_image(pair: dict) -> np.ndarray:
    return np.asarray(Image.open(image_path(pair["file_name"], pair["coco_split"])).convert("RGB"))


@lru_cache(maxsize=2)
def _coco(coco_split: str) -> COCO:
    return COCO(str(ANNOTATIONS / f"tabletop_{coco_split}.json"))


def gt_mask(pair: dict) -> np.ndarray:
    """Human-annotated mask (HxW bool) for a positive pair."""
    coco = _coco(pair["coco_split"])
    return coco.annToMask(coco.anns[pair["ann_id"]]).astype(bool)


def load_teacher_boxes(teacher: str, split: str) -> dict[str, dict]:
    """Cached teacher predictions, keyed by pair_id.

    File format: data/teacher_boxes/{teacher}_{split}.jsonl, one line per pair:
        {"pair_id": ..., "box_xyxy": [x0, y0, x1, y1] | null, "score": float | null}
    Boxes are in original-image pixels. `teacher` is e.g. "sam3" or "groundingdino".
    """
    with open(TEACHER_BOXES / f"{teacher}_{split}.jsonl") as f:
        return {r["pair_id"]: r for r in map(json.loads, f)}


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


def box_iou(a, b) -> float:
    """Boxes in xyxy."""
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area = lambda r: max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])  # noqa: E731
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0

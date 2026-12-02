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


class TeacherBoxesError(RuntimeError):
    """A teacher-box cache is missing, empty, malformed or does not cover its split."""


def teacher_boxes_path(teacher: str, split: str, root=None):
    return (root or TEACHER_BOXES) / f"{teacher}_{split}.jsonl"


def read_teacher_file(path) -> tuple[dict[str, dict], list[str]]:
    """Parse a teacher jsonl. Returns (records by pair_id, problems). Never raises on content."""
    recs, problems = {}, []
    with open(path) as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                problems.append(f"line {i}: blank")
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                problems.append(f"line {i}: not valid JSON (truncated write?)")
                continue
            pid = r.get("pair_id")
            if pid in recs:
                problems.append(f"line {i}: duplicate pair_id {pid}")
            box, score = r.get("box_xyxy"), r.get("score")
            if (box is None) != (score is None):
                problems.append(f"line {i}: box_xyxy and score must both be null or both set ({pid})")
            if box is not None and (len(box) != 4 or not all(np.isfinite(box)) or box[2] < box[0] or box[3] < box[1]):
                problems.append(f"line {i}: bad box {box} ({pid})")
            if score is not None and not (np.isfinite(score) and 0.0 <= score <= 1.0):
                problems.append(f"line {i}: score {score} outside [0, 1] ({pid})")
            recs[pid] = r
    return recs, problems


def load_teacher_boxes(teacher: str, split: str, require_complete: bool = True) -> dict[str, dict]:
    """Cached teacher predictions, keyed by pair_id.

    File format: data/teacher_boxes/{teacher}_{split}.jsonl, one line per pair:
        {"pair_id": ..., "box_xyxy": [x0, y0, x1, y1] | null, "score": float | null}
    Boxes are in original-image pixels. `teacher` is e.g. "sam3" or "groundingdino".

    Raises TeacherBoxesError if the file is missing, empty or malformed, or (require_complete)
    does not have exactly one record for every pair of the split. A partial cache would otherwise
    silently shrink the evaluated split (the colab-sam3 branch produced an n_pairs=0 eval) or drop
    every positive from training.
    """
    path = teacher_boxes_path(teacher, split)
    fix = f"run: python experiments/01_grounding_head/scripts/cache_teacher_boxes.py --teacher {teacher} --splits {split}"
    if not path.exists():
        raise TeacherBoxesError(f"{path} does not exist; {fix}")
    if path.stat().st_size == 0:
        raise TeacherBoxesError(f"{path} is EMPTY (0 bytes); {fix}")
    recs, problems = read_teacher_file(path)
    if problems:
        raise TeacherBoxesError(f"{path}: {len(problems)} problem(s), first: {problems[:3]}")
    if require_complete:
        want = {p["pair_id"] for p in load_pairs(split)}
        missing, extra = want - recs.keys(), recs.keys() - want
        if missing or extra:
            raise TeacherBoxesError(
                f"{path}: {len(recs)} records but split '{split}' has {len(want)} pairs "
                f"({len(missing)} missing, e.g. {sorted(missing)[:2]}; {len(extra)} unexpected). "
                f"Finish the cache ({fix}) before using it.")
    return recs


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

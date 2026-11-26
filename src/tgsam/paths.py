"""Canonical locations of data, checkpoints and outputs, relative to the repo root."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
RAW = DATA / "raw"                    # downloaded zips (gitignored)
ANNOTATIONS = DATA / "annotations"    # filtered COCO json (gitignored, regenerable)
PAIRS = DATA / "pairs"                # train/dev/val pair lists (committed)
IMAGES = DATA / "images"              # only the sampled COCO images (gitignored)
TEACHER_BOXES = DATA / "teacher_boxes"  # cached teacher predictions, one jsonl per teacher+split

CHECKPOINTS = ROOT / "checkpoints"
THIRD_PARTY = ROOT / "third_party"
OUTPUTS = ROOT / "outputs"

# The five tabletop categories from the proposal, with their COCO 2017 category ids.
CATEGORIES = {"bottle": 44, "cup": 47, "fork": 48, "spoon": 50, "bowl": 51}
DINING_TABLE_ID = 67  # used only to widen the pool of tabletop images for negatives


def image_path(file_name: str, coco_split: str) -> Path:
    """coco_split is 'train2017' or 'val2017'."""
    return IMAGES / coco_split / file_name

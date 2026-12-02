"""Download pretrained EfficientViT-SAM weights from Hugging Face into checkpoints/.

Usage:
    python experiments/00_data/scripts/download_checkpoints.py [--models l0]
"""

import argparse
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from tgsam.paths import CHECKPOINTS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["l0"], choices=["l0", "l1", "l2", "xl0", "xl1"])
    args = ap.parse_args()
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    for m in args.models:
        path = hf_hub_download("mit-han-lab/efficientvit-sam", f"efficientvit_sam_{m}.pt", local_dir=CHECKPOINTS)
        print(path)


if __name__ == "__main__":
    main()

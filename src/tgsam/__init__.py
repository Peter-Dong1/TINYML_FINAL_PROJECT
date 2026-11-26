"""Text-grounded EfficientViT-SAM (6.5940 final project).

Import `tgsam` BEFORE `torch`: on Apple-silicon Macs EfficientViT uses a bicubic resize that
MPS does not implement, and PyTorch only honours the CPU-fallback flag if it is set before
torch is first imported.
"""

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

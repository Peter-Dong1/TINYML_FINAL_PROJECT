"""Thin wrapper around the frozen EfficientViT-SAM from third_party/efficientvit.

Exposes the two pieces the project needs separately:
  * encode(image)         -> image features F (1, 256, 64, 64), shared with the grounding head
  * decode_box(F, box)    -> mask from a box prompt, via the frozen prompt encoder + mask decoder

Setup:  git clone https://github.com/mit-han-lab/efficientvit third_party/efficientvit
        python experiments/00_data/scripts/download_checkpoints.py
"""

import importlib.util
import os
import sys
import types

import numpy as np
import torch

from .paths import CHECKPOINTS, THIRD_PARTY


def _install_triton_stub() -> None:
    """efficientvit imports triton (CUDA-only) at module load for a fused RMSNorm that SAM
    never uses. On machines without triton (macOS / CPU), pre-register a stand-in for that one
    efficientvit module. (Faking `triton` itself would break torch, which probes for it.)"""
    if importlib.util.find_spec("triton") is not None:
        return
    name = "efficientvit.models.nn.triton_rms_norm"
    stub = types.ModuleType(name)

    class TritonRMSNorm2dFunc:  # noqa: D401 - placeholder
        @staticmethod
        def apply(*args, **kwargs):
            raise RuntimeError("TritonRMSNorm2d needs triton (CUDA); not used by EfficientViT-SAM")

    stub.TritonRMSNorm2dFunc = TritonRMSNorm2dFunc
    stub.__all__ = ["TritonRMSNorm2dFunc"]
    sys.modules[name] = stub


def _import_efficientvit():
    repo = THIRD_PARTY / "efficientvit"
    if not repo.exists():
        raise FileNotFoundError(f"Clone mit-han-lab/efficientvit into {repo}")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    _install_triton_stub()
    from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor
    from efficientvit.sam_model_zoo import create_efficientvit_sam_model
    return create_efficientvit_sam_model, EfficientViTSamPredictor


def default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class FrozenEfficientViTSam:
    def __init__(self, variant: str = "l0", device: torch.device | str | None = None):
        create_model, Predictor = _import_efficientvit()
        ckpt = CHECKPOINTS / f"efficientvit_sam_{variant}.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"{ckpt} missing — run experiments/00_data/scripts/download_checkpoints.py --models {variant}")
        self.device = torch.device(device) if device else default_device()
        if self.device.type == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "1":
            raise RuntimeError("On MPS, import tgsam before torch (or export PYTORCH_ENABLE_MPS_FALLBACK=1)")
        self.model = create_model(f"efficientvit-sam-{variant}", pretrained=True, weight_url=str(ckpt))
        self.model = self.model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.predictor = Predictor(self.model)

    @torch.inference_mode()
    def encode(self, image_rgb: np.ndarray) -> torch.Tensor:
        """image_rgb: HxWx3 uint8. Returns features (1, 256, 64, 64) and caches them for decode."""
        self.predictor.set_image(image_rgb)
        return self.predictor.features

    @torch.inference_mode()
    def decode_box(self, box_xyxy: np.ndarray, multimask: bool = False):
        """Box in original-image pixels (x0, y0, x1, y1), for the image last passed to encode().
        Returns (mask HxW bool, predicted IoU). With multimask=True picks the highest-IoU mask."""
        masks, ious, _ = self.predictor.predict(box=np.asarray(box_xyxy, dtype=np.float32),
                                                multimask_output=multimask)
        k = int(np.argmax(ious))
        return masks[k], float(ious[k])

    def num_params(self) -> dict:
        count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
        return {
            "image_encoder": count(self.model.image_encoder),
            "prompt_encoder": count(self.model.prompt_encoder),
            "mask_decoder": count(self.model.mask_decoder),
            "total": count(self.model),
        }

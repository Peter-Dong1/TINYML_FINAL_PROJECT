"""Latency + params of each component of the SAM 3-head-on-EfficientViT-features approach (batch 1, one
(image, category) query), on the GPU this runs on. Writes results/sam3_head_cost.json.

    python experiments/03_sam3_adapter/scripts/sam3_head_cost.py [--iters 50]
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import tgsam  # noqa: E402,F401

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from tgsam.adapter import Adapter, Sam3Head, autocast, count_params, evit_feats, valid_hw_tensor  # noqa: E402
from tgsam.data import load_image, load_pairs  # noqa: E402
from tgsam.evit import FrozenEfficientViTSam  # noqa: E402
from tgsam.ft import preprocess  # noqa: E402


def timeit(fn, iters, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(1e3 * (time.perf_counter() - t0))
    return {"median_ms": round(float(np.median(ts)), 3), "p90_ms": round(float(np.percentile(ts, 90)), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "sam3_head_cost.json"))
    args = ap.parse_args()

    pair = next(p for p in load_pairs("dev") if p["label"] == 1)
    img_np = load_image(pair)
    H, W = img_np.shape[:2]
    head = Sam3Head("cuda")
    sam = FrozenEfficientViTSam("l0", device="cuda")
    res = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "batch": 1, "image_hw": [H, W],
           "params": {"sam3": head.param_counts(), "efficientvit_sam_l0": sam.num_params()}, "latency": {}}
    L = res["latency"]

    from sam3.model.sam3_image_processor import Sam3Processor
    proc = Sam3Processor(head.model, device="cuda", confidence_threshold=0.0)
    pil = Image.fromarray(img_np)
    with torch.inference_mode():
        # SAM 3 reference: whole set_image (ViT + all neck levels) and full forward_grounding (incl. masks)
        with autocast():
            state = proc.set_image(pil)
        L["sam3_set_image_full_backbone"] = timeit(lambda: _ac(proc.set_image, pil), args.iters)
        x = head.preprocess(torch.nn.functional.interpolate(
            torch.from_numpy(img_np).permute(2, 0, 1)[None].float().cuda(), size=(1008, 1008),
            mode="bilinear", antialias=True).round().clamp(0, 255))
        L["sam3_trunk_plus_neck_level2"] = timeit(lambda: _ac(head.teacher_feats, x), args.iters)
        L["sam3_forward_text_1_prompt"] = timeit(lambda: _ac(head.model.backbone.forward_text, ["cup"], device="cuda"),
                                                 args.iters)
        state["backbone_out"].update(head.model.backbone.forward_text(["cup"], device="cuda"))

        def full_grounding():
            return head.model.forward_grounding(backbone_out=state["backbone_out"], find_input=proc.find_stage,
                                                geometric_prompt=head.model._get_dummy_prompt(), find_target=None)
        L["sam3_forward_grounding_with_seg_head"] = timeit(lambda: _ac(full_grounding), args.iters)

        with autocast():
            feat = head.teacher_feats(x)
        i0 = torch.zeros(1, dtype=torch.long, device="cuda")
        c0 = torch.ones(1, dtype=torch.long, device="cuda")
        L["sam3_detector_head_72x72"] = timeit(lambda: _ac(head.detect, feat, i0, c0), args.iters)
        f64 = torch.nn.functional.interpolate(feat.float(), size=(64, 64), mode="bilinear").to(feat.dtype)
        L["sam3_detector_head_64x64"] = timeit(lambda: _ac(head.detect, f64, i0, c0), args.iters)
        # 5 categories batched in one call (all prompts of an image)
        i5 = torch.zeros(5, dtype=torch.long, device="cuda")
        c5 = torch.arange(5, device="cuda")
        L["sam3_detector_head_72x72_5prompts"] = timeit(lambda: _ac(head.detect, feat, i5, c5), args.iters)

        # EfficientViT-SAM side
        xe, rh, rw = preprocess(pil)
        xe = xe[None].cuda()
        enc = sam.model.image_encoder
        L["evit_l0_encoder_fp32"] = timeit(lambda: enc(xe), args.iters)
        L["evit_l0_encoder_bf16"] = timeit(lambda: _ac(enc, xe), args.iters)
        f, s3, s4 = evit_feats(enc, xe)
        vhw = valid_hw_tensor([(H, W)], "cuda")
        for name, kw in {"adapter_default": {}, "adapter_noattn": {"n_attn": 0}}.items():
            ad = Adapter(**kw).cuda().eval()
            res["params"][name] = count_params(ad)
            L[f"{name}_fp32"] = timeit(lambda: ad(f, s3, s4, vhw), args.iters)
            L[f"{name}_bf16"] = timeit(lambda: _ac(ad, f, s3, s4, vhw), args.iters)
        sam.encode(img_np)
        box = np.array(pair["bbox_xyxy"], dtype=np.float32)
        L["evit_prompt_enc_mask_decoder"] = timeit(lambda: sam.decode_box(box), args.iters)

    m = {k: v["median_ms"] for k, v in L.items()}
    res["pipeline_estimate_ms"] = {
        "evit_encoder_fp32": m["evit_l0_encoder_fp32"], "adapter_bf16": m["adapter_default_bf16"],
        "sam3_head_72_bf16": m["sam3_detector_head_72x72"], "evit_mask_decoder": m["evit_prompt_enc_mask_decoder"],
        "total": round(m["evit_l0_encoder_fp32"] + m["adapter_default_bf16"] + m["sam3_detector_head_72x72"]
                       + m["evit_prompt_enc_mask_decoder"], 2),
        "reference": {"old_system_ms": 9.5, "sam3_ms": 75.7, "note": "references measured on L40S"}}
    Path(args.out).parent.mkdir(exist_ok=True, parents=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def _ac(fn, *a, **k):
    with autocast():
        return fn(*a, **k)


if __name__ == "__main__":
    main()

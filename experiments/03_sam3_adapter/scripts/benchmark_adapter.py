"""End-to-end latency / peak memory / params of EViT-SAM L0 + adapter + frozen SAM 3 detector head, with the
protocol of experiments/02_detr_decoder/scripts/benchmark_ft.py (results/benchmark_ft_cuda_l40s.json): first N val positives, batch 1,
5 warm-up queries, CUDA-synced wall time per query, median / p90, torch.cuda.max_memory_allocated.

One query = image (uint8 numpy) -> EfficientViT-SAM L0 encoder (SAM predictor, incl. resize / normalise;
stage3/4 captured by a forward hook) -> adapter -> SAM 3 prompt/geometry encoding + fusion encoder + DETR
decoder + dot-product scoring + presence (text features cached once per category; text encoder offline) ->
top box -> frozen EViT-SAM prompt encoder + mask decoder.

Precision variants:
  fp32        : everything fp32, TF32 matmul/cudnn OFF (same as run A's benchmark)
  tf32        : fp32 weights/activations, TF32 matmuls allowed (what Sam3Head enables by default)
  bf16_autocast: encoder + mask decoder fp32 (bf16 encoder is slower, sam3_head_cost.json), adapter + SAM 3
                head under bf16 autocast (= the evaluation configuration)
Plus "5 prompts per image" (all 5 categories: encoder + adapter once, head batched over 5 prompts, 5 mask
decodes), reported per image and per query, and a per-stage breakdown.

Writes results/benchmark_adapter_cuda_<tag>.json.
    python experiments/03_sam3_adapter/scripts/benchmark_adapter.py --run main --tag l40s
"""

import argparse
import contextlib
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import tgsam  # noqa: E402,F401

import torch  # noqa: E402

sys.path.insert(0, str(ROOT / "experiments/01_grounding_head/scripts"))  # shared timing helpers
from benchmark import peak_mem_gb, reset_mem, time_it  # noqa: E402
from tgsam.adapter import Adapter, Sam3Head, StageHook, autocast, count_params, top_box, valid_hw_tensor  # noqa: E402
from tgsam.data import load_image, load_pairs  # noqa: E402
from tgsam.distill import CATS  # noqa: E402
from tgsam.evit import FrozenEfficientViTSam  # noqa: E402
from tgsam.paths import OUTPUTS  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"


def set_tf32(on):
    torch.backends.cuda.matmul.allow_tf32 = on
    torch.backends.cudnn.allow_tf32 = on


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main", help="outputs/runs_adapter/<run>/last.pt (weights do not change latency)")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--tag", default="l40s")
    args = ap.parse_args()
    d = torch.device("cuda")
    path = RESULTS / f"benchmark_adapter_cuda_{args.tag}.json"

    pairs = [p for p in load_pairs("val") if p["label"] == 1][: args.n]
    imgs = {p["pair_id"]: load_image(p) for p in pairs}
    ims5 = list({p["image_id"]: p for p in pairs}.values())          # distinct images for the 5-prompt test

    head = Sam3Head("cuda")
    sam = FrozenEfficientViTSam("l0", device="cuda")
    hook = StageHook(sam.model.image_encoder)
    ck = torch.load(OUTPUTS / "runs_adapter" / args.run / "last.pt", map_location="cuda", weights_only=False)
    a = ck["args"]
    adapter = Adapter(n_conv=a["n_conv"], n_attn=a["n_attn"], use_stages=not a["no_stages"]).cuda().eval()
    adapter.load_state_dict(ck["adapter"])
    del ck
    # free what the deployed system does not hold: SAM 3 ViT trunk, unused neck levels, text encoder, seg head
    m = head.model
    pc = head.param_counts()
    m.backbone.vision_backbone.trunk = None
    m.backbone.language_backbone = None
    if getattr(m, "inst_interactive_predictor", None) is not None:
        m.inst_interactive_predictor = None
    if getattr(m.backbone.vision_backbone, "sam2_convs", None) is not None:
        m.backbone.vision_backbone.sam2_convs = None
    torch.cuda.empty_cache()
    text_bf16, text_fp32 = head.text_feats, head.text_feats.float()
    evit_p = sam.num_params()
    params = {"efficientvit_sam_l0_total": evit_p["total"], "efficientvit_sam_l0_encoder": evit_p["image_encoder"],
              "efficientvit_sam_l0_prompt_enc_mask_dec": evit_p["prompt_encoder"] + evit_p["mask_decoder"],
              "adapter": count_params(adapter), "sam3_detector_head_used": pc["detector_head_used"],
              "sam3_detector_head_breakdown": {k: pc[k] for k in ("geometry_encoder", "fusion_encoder", "detr_decoder",
                                                                  "dot_prod_scoring")},
              "sam3_text_encoder_offline": pc["text_encoder"]}
    params["total_on_device"] = (params["efficientvit_sam_l0_total"] + params["adapter"]
                                 + params["sam3_detector_head_used"])

    out = {"device": "cuda", "gpu": torch.cuda.get_device_name(), "machine": platform.machine(),
           "torch": torch.__version__, "n_queries": len(pairs), "n_images_5prompt": len(ims5), "batch": 1,
           "protocol": "experiments/02_detr_decoder/scripts/benchmark_ft.py: first N val positives, 5 warm-up, cuda-synced wall time per query, "
                       "median/p90; peak_mem_gb = max_memory_allocated incl. resident weights (EViT-SAM L0 + adapter "
                       "+ SAM 3 detector modules; SAM 3 trunk and text encoder freed)",
           "run": args.run, "params": params, "variants": {},
           "reference_l40s": {"run_A_ft_decoder_ms": 11.73, "old_head_ms": 9.09, "sam3_ms": 75.7,
                              "gdino_evitsam_ms": 58.2, "source": "results/benchmark_ft_cuda_l40s.json + final_ref"}}

    for name, tf32, bf16 in (("fp32", False, False), ("tf32", True, False), ("bf16_autocast", True, True)):
        set_tf32(tf32)
        head._pos = None
        head.text_feats = text_bf16 if bf16 else text_fp32
        ctx = autocast if bf16 else contextlib.nullcontext
        res = {"tf32": tf32, "adapter_and_head_bf16_autocast": bf16}
        try:
            @torch.inference_mode()
            def query(p):
                H, W = p["height"], p["width"]
                f = sam.encode(imgs[p["pair_id"]])
                with ctx():
                    feat = adapter(f, hook.s3, hook.s4, valid_hw_tensor([(H, W)], d))
                    det = head.detect(feat, torch.zeros(1, dtype=torch.long, device=d),
                                      torch.tensor([CATS.index(p["category"])], device=d))
                box, _ = top_box(det, 0, W, H)
                sam.decode_box(box)

            reset_mem(d)
            res.update(time_it(query, pairs, d))
            res["peak_mem_gb"] = peak_mem_gb(d)

            # per-stage breakdown (inputs cached per pair)
            cache = {}
            with torch.inference_mode():
                for p in pairs:
                    f = sam.encode(imgs[p["pair_id"]])
                    vhw = valid_hw_tensor([(p["height"], p["width"])], d)
                    with ctx():
                        feat = adapter(f, hook.s3, hook.s4, vhw)
                    cache[p["pair_id"]] = (f.clone(), hook.s3.clone(), hook.s4.clone(), vhw, feat.clone())

            @torch.inference_mode()
            def st_adapter(p):
                f, s3, s4, vhw, _ = cache[p["pair_id"]]
                with ctx():
                    adapter(f, s3, s4, vhw)

            @torch.inference_mode()
            def st_head(p):
                feat = cache[p["pair_id"]][4]
                with ctx():
                    det = head.detect(feat, torch.zeros(1, dtype=torch.long, device=d),
                                      torch.tensor([CATS.index(p["category"])], device=d))
                top_box(det, 0, p["width"], p["height"])

            enc_t = time_it(lambda p: sam.encode(imgs[p["pair_id"]]), pairs, d)
            ad_t = time_it(st_adapter, pairs, d)
            hd_t = time_it(st_head, pairs, d)
            sam.encode(imgs[pairs[0]["pair_id"]])
            box0 = [10.0, 10.0, 200.0, 200.0]
            md_t = time_it(lambda p: sam.decode_box(box0), pairs, d)
            res["breakdown_median_ms"] = {"evit_encoder": enc_t["median_ms"], "adapter": ad_t["median_ms"],
                                          "sam3_head_incl_top_box": hd_t["median_ms"],
                                          "prompt_enc+mask_decoder": md_t["median_ms"]}
            del cache

            # 5 prompts per image: shared encoder + adapter, head batched over the 5 categories, 5 mask decodes
            @torch.inference_mode()
            def five(p):
                H, W = p["height"], p["width"]
                f = sam.encode(imgs[p["pair_id"]])
                with ctx():
                    feat = adapter(f, hook.s3, hook.s4, valid_hw_tensor([(H, W)], d))
                    det = head.detect(feat, torch.zeros(5, dtype=torch.long, device=d), torch.arange(5, device=d))
                for k in range(5):
                    box, _ = top_box(det, k, W, H)
                    sam.decode_box(box)

            reset_mem(d)
            t5 = time_it(five, ims5, d)
            res["five_prompts_per_image"] = {
                "per_image_median_ms": t5["median_ms"], "per_image_p90_ms": t5["p90_ms"],
                "per_query_median_ms": round(t5["median_ms"] / 5, 2), "peak_mem_gb": peak_mem_gb(d)}
        except Exception as e:  # noqa: BLE001
            res["error"] = f"{type(e).__name__}: {e}"
        out["variants"][name] = res
        print(name, json.dumps(res), flush=True)

    RESULTS.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

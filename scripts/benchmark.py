"""Efficiency benchmark (proposal §4.3): end-to-end latency, peak memory, parameters.

One text-prompted query = (image, category) -> mask, batch 1, fp32, same device for every system:

  ours            EfficientViT-SAM image encoder -> grounding head -> prompt enc + mask decoder
                  (category embedding precomputed; CLIP text-encoder cost reported separately)
  groundingdino   Grounding DINO (image + text) -> EfficientViT-SAM encoder -> prompt enc + decoder
  sam3            SAM 3 image + text -> its own mask (needs the gated weights; CUDA recommended)

Peak memory: torch.cuda.max_memory_allocated on CUDA; on MPS the driver-allocated memory after
the run (an upper bound, includes the caching allocator); not measured on CPU.
Final numbers for the report should come from one CUDA GPU for all systems.

Writes results/benchmark_<device>.json.

Usage:
    python scripts/benchmark.py --systems ours groundingdino [--device cuda] [--n 50]
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import tgsam  # noqa: E402,F401

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from tgsam.data import load_image, load_pairs  # noqa: E402
from tgsam.evit import FrozenEfficientViTSam, default_device  # noqa: E402
from tgsam.features import load_text_embeddings  # noqa: E402
from tgsam.head import GroundingHead, count_params, valid_grid  # noqa: E402
from tgsam.paths import DATA, OUTPUTS, image_path  # noqa: E402

RESULTS = ROOT / "results"


def sync(d):
    if d.type == "cuda":
        torch.cuda.synchronize()
    elif d.type == "mps":
        torch.mps.synchronize()


def reset_mem(d):
    if d.type == "cuda":
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    elif d.type == "mps":
        torch.mps.empty_cache()


def peak_mem_gb(d):
    if d.type == "cuda":
        return round(torch.cuda.max_memory_allocated() / 1e9, 3)
    if d.type == "mps":
        return round(torch.mps.driver_allocated_memory() / 1e9, 3)
    return None


def time_it(fn, pairs, d, warmup=5):
    for p in pairs[:warmup]:
        fn(p)
    ts = []
    for p in pairs:
        sync(d); t0 = time.perf_counter(); fn(p); sync(d)
        ts.append(1e3 * (time.perf_counter() - t0))
    return {"median_ms": round(float(np.median(ts)), 2), "p90_ms": round(float(np.percentile(ts, 90)), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", default=["ours", "groundingdino"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--run", default="human", help="head run to load for 'ours'")
    ap.add_argument("--n", type=int, default=50)
    args = ap.parse_args()
    d = torch.device(args.device) if args.device else default_device()

    pairs = [p for p in load_pairs("val") if p["label"] == 1][: args.n]
    imgs = {p["pair_id"]: load_image(p) for p in pairs}
    out = {"device": str(d), "machine": platform.machine(), "torch": torch.__version__, "n_queries": len(pairs),
           "batch": 1, "precision": "fp32", "systems": {}}
    if d.type == "cuda":
        out["gpu"] = torch.cuda.get_device_name()
    text_meta = json.loads((DATA / "text_embeddings" / "clip_vitb32_laion.json").read_text())

    sam = FrozenEfficientViTSam("l0", device=d)
    evit_params = sam.num_params()["total"]

    if "ours" in args.systems:
        ckpt = torch.load(OUTPUTS / "runs" / args.run / "head.pt", map_location=d, weights_only=False)
        head = GroundingHead(d=ckpt["args"]["d"]).to(d).eval()
        head.load_state_dict(ckpt["state_dict"])
        tidx, temb = load_text_embeddings(center=not ckpt["args"].get("no_center_text", False))
        temb = temb.to(d)

        @torch.inference_mode()
        def ours(p):
            H, W = p["height"], p["width"]
            f = sam.encode(imgs[p["pair_id"]])
            o = head(f.float(), temb[tidx[p["category"]]][None], torch.tensor([valid_grid(H, W)], device=d))
            sam.decode_box((o["box"][0] * max(H, W)).tolist())

        reset_mem(d)
        out["systems"]["ours"] = {**time_it(ours, pairs, d), "peak_mem_gb": peak_mem_gb(d),
                                  "params_total": evit_params + count_params(head),
                                  "params_added_by_head": count_params(head),
                                  "text_encoder_params_offline": text_meta["text_encoder_params"],
                                  "text_encoder_ms_per_new_category_cpu": text_meta["text_encoder_latency_ms_cpu"]}

    if "groundingdino" in args.systems:
        from cache_teacher_boxes import GroundingDinoTeacher
        gd = GroundingDinoTeacher(d, per_category=True)
        pil = {k: Image.fromarray(v) for k, v in imgs.items()}

        @torch.inference_mode()
        def gdino(p):
            gd.set_image(pil[p["pair_id"]])
            box = gd.query(p["category"])[0]
            sam.encode(imgs[p["pair_id"]])
            sam.decode_box(box)

        reset_mem(d)
        out["systems"]["groundingdino+efficientvit_sam"] = {
            **time_it(gdino, pairs, d), "peak_mem_gb": peak_mem_gb(d),
            "params_total": evit_params + sum(x.numel() for x in gd.model.parameters())}
        del gd

    if "sam3" in args.systems:
        from cache_teacher_boxes import Sam3Teacher
        s3 = Sam3Teacher(d)
        pil = {k: Image.fromarray(v) for k, v in imgs.items()}

        def sam3(p):
            s3.set_image(pil[p["pair_id"]])
            s3.query(p["category"])

        reset_mem(d)
        out["systems"]["sam3"] = {**time_it(sam3, pairs, d), "peak_mem_gb": peak_mem_gb(d),
                                  "params_total": sum(x.numel() for x in s3.proc.model.parameters())}

    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"benchmark_{d.type}.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

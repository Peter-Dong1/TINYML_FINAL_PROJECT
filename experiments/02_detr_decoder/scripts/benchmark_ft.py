"""Latency / peak memory / params of the fine-tune-track system, with exactly the protocol of
experiments/01_grounding_head/scripts/benchmark.py (results/final_ref/benchmark_cuda.json): first N val positives, batch 1, fp32,
5 warm-up queries, per-query wall time with CUDA sync, median / p90 ms, torch.cuda.max_memory_allocated.

One query = image (uint8 numpy) -> EfficientViT-SAM L0 encoder (via the SAM predictor, incl. resize /
normalise) -> GroundingDecoder (CLIP category embedding precomputed) -> top box -> frozen prompt encoder +
mask decoder. The old 527K head ("ours" in benchmark.py) is re-timed in the same process on the same GPU
for a like-for-like comparison, plus a per-stage breakdown (encoder / grounding / mask decode).

Writes results/benchmark_ft_<device>[_<tag>].json.

Usage:
    python experiments/02_detr_decoder/scripts/benchmark_ft.py --run A --tag l40s [--old-head ~/TINYML_FINAL_PROJECT_final/outputs/runs/sam3/head.pt]
"""

import argparse
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import tgsam  # noqa: E402,F401

import torch  # noqa: E402

sys.path.insert(0, str(ROOT / "experiments/01_grounding_head/scripts"))  # shared timing helpers
from benchmark import peak_mem_gb, reset_mem, sync, time_it  # noqa: E402,F401
from tgsam.data import load_image, load_pairs  # noqa: E402
from tgsam.features import load_text_embeddings  # noqa: E402
from tgsam.ft import count_params, load_ft_system  # noqa: E402
from tgsam.head import GroundingHead, valid_grid  # noqa: E402
from tgsam.paths import DATA, OUTPUTS  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="A", help="outputs/runs_ft/<run> (weights do not change latency)")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--old-head", default=str(Path.home() / "TINYML_FINAL_PROJECT_final/outputs/runs/sam3/head.pt"),
                    help="old 527K head checkpoint to re-time in the same process ('' to skip)")
    args = ap.parse_args()
    d = torch.device(args.device)
    path = RESULTS / (f"benchmark_ft_{d.type}" + (f"_{args.tag}" if args.tag else "") + ".json")

    pairs = [p for p in load_pairs("val") if p["label"] == 1][: args.n]
    imgs = {p["pair_id"]: load_image(p) for p in pairs}
    out = {"device": str(d), "machine": platform.machine(), "torch": torch.__version__, "n_queries": len(pairs),
           "batch": 1, "precision": "fp32", "protocol": "experiments/01_grounding_head/scripts/benchmark.py (final): val positives, 5 warm-up, "
           "cuda-synced wall time per query, median/p90", "systems": {}}
    if d.type == "cuda":
        out["gpu"] = torch.cuda.get_device_name()
    text_meta = json.loads((DATA / "text_embeddings" / "clip_vitb32_laion.json").read_text())

    system, ckpt = load_ft_system(OUTPUTS / "runs_ft" / args.run, device=d)
    sam = system.sam
    evit_params = sam.num_params()["total"]
    n_dec = count_params(system.dec)

    @torch.inference_mode()
    def ft(p):
        f, s1 = system.encode(imgs[p["pair_id"]])
        boxes, _ = system.query(f, s1, p["height"], p["width"], [p["category"]])
        sam.decode_box(boxes[0])

    reset_mem(d)
    out["systems"]["ft_decoder"] = {
        **time_it(ft, pairs, d), "peak_mem_gb": peak_mem_gb(d), "params_total": evit_params + n_dec,
        "params_added_by_decoder": n_dec, "run": args.run, "encoder_finetuned": ckpt.get("encoder") is not None,
        "use_hr": not ckpt["args"]["no_hr"], "text_encoder_params_offline": text_meta["text_encoder_params"],
        "text_encoder_ms_per_new_category_cpu": text_meta["text_encoder_latency_ms_cpu"], "precision": "fp32"}

    # per-stage breakdown (features cached per pair, same protocol)
    feats = {}
    for p in pairs:
        f, s1 = system.encode(imgs[p["pair_id"]])
        feats[p["pair_id"]] = (f.clone(), s1.clone())
    enc_t = time_it(lambda p: system.encode(imgs[p["pair_id"]]), pairs, d)
    dec_t = time_it(lambda p: system.query(*feats[p["pair_id"]], p["height"], p["width"], [p["category"]]), pairs, d)
    sam.encode(imgs[pairs[0]["pair_id"]])
    box0 = [10.0, 10.0, 200.0, 200.0]
    md_t = time_it(lambda p: sam.decode_box(box0), pairs, d)
    out["systems"]["ft_decoder"]["breakdown_median_ms"] = {
        "encoder": enc_t["median_ms"], "grounding_decoder": dec_t["median_ms"], "prompt_enc+mask_decoder": md_t["median_ms"]}

    if args.old_head and Path(args.old_head).exists():
        ck = torch.load(args.old_head, map_location=d, weights_only=False)
        head = GroundingHead(d=ck["args"]["d"]).to(d).eval()
        head.load_state_dict(ck["state_dict"])
        tidx, temb = load_text_embeddings(center=not ck["args"].get("no_center_text", False))
        temb = temb.to(d)

        @torch.inference_mode()
        def old(p):
            H, W = p["height"], p["width"]
            f = sam.encode(imgs[p["pair_id"]])
            o = head(f.float(), temb[tidx[p["category"]]][None], torch.tensor([valid_grid(H, W)], device=d))
            sam.decode_box((o["box"][0] * max(H, W)).tolist())

        reset_mem(d)
        out["systems"]["old_head_same_process"] = {
            **time_it(old, pairs, d), "peak_mem_gb": peak_mem_gb(d), "params_total": evit_params + count_params(head),
            "params_added_by_head": count_params(head), "checkpoint": args.old_head, "precision": "fp32",
            "note": "encoder runs with the stage1 forward hook of FTSystem attached (negligible)"}
    out["note"] = ("peak_mem_gb includes resident weights (EViT-SAM L0 + decoder/head); reference: "
                   "results/final_ref/benchmark_cuda.json (old head 9.54 ms median on L40S)")
    RESULTS.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

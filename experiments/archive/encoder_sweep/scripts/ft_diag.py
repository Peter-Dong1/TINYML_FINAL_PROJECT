"""Diagnostics for the encoder fine-tuning collapse (experiments/archive/encoder_sweep/README.md).

1. Scale of the encoder output F (256x64x64) on train images: mean, variance, mean square, per-channel
   variance -- to interpret the feature-MSE numbers in the logs.
2. Run B's fine-tuned encoder vs the original: MSE / normalised MSE / 1-cos of F, and the relative weight
   change per encoder module.
3. Gradient norm per encoder module for one batch through A's trained decoder (the size of the encoder
   gradient at unfreeze, and where it lives).

    python experiments/archive/encoder_sweep/scripts/ft_diag.py --a-ckpt outputs/runs_ft/sweep_init/A_best.pt --b-ckpt outputs/runs_ft/B/last.pt
Writes results/ft_diag.json.
"""

import argparse
import copy
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/02_detr_decoder/scripts"))  # train_ft
import tgsam  # noqa: E402,F401

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from tgsam.distill import CATS  # noqa: E402
from tgsam.evit import FrozenEfficientViTSam  # noqa: E402
from tgsam.features import load_text_embeddings  # noqa: E402
from tgsam.ft import GroundingDecoder, decoder_losses, encode_parts  # noqa: E402
from train_ft import TrainSet, build_train, collate, epoch_items  # noqa: E402


def module_key(name):
    parts = name.split(".")
    if parts[0] == "backbone" and parts[1] == "stages":
        return f"backbone.stage{parts[2]}"
    return parts[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-ckpt", required=True)
    ap.add_argument("--b-ckpt", default="")
    ap.add_argument("--batches", type=int, default=4)
    ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args()
    targs = argparse.Namespace(labels="sam3", pos_thr=0.5, second_max=0.3, neg_max=0.1, max_pos=2,
                               neg_img_frac=0.3, aug=False, min_scale=0.7)
    train, _ = build_train(targs)
    items = epoch_items(train, targs, random.Random(123))[: a.batches * a.bs]
    loader = torch.utils.data.DataLoader(TrainSet(items, targs, seed=1), batch_size=a.bs, collate_fn=collate,
                                         num_workers=8)
    sam = FrozenEfficientViTSam("l0")
    dev = sam.device
    enc0 = sam.model.image_encoder.eval()
    out = {}

    encb = None
    if a.b_ckpt:
        ckb = torch.load(a.b_ckpt, map_location=dev, weights_only=False)
        encb = copy.deepcopy(enc0)
        encb.load_state_dict(ckb["encoder"])
        encb.eval()
        num, den = defaultdict(float), defaultdict(float)
        sd0 = dict(enc0.named_parameters())
        for n, p in encb.named_parameters():
            k = module_key(n)
            num[k] += (p - sd0[n]).pow(2).sum().item(); den[k] += sd0[n].pow(2).sum().item()
        out["B_rel_weight_change"] = {k: round((num[k] / den[k]) ** 0.5, 5) for k in num}
        out["B_ckpt_epoch"] = ckb.get("epoch")

    stats = defaultdict(list)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for xs, *_ in loader:
            xs = xs.to(dev)
            f0, _ = encode_parts(enc0, xs)
            f0 = f0.float()
            stats["mean"].append(f0.mean().item()); stats["var"].append(f0.var().item())
            stats["mean_sq"].append(f0.pow(2).mean().item())
            stats["chan_var_mean"].append(f0.var(dim=(0, 2, 3)).mean().item())
            stats["abs_max"].append(f0.abs().max().item())
            stats["loc_norm_mean"].append(f0.norm(dim=1).mean().item())
            if encb is not None:
                fb, _ = encode_parts(encb, xs)
                fb = fb.float()
                mse = F.mse_loss(fb, f0).item()
                stats["B_mse"].append(mse); stats["B_nmse"].append(mse / f0.var().item())
                stats["B_1mcos"].append(1 - F.cosine_similarity(fb, f0, dim=1).mean().item())
    out["F_stats"] = {k: round(sum(v) / len(v), 6) for k, v in stats.items()}
    print(json.dumps(out, indent=1), flush=True)

    # gradient per module through A's decoder
    ck = torch.load(a.a_ckpt, map_location=dev, weights_only=False)
    ar = ck["args"]
    dec = GroundingDecoder(d=ar["d"], n_queries=ar["queries"], n_layers=ar["layers"], use_hr=not ar["no_hr"]).to(dev)
    dec.load_state_dict(ck["decoder"]); dec.train()
    text_idx, text_emb = load_text_embeddings(center=True)
    text_emb = text_emb.to(dev)
    w = {"l1": 5.0, "giou": 2.0, "cls": 2.0, "pres": 1.0, "prop": 1.0}
    enc = sam.model.image_encoder
    for p in enc.parameters():
        p.requires_grad_(True)
    gsq, gf = defaultdict(float), []
    gdec = []
    for xs, idx, hw, box, pres, pos, cat in loader:
        xs, idx, hw = xs.to(dev), idx.to(dev), hw.to(dev)
        box, pres, pos, cat = box.to(dev), pres.to(dev), pos.to(dev), cat.to(dev)
        enc.zero_grad(set_to_none=True); dec.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f, s1 = encode_parts(enc, xs)
            f.retain_grad()
            o = dec(f, s1, text_emb[cat], idx, hw)
            loss, _, _ = decoder_losses(o, box, pos, pres, w)
        loss.backward()
        gf.append(f.grad.float().norm().item())
        gdec.append(torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in dec.parameters()
                                                          if p.grad is not None])).item())
        for n, p in enc.named_parameters():
            if p.grad is not None:
                gsq[module_key(n)] += p.grad.float().pow(2).sum().item() / a.batches
    out["grad_norm_dec"] = round(sum(gdec) / len(gdec), 3)
    out["grad_norm_wrt_F"] = round(sum(gf) / len(gf), 4)
    out["grad_norm_enc_per_module"] = {k: round(v ** 0.5, 3) for k, v in gsq.items()}
    out["grad_norm_enc_total"] = round(sum(gsq.values()) ** 0.5, 3)
    # the largest individual parameter gradients
    top = sorted(((p.grad.float().norm().item(), n) for n, p in enc.named_parameters() if p.grad is not None),
                 reverse=True)[:10]
    out["top_param_grads_last_batch"] = [[n, round(g, 2)] for g, n in top]
    print(json.dumps(out, indent=1), flush=True)
    (Path(__file__).resolve().parents[1] / "results" / "ft_diag.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

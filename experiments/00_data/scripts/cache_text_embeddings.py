"""Embed the category names once with a frozen CLIP text encoder.

The grounding head only ever sees these five vectors, so they are computed once and
committed (data/text_embeddings/{name}.json). The script also records the text encoder's
parameter count and per-prompt latency for the efficiency table.

Default model: laion/CLIP-ViT-B-32-laion2B-s34B-b79K (CLIP ViT-B/32 architecture, ships
safetensors; openai/clip-vit-base-patch32 only ships a pickle .bin, which transformers
refuses to load with torch < 2.6).

Usage:
    python experiments/00_data/scripts/cache_text_embeddings.py [--model laion/CLIP-ViT-B-32-laion2B-s34B-b79K]
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import tgsam  # noqa: E402,F401

import torch  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from transformers import CLIPTextModelWithProjection, CLIPTokenizer  # noqa: E402

from tgsam.paths import CATEGORIES, CHECKPOINTS, DATA  # noqa: E402

TEMPLATES = ["a photo of a {}.", "a photo of the {}.", "a {} on a table.", "{}"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="laion/CLIP-ViT-B-32-laion2B-s34B-b79K")
    ap.add_argument("--name", default="clip_vitb32_laion")
    args = ap.parse_args()

    local = snapshot_download(args.model, local_dir=CHECKPOINTS / args.name,
                              allow_patterns=["*.json", "*.txt", "model.safetensors"])
    tok = CLIPTokenizer.from_pretrained(local)
    model = CLIPTextModelWithProjection.from_pretrained(local, use_safetensors=True).eval()
    n_params = sum(p.numel() for p in model.parameters())

    out = {"model": args.model, "templates": TEMPLATES, "text_encoder_params": n_params, "embeddings": {}}
    with torch.inference_mode():
        for name in CATEGORIES:
            prompts = [t.format(name) for t in TEMPLATES]
            e = model(**tok(prompts, padding=True, return_tensors="pt")).text_embeds
            e = torch.nn.functional.normalize(e, dim=-1).mean(0)
            out["embeddings"][name] = torch.nn.functional.normalize(e, dim=0).tolist()

        x = tok(["a photo of a spoon."], return_tensors="pt")
        for _ in range(5):
            model(**x)
        t0 = time.perf_counter()
        for _ in range(50):
            model(**x)
        out["text_encoder_latency_ms_cpu"] = round(1e3 * (time.perf_counter() - t0) / 50, 2)

    dst = DATA / "text_embeddings" / f"{args.name}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out))
    print(f"wrote {dst}; dim={len(out['embeddings']['cup'])}, text encoder params={n_params:,}, "
          f"cpu latency/prompt={out['text_encoder_latency_ms_cpu']} ms")


if __name__ == "__main__":
    main()

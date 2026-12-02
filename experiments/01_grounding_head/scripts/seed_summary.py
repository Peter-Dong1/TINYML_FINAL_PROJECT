"""Mean ± std over training seeds for each head, from results/eval_head_<name>[_s<k>]_val.json.

Seed 0 is the canonical run (plain name, e.g. eval_head_sam3_val.json); other seeds carry a
suffix (eval_head_sam3_s1_val.json). Writes results/seed_summary.json, which make_figures.py uses
for error bars.

    python experiments/01_grounding_head/scripts/seed_summary.py --heads human groundingdino human_matched sam3 human_matched_sam3
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RESULTS = Path(__file__).resolve().parents[1] / "results"


def metrics(ev):
    p, s = ev["positives"], ev["by_size"]
    return {"e2e_mIoU": p["e2e_mIoU"], "small_e2e_mIoU": s["small"]["e2e_mIoU"],
            "medium_large_e2e_mIoU": s["medium+large"]["e2e_mIoU"], "box_mIoU": p["box_mIoU"],
            "presence_f1": ev["presence"]["f1"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", nargs="+", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--min-seeds", type=int, default=1)
    args = ap.parse_args()
    out = {}
    for h in args.heads:
        files = {0: RESULTS / f"eval_head_{h}_{args.split}.json"}
        for f in RESULTS.glob(f"eval_head_{h}_s*_{args.split}.json"):
            m = re.fullmatch(rf"eval_head_{re.escape(h)}_s(\d+)_{args.split}\.json", f.name)
            if m:
                files[int(m.group(1))] = f
        files = {k: f for k, f in sorted(files.items()) if f.exists()}
        if len(files) < args.min_seeds:
            raise SystemExit(f"ERROR: {h}: only {len(files)} seed(s) found, need {args.min_seeds}")
        per_seed = {k: metrics(json.loads(f.read_text())) for k, f in files.items()}
        keys = next(iter(per_seed.values())).keys()
        out[h] = {"seeds": sorted(per_seed), "per_seed": per_seed,
                  "mean": {k: round(float(np.mean([v[k] for v in per_seed.values()])), 4) for k in keys},
                  "std": {k: round(float(np.std([v[k] for v in per_seed.values()], ddof=1)), 4)
                          if len(per_seed) > 1 else 0.0 for k in keys}}
        m, s = out[h]["mean"], out[h]["std"]
        print(f"{h:22s} seeds {out[h]['seeds']}  e2e {m['e2e_mIoU']:.3f} ± {s['e2e_mIoU']:.3f}  "
              f"small {m['small_e2e_mIoU']:.3f} ± {s['small_e2e_mIoU']:.3f}  box {m['box_mIoU']:.3f} ± {s['box_mIoU']:.3f}")
    (RESULTS / "seed_summary.json").write_text(json.dumps(out, indent=2))
    print("wrote", RESULTS / "seed_summary.json")


if __name__ == "__main__":
    main()

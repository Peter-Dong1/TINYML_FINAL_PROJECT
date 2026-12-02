"""Table of every full-distillation head (results/eval_head_fd_*_val.json) -> results/distill_summary.json.

Groups seeds (mean ± std where more than one) by (labels, size, tag).

    python experiments/archive/full_distill/scripts/distill_summary.py
"""

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
RESULTS = Path(__file__).resolve().parents[1] / "results"
NAME = re.compile(r"eval_head_fd_(sam3|coco)_(\d+)k(_[a-z]+)?(?:_s(\d+))?_val\.json")


def main():
    groups = defaultdict(list)
    for f in sorted(RESULTS.glob("eval_head_fd_*_val.json")):
        m = NAME.fullmatch(f.name)
        if not m:
            continue
        labels, k, tag, seed = m.group(1), int(m.group(2)), m.group(3) or "", int(m.group(4) or 0)
        ev = json.loads(f.read_text())
        p, s = ev["positives"], ev["by_size"]
        groups[(labels, k, tag)].append({
            "seed": seed, "e2e": p["e2e_mIoU"], "cond": p["cond_mIoU"], "box": p["box_mIoU"],
            "small": s["small"]["e2e_mIoU"], "medium_large": s["medium+large"]["e2e_mIoU"],
            "f1": ev["presence"]["f1"], "precision": ev["presence"]["precision"], "recall": ev["presence"]["recall"]})
    out = []
    print(f"{'labels':6s} {'images':>7s} {'variant':10s} {'seeds':>5s}  {'e2e':>13s} {'cond':>6s} {'box':>6s} "
          f"{'small':>6s} {'m+l':>6s} {'F1':>6s} {'P':>6s} {'R':>6s}")
    for (labels, k, tag), runs in sorted(groups.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1])):
        keys = [x for x in runs[0] if x != "seed"]
        mean = {x: float(np.mean([r[x] for r in runs])) for x in keys}
        std = {x: float(np.std([r[x] for r in runs], ddof=1)) if len(runs) > 1 else 0.0 for x in keys}
        out.append({"labels": labels, "n_images": k * 1000, "variant": tag.lstrip("_") or "default",
                    "seeds": sorted(r["seed"] for r in runs), "mean": mean, "std": std, "runs": runs})
        e2e = f"{mean['e2e']:.3f}" + (f" ± {std['e2e']:.3f}" if len(runs) > 1 else "        ")
        print(f"{labels:6s} {k * 1000:7d} {tag.lstrip('_') or 'default':10s} {len(runs):5d}  {e2e:>13s} "
              f"{mean['cond']:6.3f} {mean['box']:6.3f} {mean['small']:6.3f} {mean['medium_large']:6.3f} "
              f"{mean['f1']:6.3f} {mean['precision']:6.3f} {mean['recall']:6.3f}")
    (RESULTS / "distill_summary.json").write_text(json.dumps(out, indent=2))
    print("wrote", RESULTS / "distill_summary.json")


if __name__ == "__main__":
    main()

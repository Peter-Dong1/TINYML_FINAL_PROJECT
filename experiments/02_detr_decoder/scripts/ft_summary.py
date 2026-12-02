"""Collect results/eval_ft_*_val.json into results/ft_summary.json + results/ft_summary.md, next to the
`final` reference numbers (results/final_ref/).

Also: mean +- std (sample std, ddof=1) over seed groups of fine-tune runs (A, A_s1, A_s2, ... -> "A (n seeds)"),
the old-head seed summary from final (results/final_ref/seed_summary.json), and latency from
results/benchmark_ft_cuda_l40s.json when present."""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / "results"
NUM = ["e2e_mIoU", "cond_mIoU", "box_mIoU", "e2e_small", "e2e_medium+large", "presence_P", "presence_R",
       "presence_f1", "gt_box_seg_mIoU", "sam3_box_seg_mIoU"]


def row(name, s):
    p, z = s["positives"], s["by_size"]
    lvs = s.get("localization_vs_segmentation", {})
    return {"system": name, "e2e_mIoU": p["e2e_mIoU"], "cond_mIoU": p["cond_mIoU"], "box_mIoU": p["box_mIoU"],
            "e2e_small": z["small"]["e2e_mIoU"], "e2e_medium+large": z["medium+large"]["e2e_mIoU"],
            "presence_P": s["presence"]["precision"], "presence_R": s["presence"]["recall"],
            "presence_f1": s["presence"]["f1"],
            "gt_box_seg_mIoU": lvs.get("human_box", {}).get("all", {}).get("mIoU"),
            "sam3_box_seg_mIoU": lvs.get("sam3_box", {}).get("all", {}).get("mIoU")}


def fmt(v):
    return "–" if v is None else str(v)


rows = []
for name, f in [("final: head on SAM 3 boxes (seed 0)", "final_ref/eval_head_sam3_val.json"),
                ("final: head on human boxes (seed 0)", "final_ref/eval_head_human_val.json"),
                ("final: SAM 3 box -> EViT-SAM", "final_ref/eval_teacher_sam3_val.json"),
                ("final: G-DINO + EViT-SAM", "final_ref/eval_teacher_groundingdino_val.json")]:
    if (R / f).exists():
        rows.append(row(name, json.loads((R / f).read_text())))
ft = {}
for f in sorted(R.glob("eval_ft_*_val.json")):
    run = f.stem[len("eval_ft_"):-len("_val")]
    ft[run] = row("ft:" + run, json.loads(f.read_text()))
    rows.append(ft[run])

# seed groups: <base> and <base>_s<k>
groups = defaultdict(list)
for run in ft:
    m = re.fullmatch(r"(.+)_s\d+", run)
    groups[m.group(1) if m else run].append(run)
seed_rows = []
for base, runs in sorted(groups.items()):
    if len(runs) < 2:
        continue
    r = {"system": f"ft:{base} mean±std ({len(runs)} seeds: {', '.join(sorted(runs))})"}
    for k in NUM:
        v = [ft[x][k] for x in runs if ft[x][k] is not None]
        if v:
            r[k] = f"{np.mean(v):.4f}±{np.std(v, ddof=1):.4f}" if len(v) > 1 else f"{v[0]:.4f}"
    seed_rows.append(r)
ss = R / "final_ref/seed_summary.json"
if ss.exists():
    m = {"e2e_mIoU": "e2e_mIoU", "box_mIoU": "box_mIoU", "e2e_small": "small_e2e_mIoU",
         "e2e_medium+large": "medium_large_e2e_mIoU", "presence_f1": "presence_f1"}
    for key, label in [("sam3", "final: head on SAM 3 boxes mean±std (3 seeds)"),
                       ("human", "final: head on human boxes mean±std (3 seeds)")]:
        s = json.loads(ss.read_text()).get(key)
        if s:
            seed_rows.append({"system": label, **{k: f"{s['mean'][v]:.4f}±{s['std'][v]:.4f}" for k, v in m.items()}})

lat = {}
bf = R / "benchmark_ft_cuda_l40s.json"
if bf.exists():
    b = json.loads(bf.read_text())
    lat = {k: {"median_ms": v["median_ms"], "p90_ms": v["p90_ms"], "peak_mem_gb": v["peak_mem_gb"],
               "params_total": v["params_total"], **({"breakdown_median_ms": v["breakdown_median_ms"]}
                                                      if "breakdown_median_ms" in v else {})}
           for k, v in b["systems"].items()}
    lat["gpu"] = b.get("gpu")

# training data / selection per run (results/train_ft_<run>.json)
train_rows = []
for run in ft:
    f = R / f"train_ft_{run}.json"
    if not f.exists():
        continue
    t = json.loads(f.read_text())
    d, a = t["train_data"], t.get("args", {})
    train_rows.append({"run": run, "labels": t.get("labels"), "pool_sets": d.get("pool_sets", "pool"),
                       "pos_mode": d.get("pos_mode", "single"), "pos_images": d.get("pos_images"),
                       "positives": d.get("positives"), "targets": d.get("targets", d.get("positives")),
                       "negatives": d.get("negatives"), "hard_neg": a.get("hard_neg", 0.0), "epochs": t.get("epochs"),
                       "steps": t.get("steps"), "best_epoch": t.get("best_epoch"),
                       "dev_select": t["best"].get("dev_select_score"), "dev_box_iou": t["best"].get("dev_box_iou"),
                       "dev_f1": t["best"].get("dev_f1")})

(R / "ft_summary.json").write_text(json.dumps({"runs": rows, "seed_groups": seed_rows, "train": train_rows,
                                               "latency": lat}, indent=2))
keys = ["system"] + NUM
md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
md += ["| " + " | ".join(fmt(r.get(k)) for k in keys) + " |" for r in rows]
if seed_rows:
    md += ["", "Seed groups (sample std):", "", "| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    md += ["| " + " | ".join(fmt(r.get(k)) for k in keys) + " |" for r in seed_rows]
if train_rows:
    tk = list(train_rows[0])
    md += ["", "Training data and dev selection (SAM 3 dev: mean of box mIoU and best F1):", "",
           "| " + " | ".join(tk) + " |", "|" + "---|" * len(tk)]
    md += ["| " + " | ".join(fmt(r.get(k)) for k in tk) + " |" for r in train_rows]
if lat:
    md += ["", f"Latency ({lat['gpu']}, fp32, batch 1, 100 val queries):", ""]
    md += [f"- {k}: {v}" for k, v in lat.items() if k != "gpu"]
(R / "ft_summary.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

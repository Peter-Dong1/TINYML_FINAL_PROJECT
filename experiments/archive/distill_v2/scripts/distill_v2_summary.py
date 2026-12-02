"""Summarise the v2 full-distillation heads (DISTILL_V2.md).

Reads results/eval_head_v2_*_val.json (+ results/train_v2_*.json for N, #positives, selection) and the
reference head (ref_human: scripts/train_head.py --supervision human, re-run in this worktree).
Writes results/distill_v2_summary.json, results/distill_v2_table.md and figures/fig11_scaling_curve.png.

    python scripts/distill_v2_summary.py
"""

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGS = ROOT / "results", ROOT / "figures"
NAME = re.compile(r"eval_head_v2_(nested|filtered)_(sam3|coco)_(\d+)k(_[a-z0-9]+)?_s(\d+)(_hdev)?_val\.json")
ORIGINAL = {"human head (orig., 2K curated, 3 seeds)": (0.2321, 0.0179),
            "SAM 3-box head (orig., 2K curated, 3 seeds)": (0.2514, 0.0058)}
SAM3_TEACHER_E2E = 0.633
KEYS = ["e2e", "cond", "box", "small", "medium_large", "f1", "precision", "recall"]


def metrics(ev):
    p, s = ev["positives"], ev["by_size"]
    return {"e2e": p["e2e_mIoU"], "cond": p["cond_mIoU"], "box": p["box_mIoU"], "small": s["small"]["e2e_mIoU"],
            "medium_large": s["medium+large"]["e2e_mIoU"], "f1": ev["presence"]["f1"],
            "precision": ev["presence"]["precision"], "recall": ev["presence"]["recall"],
            "threshold": ev["presence_threshold"]}


def agg(runs):
    mean = {k: float(np.mean([r[k] for r in runs])) for k in KEYS}
    std = {k: float(np.std([r[k] for r in runs], ddof=1)) if len(runs) > 1 else 0.0 for k in KEYS}
    return mean, std


def main():
    groups = defaultdict(list)
    for f in sorted(RESULTS.glob("eval_head_v2_*_val.json")):
        m = NAME.fullmatch(f.name)
        if not m:
            continue
        order, labels, k, tag, seed, hdev = m.groups()
        tag = (tag or "").lstrip("_") or "default"
        sel = "human-dev (reference)" if hdev else ("own-label dev" if labels == "sam3" else "human dev (= own labels)")
        base = f"v2_{order}_{labels}_{k}k" + ("" if tag == "default" else f"_{tag}") + f"_s{seed}"
        tr = json.loads((RESULTS / f"train_{base}.json").read_text())
        selkey = "human" if hdev else "own"
        run = {"seed": int(seed), **metrics(json.loads(f.read_text())), "n_pos": tr["n_pos"],
               "best_step": tr["selection"][selkey]["best_step"], "total_steps": tr["total_steps"]}
        groups[(order, labels, int(k) * 1000, tag, sel)].append(run)

    out = []
    for (order, labels, n, tag, sel), runs in sorted(groups.items(), key=lambda kv: (kv[0][4], kv[0][3], kv[0][0], kv[0][1], kv[0][2])):
        mean, std = agg(runs)
        out.append({"order": order, "labels": labels, "n_images": n, "variant": tag, "selection": sel,
                    "n_pos": runs[0]["n_pos"], "seeds": sorted(r["seed"] for r in runs), "mean": mean, "std": std,
                    "runs": sorted(runs, key=lambda r: r["seed"])})
    ref = RESULTS / "eval_head_ref_human_val.json"
    reference = {"original_heads_val_e2e": ORIGINAL, "sam3_teacher_val_e2e": SAM3_TEACHER_E2E}
    if ref.exists():
        reference["ref_human_rerun_seed0"] = metrics(json.loads(ref.read_text()))
    (RESULTS / "distill_v2_summary.json").write_text(json.dumps({"groups": out, "reference": reference}, indent=2))

    lines = ["| order | labels | N images | #pos | variant | selection | seeds | e2e mIoU | box mIoU | small e2e | F1 | best step |",
             "|---|---|---:|---:|---|---|---:|---|---:|---:|---:|---|"]
    for g in out:
        m, s = g["mean"], g["std"]
        pm = lambda k: f"{m[k]:.3f}" + (f" ± {s[k]:.3f}" if len(g["seeds"]) > 1 else "")  # noqa: E731
        steps = "/".join(str(r["best_step"]) for r in g["runs"]) + f" of {g['runs'][0]['total_steps']}"
        lines.append(f"| {g['order']} | {g['labels']} | {g['n_images']} | {g['n_pos']} | {g['variant']} | {g['selection']} | "
                     f"{len(g['seeds'])} | {pm('e2e')} | {pm('box')} | {pm('small')} | {pm('f1')} | {steps} |")
    if "ref_human_rerun_seed0" in reference:
        r = reference["ref_human_rerun_seed0"]
        lines.append(f"| (orig. recipe) | coco | 2000 | 3170 | train_head.py re-run | human dev | 1 | {r['e2e']:.3f} | "
                     f"{r['box']:.3f} | {r['small']:.3f} | {r['f1']:.3f} | |")
    table = "\n".join(lines)
    (RESULTS / "distill_v2_table.md").write_text(table + "\n")
    print(table)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIGS.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    colors = {"sam3": "#1f6fb4", "coco": "#d9731a"}
    for ax, xkey in zip(axes, ("n_images", "n_pos")):
        for labels in ("sam3", "coco"):
            for order, mk, ls, fill in (("filtered", "o", "-", True), ("nested", "s", ":", False)):
                sel = [g for g in out if g["labels"] == labels and g["order"] == order and g["variant"] == "default"
                       and not g["selection"].startswith("human-dev (ref")]
                if not sel:
                    continue
                if order == "nested":  # nested and filtered share 2K and 20K (identical image sets)
                    sel += [g for g in out if g["labels"] == labels and g["order"] == "filtered" and g["variant"] == "default"
                            and g["n_images"] in (2000, 20000) and not g["selection"].startswith("human-dev (ref")]
                sel.sort(key=lambda g: g[xkey])
                x = [g[xkey] for g in sel]
                y = [g["mean"]["e2e"] for g in sel]
                e = [g["std"]["e2e"] for g in sel]
                lab = f"{'SAM 3' if labels == 'sam3' else 'COCO (human)'} labels, {order}"
                ax.errorbar(x, y, yerr=e, marker=mk, ls=ls, color=colors[labels], capsize=3, label=lab,
                            mfc=colors[labels] if fill else "white")
            x2 = [g for g in out if g["labels"] == labels and g["variant"] == "2x"]
            for g in x2:
                ax.errorbar([g[xkey]], [g["mean"]["e2e"]], yerr=[g["std"]["e2e"]], marker="^", ms=8, color=colors[labels],
                            ls="none", label=f"{'SAM 3' if labels == 'sam3' else 'COCO'} labels, 2x steps")
        for (lab, (v, sd)), c in zip(ORIGINAL.items(), ("#555555", "#2a9d5c")):
            ax.axhline(v, color=c, ls="--", lw=1, label=lab if xkey == "n_images" else None)
            ax.axhspan(v - sd, v + sd, color=c, alpha=0.08)
        ax.set_xscale("log")
        ax.set_xlabel("pool images N (log)" if xkey == "n_images" else "single-instance positive pairs used (log)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("val end-to-end mask mIoU (human labels)")
    axes[0].set_title("v2 data scaling vs pool size")
    axes[1].set_title("same runs vs number of positives")
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.text(0.5, 0.005, f"Constant compute (7,960 steps; 2x variant 15,920). SAM 3 teacher itself: {SAM3_TEACHER_E2E:.3f} e2e (off-axis).",
             ha="center", fontsize=8, color="#444")
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(FIGS / "fig11_scaling_curve.png", dpi=160)
    print("wrote", RESULTS / "distill_v2_summary.json", RESULTS / "distill_v2_table.md", FIGS / "fig11_scaling_curve.png")


if __name__ == "__main__":
    main()

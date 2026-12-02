"""Report figures from the committed results/*.json (no GPU, no retraining).

Writes figures/*.png (300 dpi) + figures/*.pdf.
    python experiments/01_grounding_head/scripts/make_figures.py
"""

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
R = Path(__file__).resolve().parents[1] / "results"
OUT = Path(__file__).resolve().parents[1] / "figures"

# reference palette, light mode; first three categorical slots validate all-pairs
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GRAY = "#8a8984"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#ffffff"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "legend.frameon": False, "legend.fontsize": 8.5, "savefig.bbox": "tight", "savefig.dpi": 300,
})


def load(name):
    return json.loads((R / name).read_text())


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def grouped_bars(ax, labels, series, colors, width=0.26, fmt="{:.2f}", label_series=None):
    """series: {name: [values]}; 2 px surface gap between adjacent bars; values on chosen series."""
    x = np.arange(len(labels))
    n = len(series)
    for k, ((name, vals), c) in enumerate(zip(series.items(), colors)):
        pos = x + (k - (n - 1) / 2) * width
        bars = ax.bar(pos, vals, width * 0.92, color=c, label=name, edgecolor=SURFACE, linewidth=0.8)
        if label_series is None or name in label_series:
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.012, fmt.format(v), ha="center", va="bottom",
                        fontsize=7, color=INK2)
    ax.set_xticks(x, labels)


# ---------------------------------------------------------------- data
gt = load("sanity_gt_box_val.json")
gd = load("eval_teacher_groundingdino_val.json")
heads = {k: load(f"eval_head_{k}_val.json") for k in ("human", "groundingdino", "human_matched")}
# TGSAM_BENCHMARK=benchmark_cuda_l40s.json picks a re-run on another GPU (all systems, same GPU)
bench = load(os.environ.get("TGSAM_BENCHMARK", "benchmark_cuda.json"))
rel = load("teacher_groundingdino_dev.json")
# SAM 3 rows appear automatically once experiments/01_grounding_head/notebooks/colab_sam3.ipynb has produced its results
HAS_SAM3 = all((R / f).exists() for f in ("eval_teacher_sam3_val.json", "eval_head_sam3_val.json",
                                          "teacher_sam3_dev.json"))
if HAS_SAM3:
    s3 = load("eval_teacher_sam3_val.json")
    heads["sam3"] = load("eval_head_sam3_val.json")
    if (R / "eval_head_human_matched_sam3_val.json").exists():
        heads["human_matched_sam3"] = load("eval_head_human_matched_sam3_val.json")
    rel3 = load("teacher_sam3_dev.json")


def size_triplet(ev):
    p, s = ev["positives"], ev["by_size"]
    return p["e2e_mIoU"], s["small"]["e2e_mIoU"], s["medium+large"]["e2e_mIoU"]


# ---------------------------------------------------------------- fig 1: main results
systems = {
    "Human box\n(upper bound)": None,
    "Grounding DINO\n+ EViT-SAM": gd,
    "Ours\n(human boxes)": heads["human"],
    "Ours\n(G-DINO boxes)": heads["groundingdino"],
    "Ours (human,\nmatched pairs)": heads["human_matched"],
}
if HAS_SAM3:
    nat = s3["teacher_native_masks"]
    systems = {"Human box\n(upper bound)": None,
               "SAM 3\n(own masks)": "native",
               "SAM 3 box\n+ EViT-SAM": s3,
               "Grounding DINO\n+ EViT-SAM": gd,
               "Ours\n(SAM 3 boxes)": heads["sam3"],
               "Ours\n(G-DINO boxes)": heads["groundingdino"],
               "Ours\n(human boxes)": heads["human"]}
lv = heads["human"]["localization_vs_segmentation"]["human_box"]
vals = {"All": [], "Small": [], "Medium + large": []}
for name, ev in systems.items():
    if ev is None:
        t = (lv["all"]["mIoU"], lv["small"]["mIoU"], lv["medium+large"]["mIoU"])
    elif ev == "native":
        t = (nat["e2e_mIoU"], nat["small"]["e2e_mIoU"], nat["medium+large"]["e2e_mIoU"])
    else:
        t = size_triplet(ev)
    for k, v in zip(vals, t):
        vals[k].append(v)

fig, ax = plt.subplots(figsize=(7.2 if len(systems) <= 5 else 9.5, 3.3))
grouped_bars(ax, list(systems), vals, [BLUE, ORANGE, AQUA])
ax.set_ylim(0, 0.92)
ax.set_ylabel("Mask mIoU (e2e, val)")
ax.set_title("Text-prompted segmentation accuracy on COCO val (793 positives)")
ax.legend(ncol=3, loc="upper right")
save(fig, "fig1_main_results")

# ---------------------------------------------------------------- fig 2: localization vs segmentation
src = {
    "Human\nbox": heads["groundingdino"]["localization_vs_segmentation"]["human_box"],
    "Grounding\nDINO box": heads["groundingdino"]["localization_vs_segmentation"]["groundingdino_box"],
    "Ours (human sup.)": heads["human"]["localization_vs_segmentation"]["predicted_box"],
    "Ours (G-DINO sup.)": heads["groundingdino"]["localization_vs_segmentation"]["predicted_box"],
    "Ours (matched human)": heads["human_matched"]["localization_vs_segmentation"]["predicted_box"],
}
if HAS_SAM3:
    lvs = heads["sam3"]["localization_vs_segmentation"]
    src = {"Human\nbox": lvs["human_box"], "SAM 3\nbox": lvs["sam3_box"],
           "Grounding\nDINO box": lvs["groundingdino_box"], "Ours (SAM 3 sup.)": lvs["predicted_box"],
           "Ours (G-DINO sup.)": heads["groundingdino"]["localization_vs_segmentation"]["predicted_box"],
           "Ours (human sup.)": heads["human"]["localization_vs_segmentation"]["predicted_box"]}
fig, ax = plt.subplots(figsize=(7.2 if len(src) <= 5 else 8.6, 3.1))
grouped_bars(ax, [k.replace(" (", "\n(") for k in src],
             {"Small": [v["small"]["mIoU"] for v in src.values()],
              "Medium + large": [v["medium+large"]["mIoU"] for v in src.values()]},
             [ORANGE, AQUA], width=0.34)
ax.set_ylim(0, 0.92)
ax.set_ylabel("Mask mIoU from the frozen decoder")
ax.set_title("Same frozen EfficientViT-SAM decoder, different input boxes")
ax.legend(ncol=2, loc="upper right")
save(fig, "fig2_localization_vs_segmentation")

# ---------------------------------------------------------------- fig 3: efficiency (small multiples)
s_ours = bench["systems"]["ours"]
s_gd = bench["systems"]["groundingdino+efficientvit_sam"]
eff = [("Ours", s_ours, BLUE), ("G-DINO +\nEViT-SAM", s_gd, GRAY)]
if "sam3" in bench["systems"]:
    eff.append(("SAM 3", bench["systems"]["sam3"], "#52514e"))
panels = [("Median latency (ms)", "median_ms", 1, "{:.0f}"), ("Peak GPU memory (GB)", "peak_mem_gb", 1, "{:.2f}"),
          ("Parameters (M)", "params_total", 1e6, "{:.0f}")]
fig, axes = plt.subplots(1, 3, figsize=(7.2 if len(eff) == 2 else 8.6, 2.6))
for ax, (title, key, div, fmt) in zip(axes, panels):
    v = [e[1][key] / div for e in eff]
    bars = ax.bar([e[0] for e in eff], v, 0.6, color=[e[2] for e in eff], edgecolor=SURFACE)
    for bar, x in zip(bars, v):
        ax.text(bar.get_x() + bar.get_width() / 2, x * 1.02, fmt.format(x), ha="center", va="bottom",
                fontsize=8, color=INK)
    ax.set_title(title, fontsize=9)
    ax.set_ylim(0, max(v) * 1.2)
    note = "\n".join(f"{v[i] / v[0]:.1f}× lower than {eff[i][0].split(chr(10))[0].rstrip(' +')}"
                      for i in range(1, len(v)))
    ax.text(0.03, 0.97, note, transform=ax.transAxes, ha="left", va="top", fontsize=7.5, color=BLUE,
            fontweight="bold")
    ax.set_ylim(0, max(v) * (1.32 if len(v) == 2 else 1.45))
prec = "fp32" + (", SAM 3 bf16" if bench["systems"].get("sam3", {}).get("precision", "fp32") != "fp32" else "")
fig.suptitle(f"Efficiency per (image, category) query — {bench['gpu']}, batch 1, {prec}",
             x=0.01, ha="left", fontsize=10, fontweight="bold", color=INK)
fig.tight_layout()
save(fig, "fig3_efficiency")

# ---------------------------------------------------------------- fig 4: accuracy vs latency
fig, ax = plt.subplots(figsize=(4.6, 3.2))
ax.grid(axis="x", color=GRID, linewidth=0.6)
# (name, x, y, color, ha, dx, dy): label placement chosen so labels never overlap
pts = [("Ours (G-DINO boxes)", s_ours["median_ms"], heads["groundingdino"]["positives"]["e2e_mIoU"], BLUE,
        "left", 8, -8),
       ("Grounding DINO + EViT-SAM", s_gd["median_ms"], gd["positives"]["e2e_mIoU"], GRAY, "left", 8, -8)]
xmax, ymax = 300, 0.7
if "sam3" in bench["systems"] and HAS_SAM3:
    pts.insert(0, ("Ours (SAM 3 boxes)", s_ours["median_ms"], heads["sam3"]["positives"]["e2e_mIoU"], BLUE,
                   "left", 8, 30))
    # SAM 3's label goes above-left of its point and G-DINO's below-left of its point, so they stay
    # apart and inside the axes even when the two latencies are close (e.g. on an L40S)
    pts.append(("SAM 3 (own masks)", bench["systems"]["sam3"]["median_ms"], s3["teacher_native_masks"]["e2e_mIoU"],
                INK2, "right", -8, 34))
    pts[-2] = pts[-2][:4] + ("right", -8, -8)
    xmax, ymax = bench["systems"]["sam3"]["median_ms"] * 1.15, 1.0
for name, x, y, c, ha, dx, dy in pts:
    ax.scatter(x, y, s=70, color=c, edgecolor=SURFACE, linewidth=2, zorder=3)
    ax.annotate(f"{name}\n{x:.0f} ms, mIoU {y:.2f}", (x, y), xytext=(dx, dy), textcoords="offset points",
                fontsize=8, color=INK, va="top", ha=ha)
ax.set_xlim(0, xmax)
ax.set_ylim(0, ymax)
ax.set_xlabel(f"Median end-to-end latency on {bench.get('gpu', 'GPU').replace('Tesla ', '')} (ms)")
ax.set_ylabel("Mask mIoU (e2e, val)")
ax.set_title("Accuracy vs latency")
save(fig, "fig4_accuracy_vs_latency")

# ---------------------------------------------------------------- fig 5: per category
cats = ["bottle", "bowl", "cup", "fork", "spoon"]
fig, ax = plt.subplots(figsize=(7.2, 3.0))
grouped_bars(ax, cats,
             {"Grounding DINO + EViT-SAM": [gd["by_category"][c]["e2e_mIoU"] for c in cats],
              "Ours (G-DINO boxes)": [heads["groundingdino"]["by_category"][c]["e2e_mIoU"] for c in cats],
              "Ours (human boxes)": [heads["human"]["by_category"][c]["e2e_mIoU"] for c in cats]},
             [GRAY, BLUE, ORANGE])
ax.set_ylim(0, 0.92)
ax.set_yticks(np.arange(0, 0.71, 0.1))
ax.set_ylabel("Mask mIoU (e2e, val)")
ax.set_title("Per-category accuracy")
ax.legend(ncol=3, loc="upper right")
save(fig, "fig5_per_category")

# ---------------------------------------------------------------- fig 6: teacher threshold sweep
sw = [r for r in rel["threshold_sweep"] if r["threshold"] <= 0.9]  # above 0.9 nothing is predicted
t = [r["threshold"] for r in sw]
fig, ax = plt.subplots(figsize=(4.8, 3.0))
ax.grid(axis="x", color=GRID, linewidth=0.6)
for key, c in (("precision", BLUE), ("recall", ORANGE), ("f1", AQUA)):
    ys = [r[key] for r in sw]
    ax.plot(t, ys, color=c, linewidth=2)
    lx, dy = {"precision": (0.55, 0.06), "recall": (0.55, -0.09), "f1": (0.62, 0.07)}[key]
    ly = float(np.interp(lx, t, ys)) + dy
    ax.text(lx, ly, key.upper() if key == "f1" else key.capitalize(), color=INK, fontsize=8.5, ha="left")
thr = rel["chosen_threshold"]
ax.axvline(thr, color=INK2, linewidth=1, linestyle=(0, (3, 3)))
ax.text(thr + 0.01, 0.05, f"chosen {thr:.2f}\n(max F1 {rel['presence_at_chosen']['f1']:.2f})",
        fontsize=8, color=INK2)
ax.set_xlim(0, 0.92)
ax.set_ylim(0, 1.05)
ax.set_xlabel("Grounding DINO score threshold")
ax.set_ylabel("Presence metric (dev)")
ax.set_title("Teacher confidence threshold, chosen on dev")
save(fig, "fig6_teacher_threshold")

# ---------------------------------------------------------------- fig 10: distilled vs human boxes
# The project's distillation question: same head, same frozen EViT-SAM, same (teacher-retained)
# pairs; only the box targets differ (teacher boxes vs human boxes). One panel per teacher.
# With results/seed_summary.json (experiments/01_grounding_head/scripts/seed_summary.py) bars are seed means with ±1 std error bars.
seeds = load("seed_summary.json") if (R / "seed_summary.json").exists() else {}
SIZE_KEYS = ("e2e_mIoU", "small_e2e_mIoU", "medium_large_e2e_mIoU")


def mean_std(name):
    if name in seeds:
        return [seeds[name]["mean"][k] for k in SIZE_KEYS], [seeds[name]["std"][k] for k in SIZE_KEYS], len(seeds[name]["seeds"])
    return list(size_triplet(heads[name])), [0.0] * 3, 1


pairs10 = [("Grounding DINO", "groundingdino", "human_matched")]
if HAS_SAM3 and "human_matched_sam3" in heads:
    pairs10.append(("SAM 3", "sam3", "human_matched_sam3"))
n_seeds = min(mean_std(n)[2] for _, a_, b_ in pairs10 for n in (a_, b_))
fig, axes = plt.subplots(1, len(pairs10), figsize=(4.2 * len(pairs10), 3.3), sharey=True, squeeze=False)
for ax, (tname, dname, hname) in zip(axes[0], pairs10):
    (dm, ds, _), (hm, hs, _) = mean_std(dname), mean_std(hname)
    grouped_bars(ax, ["All", "Small", "Medium + large"],
                 {"Distilled (teacher's boxes)": dm, "Human boxes, same pairs": hm},
                 [BLUE, ORANGE], width=0.36, fmt="{:.3f}")
    if n_seeds > 1:
        x = np.arange(3)
        for off, m, sd in ((-0.18, dm, ds), (0.18, hm, hs)):
            ax.errorbar(x + off, m, yerr=sd, fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for j, h in enumerate(mean_std("human")[0]):
        ax.hlines(h, j - 0.38, j + 0.38, colors=INK2, linestyles=(0, (1, 2)), linewidth=1.2,
                  label="Human boxes, all pairs" if j == 0 else None)
    d = dm[0] - hm[0]
    pm = f" (± {np.hypot(ds[0], hs[0]):.3f})" if n_seeds > 1 else ""
    ax.set_title(f"Teacher: {tname}\ndistilled − human (all) = {d:+.3f}{pm}", fontsize=9)
    ax.set_ylim(0, 0.42)
fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8,
           bbox_to_anchor=(0.5, -0.06))
axes[0][0].set_ylabel("Head mask mIoU (e2e, val)")
note = (f"mean ± std over {n_seeds} seeds" if n_seeds > 1 else "single seed: ~0.01 is within noise")
fig.suptitle(f"Distilled vs human-box supervision, same pairs ({note})",
             x=0.01, ha="left", fontsize=9.5, fontweight="bold", color=INK)
fig.tight_layout()
save(fig, "fig10_distilled_vs_human")

# ---------------------------------------------------------------- fig 7: teacher reliability by size
if HAS_SAM3:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    keys = [("All", "positives_all"), ("Small", "positives_small"), ("Medium + large", "positives_medium_large")]
    for ax, (metric, title) in zip(axes, (("box_mIoU_top1", "Teacher box IoU vs human (dev)"),
                                          ("skipped_frac", "Positives skipped as low-confidence (dev)"))):
        grouped_bars(ax, [k for k, _ in keys], {"SAM 3": [rel3[k][metric] for _, k in keys],
                                               "Grounding DINO": [rel[k][metric] for _, k in keys]},
                     [BLUE, GRAY], width=0.36)
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=9)
    # legend in the right panel's empty upper half, so it never covers the left panel's bar labels
    axes[1].legend(*axes[0].get_legend_handles_labels(), loc="upper right")
    fig.tight_layout()
    save(fig, "fig7_teacher_reliability")
    raise SystemExit
fig, ax = plt.subplots(figsize=(4.8, 3.0))
groups = [("All", rel["positives_all"]), ("Small", rel["positives_small"]),
          ("Medium + large", rel["positives_medium_large"])]
grouped_bars(ax, [g for g, _ in groups],
             {"Box IoU vs human (top-1)": [d["box_mIoU_top1"] for _, d in groups],
              "Positives skipped (low score)": [d["skipped_frac"] for _, d in groups]},
             [BLUE, ORANGE], width=0.36)
ax.set_ylim(0, 1)
ax.set_title("Grounding DINO as a teacher (dev)")
ax.legend(loc="upper left")
save(fig, "fig7_teacher_reliability")

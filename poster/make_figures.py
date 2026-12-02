"""Make every figure on the poster.

    python poster/make_figures.py            # from the repo root; needs only matplotlib + pillow

Writes PNG (300 dpi, for the poster) and PDF (vector) files to poster/figures/.

To change a number, edit the NUMBERS block below and re-run. Percentages ("64% of SAM 3"),
speedups and labels are computed from it, so nothing else needs editing.
Figure sizes are in inches and match the slots on the 48" x 42" poster, so fonts print at the right size.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = HERE / "figures"

# =====================================================================================
# NUMBERS: every value on the poster's charts. Val set = COCO val2017, 5 classes,
# 793 positive pairs. "mask mIoU" = e2e mIoU in the result files (0 when the model
# says the object is absent). Latency = median, batch 1, one L40S.
# =====================================================================================
NUMBERS = {
    # name: mask mIoU, latency (ms), total params (M), seeds
    # source: experiments/01_grounding_head/results/seed_summary.json, benchmark_cuda.json
    "tiny_head":    dict(miou=0.251, std=0.006, ms=9.1,  params=35.3,  seeds=3),
    # source: experiments/02_detr_decoder/results/ft_summary.md (run "A"), benchmark_ft_cuda_l40s.json
    "decoder_20k":  dict(miou=0.339, std=0.005, ms=11.7, params=40.1,  seeds=3),
    "decoder_118k": dict(miou=0.403, std=None,  ms=11.7, params=40.1,  seeds=1),   # run "A_big_single"
    # source: experiments/03_sam3_adapter/results/eval_adapter_main_val.json, benchmark_adapter_cuda_l40s.json (bf16)
    # TODO: update when the 118K adapter run finishes (team doc: intermediate val 0.423)
    "adapter":      dict(miou=0.425, std=None,  ms=28.0, params=69.9,  seeds=1),
    # source: experiments/01_grounding_head/results/benchmark_cuda.json, ft_summary.md ("final" rows)
    "gdino":        dict(miou=0.556, std=None,  ms=58.2, params=207.0, seeds=1),
    "sam3":         dict(miou=0.633, std=None,  ms=75.7, params=840.5, seeds=1),
}
PERFECT_BOX = 0.790          # human box -> frozen mask decoder (01_grounding_head/results/sanity_gt_box_val.json)

# Fig 3: decoder trained on different labels (02_detr_decoder/results/ft_summary.md: A_coco, A, A_big_single)
LABELS = {"20K images, human labels": 0.335, "20K images, SAM 3 labels": 0.339, "118K images, SAM 3 labels": 0.403}

# Fig 5a: mask mIoU when the frozen mask decoder gets each model's box, on positives it detects
# (human / SAM 3 box: sanity_gt_box_val.json + ft_summary.md; adapter / decoder: "cond" mIoU)
BOX_SOURCE = {"human box": 0.790, "SAM 3’s box": 0.708, "③ adapter’s box": 0.489, "② decoder’s box": 0.438}

# Fig 5b: does the decoder's gain come from size or from hi-res features? (20K images)
HIRES = {"① tiny head\n0.5M": 0.251, "② decoder, no\nhi-res · 5.3M": 0.229, "② decoder\n5.3M": 0.339}

# Fig 6: mask mIoU by object size (small < 32x32 px). ft_summary.md (e2e_small / e2e_medium+large),
# eval_adapter_main_val.json (by_size)
BY_SIZE = {"SAM 3": (0.522, 0.690), "③ adapter": (0.230, 0.524), "② decoder": (0.233, 0.490)}

# =====================================================================================
# STYLE: one color per model, used in every figure (and in the poster's Methods diagram)
# =====================================================================================
BLUE, ORANGE, LIGHT_ORANGE, TEAL = "#257de0", "#f47230", "#f9b08a", "#00b894"
GRAY, DARK, LIGHT_GRAY = "#a8a8a8", "#4a4a4a", "#c9c9c9"
INK, INK2, INK3 = "#191919", "#555555", "#8a8a8a"
GRID, AXIS = "#e6e6e6", "#bdbdbd"

plt.rcParams.update({
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 22,
    "axes.edgecolor": AXIS, "axes.linewidth": 1.2, "axes.labelcolor": INK2, "axes.labelsize": 23,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 20, "ytick.labelsize": 20,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 8, "ytick.major.pad": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "savefig.dpi": 300, "legend.frameon": False,
})


def pct(key):
    """Accuracy as % of SAM 3."""
    return 100 * NUMBERS[key]["miou"] / NUMBERS["sam3"]["miou"]


def save(fig, stem):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{stem}.png", facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", facecolor="white")
    plt.close(fig)
    print("wrote", OUT.relative_to(REPO) / stem, "(.png, .pdf)")


def bare(ax):
    """Bar charts: values are printed on the bars, so drop the x axis."""
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0)


def hbars(ax, rows, colors, fmt, xmax, bold=()):
    ys = list(range(len(rows)))[::-1]
    for y, (name, v), c in zip(ys, rows.items(), colors):
        ax.barh(y, v, height=0.6, color=c, zorder=3)
        ax.text(v + xmax * 0.015, y, format(v, fmt), va="center", fontsize=22, color=INK,
                fontweight="bold" if name in bold else "normal")
    ax.set_yticks(ys)
    ax.set_yticklabels(list(rows), fontsize=21, color=INK, linespacing=1.0)
    ax.set_xlim(0, xmax)
    bare(ax)


# ------------------------------------------------------------------ Fig 2
def fig2_accuracy_vs_speed(w=13.96, h=9.4):
    """Scatter: mask mIoU vs. time per image; marker area = parameters."""
    N = NUMBERS
    fig, ax = plt.subplots(figsize=(w, h))
    fig.subplots_adjust(left=0.10, right=0.975, top=0.97, bottom=0.12)
    area_per_M = 5.0
    ax.axvspan(0, 32, color="#f3f7fd", zorder=0, lw=0)
    ax.text(1.2, 0.822, "our students (< 30 ms)", color=BLUE, fontsize=20, va="center", fontweight="bold")
    ax.axhline(PERFECT_BOX, color=INK3, lw=1.6, ls=(0, (6, 4)), zorder=1)
    ax.text(79, PERFECT_BOX - 0.018, f"upper bound: perfect box ({PERFECT_BOX:.2f})", ha="right", va="top",
            color=INK2, fontsize=19)
    ours = ["tiny_head", "decoder_118k", "adapter"]
    ax.plot([N[k]["ms"] for k in ours], [N[k]["miou"] for k in ours], color=ORANGE, lw=2, alpha=0.45, zorder=2)

    style = {  # key: color, filled
        "tiny_head": (BLUE, True), "decoder_20k": (ORANGE, False), "decoder_118k": (ORANGE, True),
        "adapter": (TEAL, True), "gdino": (GRAY, True), "sam3": (DARK, True)}
    for k, (c, filled) in style.items():
        d = N[k]
        if d["std"]:
            ax.errorbar(d["ms"], d["miou"], yerr=d["std"], fmt="none", ecolor=INK2, elinewidth=2, capsize=6, zorder=3)
        ax.scatter(d["ms"], d["miou"], s=area_per_M * d["params"], color=c if filled else "white",
                   edgecolor="white" if filled else c, linewidth=2.5 if filled else 3, zorder=4)

    def lab(k, name):
        return f"{name}  {N[k]['miou']:.3f} ({pct(k):.0f}%)"
    small = dict(fontsize=21, color=INK, va="center")
    d = N["decoder_118k"]
    ax.annotate(lab("decoder_118k", "② Decoder, 118K"), (d["ms"], d["miou"]), xytext=(d["ms"] + 2.8, d["miou"] + 0.067),
                fontsize=23, fontweight="bold", color=INK, va="center", arrowprops=dict(arrowstyle="-", color=INK3, lw=1.5))
    ax.text(N["decoder_20k"]["ms"] + 2.3, N["decoder_20k"]["miou"], lab("decoder_20k", "② Decoder, 20K"), **small)
    ax.text(N["tiny_head"]["ms"] + 2.9, N["tiny_head"]["miou"] - 0.006, lab("tiny_head", "① Tiny head"), **small)
    ax.text(N["adapter"]["ms"], N["adapter"]["miou"] - 0.04, lab("adapter", "③ Feature adapter"), ha="center", **small)
    ax.text(N["gdino"]["ms"], N["gdino"]["miou"] - 0.051,
            f"G-DINO + EViT-SAM\n{N['gdino']['miou']:.3f} ({pct('gdino'):.0f}%)", ha="center", fontsize=20,
            color=INK2, va="center")
    ax.text(78.5, N["sam3"]["miou"] + 0.067, f"SAM 3 (teacher)\n{N['sam3']['miou']:.3f} (100%)", ha="right",
            fontsize=20, color=INK2, va="center")
    # "N x faster" arrow from G-DINO to the 118K decoder
    sp = N["gdino"]["ms"] / N["decoder_118k"]["ms"]
    ya = 0.585
    ax.annotate("", xy=(d["ms"] + 2.8, ya), xytext=(N["gdino"]["ms"] - 3.2, ya),
                arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.7", color=INK2, lw=2))
    ax.text((d["ms"] + N["gdino"]["ms"]) / 2, ya + 0.015, f"{sp:.0f}× faster", ha="center", va="bottom", fontsize=22,
            color=INK2, fontweight="bold")
    ax.plot([N["gdino"]["ms"]] * 2, [N["gdino"]["miou"] + 0.012, ya], color=INK3, lw=1.2)
    ax.plot([d["ms"]] * 2, [d["miou"] + 0.012, ya], color=INK3, lw=1.2, ls=(0, (2, 3)))

    ax.set_xlim(0, 80)
    ax.set_ylim(0.2, 0.85)
    ax.set_yticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    ax.grid(axis="y", color=GRID, lw=1.2)
    ax.set_xlabel("time per image, ms (one L40S)")
    ax.set_ylabel("mask mIoU")
    keys = [40, 200, 800]
    handles = [plt.scatter([], [], s=area_per_M * v, color="#d9d9d9", edgecolor=INK3, lw=1.2) for v in keys]
    leg = ax.legend(handles, [f"{v}M" for v in keys], title="marker area = params", loc="lower right", ncol=3,
                    labelspacing=1.6, borderpad=1.0, handletextpad=1.2, columnspacing=1.8, fontsize=19,
                    title_fontsize=19)
    leg.get_title().set_color(INK2)
    for t in leg.get_texts():
        t.set_color(INK2)
    save(fig, "fig2_accuracy_vs_speed")


# ------------------------------------------------------------------ Fig 3
def fig3_labels_and_data(w=13.96, h=4.9):
    """Decoder accuracy by training labels: human vs SAM 3 labels, and 20K vs 118K images."""
    fig, ax = plt.subplots(figsize=(w, h))
    fig.subplots_adjust(left=0.37, right=0.99, top=0.97, bottom=0.04)
    ys = list(range(len(LABELS)))[::-1]
    vals = list(LABELS.values())
    for y, (name, v), c in zip(ys, LABELS.items(), [LIGHT_GRAY, LIGHT_ORANGE, ORANGE]):
        ax.barh(y, v, height=0.5, color=c, zorder=3)
        ax.text(v + 0.006, y, f"{v:.3f}", va="center", fontsize=23, color=INK, fontweight="bold" if c == ORANGE else "normal")
    ax.set_yticks(ys)
    ax.set_yticklabels(list(LABELS), fontsize=23, color=INK)
    ax.set_xlim(0, 0.73)
    bare(ax)
    ax.annotate("tie: SAM 3 labels are\nas good as human ones", xy=(max(vals[:2]) + 0.093, 1.5),
                xytext=(max(vals[:2]) + 0.123, 1.5), fontsize=20, color=INK2, va="center",
                arrowprops=dict(arrowstyle="-[,widthB=2.6,lengthB=0.4", color=INK3, lw=1.6))
    ax.text(vals[2] + 0.085, 0.0, f"+{vals[2] - vals[1]:.3f} from 6× more\nSAM 3-labeled images", fontsize=20,
            color=INK2, va="center")
    save(fig, "fig3_labels_and_data")


# ------------------------------------------------------------------ Fig 5a / 5b
def fig5a_right_box_right_mask(w=6.83, h=5.3):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.subplots_adjust(left=0.40, right=0.90, top=0.97, bottom=0.04)
    hbars(ax, BOX_SOURCE, [GRAY, DARK, TEAL, ORANGE], ".2f", 0.95)
    save(fig, "fig5a_right_box_right_mask")


def fig5b_resolution_not_params(w=6.83, h=5.3):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.subplots_adjust(left=0.43, right=0.90, top=0.97, bottom=0.04)
    hbars(ax, HIRES, [BLUE, LIGHT_GRAY, LIGHT_ORANGE], ".3f", 0.42)
    ax.set_yticklabels(list(HIRES), fontsize=20, color=INK, linespacing=1.0)
    save(fig, "fig5b_resolution_not_params")


# ------------------------------------------------------------------ Fig 6
def fig6_small_objects(w=6.83, h=5.3):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.subplots_adjust(left=0.05, right=0.98, top=0.84, bottom=0.12)
    colors = [DARK, TEAL, ORANGE]
    bw = 0.25
    for k, ((name, vals), c) in enumerate(zip(BY_SIZE.items(), colors)):
        for g, v in enumerate(vals):
            x = g + (k - 1) * (bw + 0.03)
            ax.bar(x, v, width=bw, color=c, zorder=3)
            ax.text(x, v + 0.012, f"{v:.2f}", ha="center", fontsize=18, color=INK)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["small objects", "medium + large"], fontsize=21, color=INK)
    ax.set_ylim(0, 0.78)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    hs = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    fig.legend(hs, list(BY_SIZE), loc="upper center", ncol=3, fontsize=19, handlelength=1.0, columnspacing=1.0,
               bbox_to_anchor=(0.5, 1.0))
    save(fig, "fig6_small_objects")


# ------------------------------------------------------------------ Fig 4 (interim)
def fig4_example_masks_interim():
    """INTERIM: top row of the old head's qualitative figure. Replace with decoder vs SAM 3 masks."""
    src = REPO / "experiments/01_grounding_head/figures/fig8_qualitative_success.png"
    OUT.mkdir(exist_ok=True)
    Image.open(src).crop((40, 70, 1608, 520)).save(OUT / "fig4_example_masks_INTERIM.png")
    print("wrote", (OUT / "fig4_example_masks_INTERIM.png").relative_to(REPO))


if __name__ == "__main__":
    fig2_accuracy_vs_speed()
    fig3_labels_and_data()
    fig4_example_masks_interim()
    fig5a_right_box_right_mask()
    fig5b_resolution_not_params()
    fig6_small_objects()

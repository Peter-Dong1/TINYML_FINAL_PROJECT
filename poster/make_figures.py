"""Make every chart on the poster (draft v9).

    python poster/make_figures.py            # from the repo root; needs matplotlib + pillow (+ qrcode for the QR)

Writes PNG (300 dpi, what the poster uses) and PDF (vector) files to poster/figures/.

To change a number, edit the NUMBERS block below and re-run. Percentages ("64% of SAM 3"), speedups,
gaps ("+0.022", "5x faster") and labels are computed from it, so nothing else needs editing.
Figure sizes are in inches and match the slots on the 48" x 42" poster, so fonts print at the right size.

Fig. 4 (example masks) needs the GPU and the cached boxes, so it has its own script:
make_fig4_examples.py renders the photo grid, and fig4_grid() below crops off its baked-in row labels
and footer (the poster has those as editable text).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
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
    "small_head":   dict(miou=0.251, std=0.006, ms=9.1,  params=35.3,  seeds=3),   # A on the poster
    # source: experiments/02_detr_decoder/results/ft_summary.md (run "A"), benchmark_ft_cuda_l40s.json
    "large_20k":    dict(miou=0.339, std=0.005, ms=11.7, params=40.1,  seeds=3),   # B, 20K images
    "large_118k":   dict(miou=0.403, std=None,  ms=11.7, params=40.1,  seeds=1),   # B, run "A_big_single"
    # source: experiments/03_sam3_adapter/results/eval_adapter_main_val.json, benchmark_adapter_cuda_l40s.json (bf16)
    "adapter":      dict(miou=0.425, std=None,  ms=28.0, params=69.9,  seeds=1),   # C
    # source: experiments/01_grounding_head/results/benchmark_cuda.json, ft_summary.md ("final" rows)
    "gdino":        dict(miou=0.556, std=None,  ms=58.2, params=207.0, seeds=1),
    "sam3":         dict(miou=0.633, std=None,  ms=75.7, params=840.5, seeds=1),
}
PERFECT_BOX = 0.790          # human box -> frozen mask decoder (01_grounding_head/results/sanity_gt_box_val.json)

# Fig 3: Large head trained on different labels (02_detr_decoder/results/ft_summary.md: A_coco, A, A_big_single)
LABELS = {"20K images, human boxes": 0.335, "20K images, SAM 3 boxes": 0.339, "118K images, SAM 3 boxes": 0.403}

# Fig 5: mask mIoU when the frozen mask decoder gets each model's box, on positives it detects
# (human / SAM 3 box: sanity_gt_box_val.json + ft_summary.md; adapter / Large head: "cond" mIoU)
BOX_SOURCE = {"human box": 0.790, "SAM 3’s box": 0.708, "adapter’s box": 0.489, "Large head’s box": 0.438}

# Fig 6: mask mIoU by object size (small = area under 32^2 px, the COCO definition).
# ft_summary.md (e2e_small / e2e_medium+large), eval_adapter_main_val.json (by_size)
BY_SIZE = {"SAM 3": (0.522, 0.690), "Feature adapter": (0.230, 0.524), "Large head": (0.233, 0.490)}

REPO_URL = "https://github.com/Peter-Dong1/TINYML_FINAL_PROJECT/tree/clean-final"   # for the QR code

# =====================================================================================
# STYLE: one color + one letter badge per model, the same in every figure, Fig. 1 and Table 1
#   A = Small head (blue), B = Large head (orange), C = Feature adapter (green)
# =====================================================================================
BLUE, ORANGE, LORANGE, GREEN = "#257DE0", "#F47230", "#F9B994", "#00B894"
DARK, MID, LIGHT = "#4A4A4A", "#9E9E9E", "#BDBDBD"
INK, MUTED = "#202124", "#5F6368"
BADGE = {"A": BLUE, "B": ORANGE, "C": GREEN}

plt.rcParams.update({
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 22,
    "axes.edgecolor": "#9AA0A6", "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "savefig.dpi": 300,
})


def pct(key):
    """Accuracy as % of SAM 3."""
    return 100 * NUMBERS[key]["miou"] / NUMBERS["sam3"]["miou"]


def save(fig, stem):
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}")
    plt.close(fig)
    print("wrote", (OUT / f"{stem}.png").relative_to(REPO))


def badge(ax, xy, letter, dx, dy, size=20, coords="data"):
    """White letter on a rounded tag in the model's color, offset (dx, dy) points from xy."""
    ax.annotate(letter, xy, xycoords=coords, xytext=(dx, dy), textcoords="offset points",
                ha="center", va="center", fontsize=size, fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.35", fc=BADGE[letter], ec="none"),
                annotation_clip=False)


def label(ax, xy, text, dx, dy, size=22, weight="normal", color=INK, ha="left"):
    ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                fontsize=size, fontweight=weight, color=color, annotation_clip=False)


def hide(ax, *sides):
    for s in sides:
        ax.spines[s].set_visible(False)


# ------------------------------------------------------------------ Fig 2
def fig2_accuracy_vs_speed(w=13.96, h=9.0):
    """Results, top. Subhead on the poster: 'Copying boxes is almost as good as copying features'."""
    N = NUMBERS
    fig, ax = plt.subplots(figsize=(w, h))
    ax.add_patch(Rectangle((0, 0.2), 30, 0.65, color="#EEF3FB", zorder=0, lw=0))
    ax.text(1.2, 0.825, "our students (< 30 ms)", color=BLUE, fontsize=21, fontweight="bold", va="center")
    ax.axhline(PERFECT_BOX, ls=(0, (6, 4)), color=MID, lw=1.8, zorder=1)
    ax.text(79, PERFECT_BOX - 0.015, f"upper bound: perfect box ({PERFECT_BOX:.2f})", ha="right", va="top",
            fontsize=20, color=MUTED)
    ax.grid(axis="y", color="#E8EAED", lw=1, zorder=0)
    ax.set_axisbelow(True)

    k = 1.9  # marker area (pt^2) per M params
    style = {"small_head": (BLUE, True), "large_20k": (ORANGE, False), "large_118k": (ORANGE, True),
             "adapter": (GREEN, True), "gdino": (MID, True), "sam3": (DARK, True)}
    b20, b118, ad = N["large_20k"], N["large_118k"], N["adapter"]
    ax.plot([b20["ms"]] * 2, [b20["miou"], b118["miou"]], color=ORANGE, lw=1.6, ls=(0, (3, 3)), zorder=2)
    for key, (c, filled) in style.items():
        d = N[key]
        if d["std"]:
            ax.errorbar(d["ms"], d["miou"], yerr=d["std"], color=c, lw=2, capsize=4, zorder=3)
        ax.scatter([d["ms"]], [d["miou"]], s=max(k * d["params"], 110), facecolor=c if filled else "white",
                   edgecolor="white" if filled else c, linewidth=2.5 if filled else 3.5, zorder=4)

    # B (118K) vs C: what copying features buys
    ax.annotate("", xy=(ad["ms"] - 1.0, ad["miou"]), xytext=(b118["ms"] + 1.2, b118["miou"] + 0.002),
                arrowprops=dict(arrowstyle="-", color=GREEN, lw=1.6, ls=(0, (2, 2))))
    gain, slower = ad["miou"] - b118["miou"], ad["ms"] / b118["ms"]
    label(ax, ((b118["ms"] + ad["ms"]) / 2 + 1.9, 0.415), f"+{gain:.3f} for {slower:.1f}× the time", 0, -24,
          size=19, color=MUTED, ha="center")

    s = N["small_head"]
    badge(ax, (s["ms"], s["miou"]), "A", 26, 0)
    label(ax, (s["ms"], s["miou"]), f"Small head  {s['miou']:.3f} ({pct('small_head'):.0f}%)", 44, 0)
    badge(ax, (b20["ms"], b20["miou"]), "B", 24, 0)
    label(ax, (b20["ms"], b20["miou"]), f"Large head, 20K  {b20['miou']:.3f} ({pct('large_20k'):.0f}%)", 42, 0)
    badge(ax, (b118["ms"], b118["miou"]), "B", -12, 40)
    label(ax, (b118["ms"], b118["miou"]), f"Large head, 118K  {b118['miou']:.3f} ({pct('large_118k'):.0f}%)",
          6, 40, weight="bold")
    badge(ax, (ad["ms"], ad["miou"]), "C", 30, -4)
    label(ax, (ad["ms"], ad["miou"]), f"Feature adapter  {ad['miou']:.3f} ({pct('adapter'):.0f}%)", 48, -4)

    sm, gd = N["sam3"], N["gdino"]
    ax.annotate(f"SAM 3 (teacher)\n{sm['miou']:.3f} (100%)", (sm["ms"], sm["miou"]), xytext=(-34, 0),
                textcoords="offset points", ha="right", va="center", fontsize=21)
    ax.annotate(f"G-DINO + EViT-SAM\n{gd['miou']:.3f} ({pct('gdino'):.0f}%)", (gd["ms"], gd["miou"]),
                xytext=(0, -26), textcoords="offset points", ha="center", va="top", fontsize=21)
    # speedup arrow from G-DINO + EViT-SAM to the Large head (118K)
    ax.annotate("", xy=(17.0, 0.474), xytext=(gd["ms"] - 5.7, gd["miou"]),
                arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.9", color=DARK, lw=2.2,
                                shrinkA=0, shrinkB=0))
    ax.text(34.5, 0.545, f"{gd['ms'] / b118['ms']:.0f}× faster, −{gd['miou'] - b118['miou']:.2f} mIoU",
            ha="center", va="bottom", fontsize=22, fontweight="bold", color=DARK)

    for x, p, t in [(43, 40, "40M"), (54, 200, "200M"), (68, 800, "800M")]:   # size legend
        ax.scatter([x], [0.255], s=k * p, facecolor="#E8EAED", edgecolor=MID, lw=1.2, zorder=3)
        ax.text(x + (1.6 if p < 100 else 2.6 if p < 500 else 4.2), 0.255, t, va="center", fontsize=19, color=MUTED)
    ax.text(55.5, 0.31, "marker area = params", ha="center", fontsize=19, color=MUTED)

    ax.set_xlim(0, 80); ax.set_ylim(0.2, 0.85)
    ax.set_xlabel("time per image, ms (one L40S)", fontsize=22)
    ax.set_ylabel("mask mIoU", fontsize=22)
    ax.tick_params(labelsize=20)
    hide(ax, "top", "right")
    fig.tight_layout()
    save(fig, "fig2_accuracy_vs_speed")


# ------------------------------------------------------------------ Fig 3
def fig3_labels_and_data(w=13.96, h=4.7):
    """Results, middle. Subhead: "SAM 3's boxes are as good as human ones, so use more"."""
    fig, ax = plt.subplots(figsize=(w, h))
    (n0, v0), (n1, v1), (n2, v2) = LABELS.items()
    for (name, v, c), y in zip([(n0, v0, LIGHT), (n1, v1, LORANGE), (n2, v2, ORANGE)], [2, 1, 0]):
        ax.barh(y, v, height=0.56, color=c, zorder=2)
        ax.text(v + 0.004, y, f"{v:.3f}", va="center", fontsize=22, fontweight="bold" if y == 0 else "normal")
    ax.set_yticks([2, 1, 0], [n0, n1, n2], fontsize=22)
    ax.tick_params(axis="y", length=0, colors=INK)
    ax.set_xlim(0, 0.80); ax.set_xticks([])
    hide(ax, "top", "right", "bottom")

    def bracket(y0, y1, x, text):
        ax.plot([x, x + 0.008, x + 0.008, x], [y0, y0, y1, y1], color=MUTED, lw=1.5, clip_on=False)
        ax.text(x + 0.016, (y0 + y1) / 2, text, va="center", fontsize=19, color=MUTED)
    bracket(2, 1, max(v0, v1) + 0.075, f"tie, within seed noise\n(±{NUMBERS['large_20k']['std']:.3f})")
    bracket(1, 0, v2 + 0.077, f"+{v2 - v1:.3f} from 6× more images\n(and longer training)")
    fig.tight_layout()
    save(fig, "fig3_labels_and_data")


# ------------------------------------------------------------------ Fig 4 (crop of make_fig4_examples.py output)
def fig4_grid(src="fig4_example_masks.png", dst="fig4_example_masks_grid.png", thr=235):
    """Keep the photo grid and column headers; drop the row labels on the left and the footer lines.
    Row labels, the legend line and the caption are editable text on the poster."""
    p = OUT / src
    if not p.exists():
        print(f"skip Fig 4: {p.relative_to(REPO)} not found (run make_fig4_examples.py on a GPU first)")
        return
    im = Image.open(p).convert("RGB")
    dark = np.asarray(im.convert("L")) < thr
    cols = np.where(dark.mean(0) > 0.5)[0]       # photo columns
    rows = np.where(dark.mean(1) > 0.5)[0]       # photo rows
    x0 = max(cols[0] - int(0.004 * im.width), 0)
    y1 = min(rows[-1] + int(0.006 * im.height), im.height)
    im.crop((x0, 0, im.width, y1)).save(OUT / dst)
    print("wrote", (OUT / dst).relative_to(REPO), "(photo rows at y =",
          [int(r) for r in rows[np.r_[0, np.where(np.diff(rows) > 1)[0] + 1]]], "px)")


# ------------------------------------------------------------------ Fig 5
def fig5_right_box_right_mask(w=6.83, h=5.6):
    """Discussion, 'Where is the gap?'. Scores only objects each model detects."""
    fig, ax = plt.subplots(figsize=(w, h))
    colors = [LIGHT, DARK, GREEN, ORANGE]
    letters = [None, None, "C", "B"]
    for (name, v), c, L, y in zip(BOX_SOURCE.items(), colors, letters, [3, 2, 1, 0]):
        ax.barh(y, v, height=0.62, color=c, zorder=2)
        ax.text(v + 0.012, y, f"{v:.2f}", va="center", fontsize=21)
        t = ax.annotate(name, (0, y), xytext=(-10, 0), textcoords="offset points", ha="right", va="center",
                        fontsize=20, annotation_clip=False)
        if L:
            fig.canvas.draw()
            badge(ax, (0, y), L, -10 - t.get_window_extent().width * 72 / fig.dpi - 18, 0, size=17)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(0, 0.95)
    hide(ax, "top", "right", "bottom")
    fig.subplots_adjust(left=0.47, right=0.97, top=0.97, bottom=0.03)
    save(fig, "fig5_right_box_right_mask")


# ------------------------------------------------------------------ Fig 6
def fig6_small_objects(w=6.83, h=5.6):
    """Discussion, 'By object size'."""
    fig, ax = plt.subplots(figsize=(w, h))
    series = [("SAM 3", DARK, None), ("Feature adapter", GREEN, "C"), ("Large head", ORANGE, "B")]
    bw = 0.26
    for i, (name, c, _) in enumerate(series):
        for g, v in enumerate(BY_SIZE[name]):
            x = g + (i - 1) * (bw + 0.02)
            ax.bar(x, v, width=bw, color=c, zorder=2)
            ax.text(x, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=18)
    ax.set_xticks([0, 1], ["small objects", "medium + large"], fontsize=20)
    ax.tick_params(axis="x", length=0, colors=INK)
    ax.set_yticks([]); ax.set_ylim(0, 0.86)
    hide(ax, "top", "right", "left")
    for (name, c, L), x in zip(series, [0.02, 0.29, 0.70]):     # legend row with badges
        if L:
            badge(ax, (x, 0.95), L, 9, 0, size=15, coords="axes fraction")
        else:
            ax.add_patch(Rectangle((x, 0.925), 0.04, 0.05, transform=ax.transAxes, color=c, clip_on=False))
        ax.text(x + (0.052 if L else 0.06), 0.95, name, transform=ax.transAxes, va="center", fontsize=17)
    fig.subplots_adjust(left=0.03, right=0.98, top=0.97, bottom=0.11)
    save(fig, "fig6_small_objects")


# ------------------------------------------------------------------ QR code (bottom right of the poster)
def qr_repo():
    try:
        import qrcode
    except ImportError:
        print("skip QR: pip install qrcode")
        return
    qr = qrcode.QRCode(border=1, box_size=20)
    qr.add_data(REPO_URL)
    qr.make(fit=True)
    OUT.mkdir(exist_ok=True)
    qr.make_image(fill_color="#202124", back_color="white").save(OUT / "qr_repo.png")
    print("wrote", (OUT / "qr_repo.png").relative_to(REPO), "->", REPO_URL)


if __name__ == "__main__":
    fig2_accuracy_vs_speed()
    fig3_labels_and_data()
    fig4_grid()
    fig5_right_box_right_mask()
    fig6_small_objects()
    qr_repo()

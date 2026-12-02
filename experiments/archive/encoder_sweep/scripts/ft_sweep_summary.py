"""Summarise the encoder LR sweep (experiments/archive/encoder_sweep/README.md): per-run, per-epoch table vs run A, and
figures/fig_ft_sweep.png (human-box segmentation vs human-dev box IoU over epochs).

    python experiments/archive/encoder_sweep/scripts/ft_sweep_summary.py   -> results/ft_sweep_table.md, figures/fig_ft_sweep.png
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
RUNS = ROOT / "outputs" / "runs_ft"
COLS = ["hdev_gtbox_seg_miou", "hdev_box_iou", "dev_box_iou", "dev_f1", "feat_mse", "feat_nmse", "feat_cos",
        "gn_enc", "gn_dec"]
SHORT = ["seg", "hbox", "dbox", "dF1", "mse", "nmse", "1-cos", "gn_enc", "gn_dec"]
A_RUNS = ["sw_a_ctrl", "sw_a_lr3e-7", "sw_a_lr1e-6", "sw_a_lr3e-6", "sw_a_lr1e-5", "sw_a_lr1e-5_joint", "sw_a_lr1e-6_last",
          "sw_a_lr1e-5_nmse", "sw_a_lr1e-5_cos"]
E8_RUNS = ["sw_a_ctrl_e8", "sw_a_lr1e-6_e8"]
S_RUNS = ["sw_s_lr1e-6", "sw_s_lr3e-6"]
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def load(name):
    p = RUNS / name / "log.jsonl"
    if not p.exists():
        return []
    rows = [json.loads(line) for line in p.open()]
    best = {}
    for r in rows:                       # keep the last record per epoch (resubmits)
        best[r["epoch"]] = r
    return [best[k] for k in sorted(best) if "hdev_gtbox_seg_miou" in best[k]]


def fmt(v):
    if v is None:
        return "–"
    return f"{v:.4f}" if abs(v) < 10 else f"{v:.0f}"


def table(names, a_rows=None, a_offset=0):
    out = ["| run | ep | " + " | ".join(SHORT) + (" | A same ep: seg / hbox / dbox |" if a_rows else " |"),
           "|---" * (len(SHORT) + 2 + (1 if a_rows else 0)) + "|"]
    for n in names:
        for r in load("sweep_" + n):
            line = f"| {n} | {r['epoch']} | " + " | ".join(fmt(r.get(c)) for c in COLS)
            if a_rows:
                a = a_rows.get(r["epoch"] + a_offset)
                line += " | " + (f"{a['hdev_gtbox_seg_miou']:.3f} / {a['hdev_box_iou']:.3f} / {a['dev_box_iou']:.3f}"
                                 if a else "–")
            out.append(line + " |")
    return "\n".join(out)


def main():
    a_rows = {r["epoch"]: r for r in load("A")}
    md = ["## From A's decoder (epoch 46), 4 epochs; epoch 0 = before any update; reference = sw_a_ctrl (enc-lr 0)",
          table(A_RUNS),
          "", "## From A's decoder, 8 epochs (longer check of the best LR vs its control)", table(E8_RUNS),
          "", "## From scratch (epoch 1 decoder-only), vs run A at the same epoch (A evaluates every 2 epochs)",
          table(S_RUNS, a_rows)]
    diag = Path(__file__).resolve().parents[1] / "results" / "ft_diag.json"
    if diag.exists():
        md += ["", "## Diagnostics (results/ft_diag.json)", "```", diag.read_text(), "```"]
    (Path(__file__).resolve().parents[1] / "results" / "ft_sweep_table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # completed runs only; right panel = zoom on the region where segmentation is preserved
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, zoom in ((axes[0], False), (axes[1], True)):
        k = 0
        for n in A_RUNS + E8_RUNS + S_RUNS:
            rows = load("sweep_" + n)
            if not rows:
                continue
            color = "#8a8a8a" if "ctrl" in n else PAL[k % len(PAL)]
            k += 0 if "ctrl" in n else 1
            x = [r["hdev_box_iou"] for r in rows]; y = [r["hdev_gtbox_seg_miou"] for r in rows]
            ax.plot(x, y, "-o", color=color, lw=2, ms=5,
                    label=n.replace("sw_a_", "") + (" (enc-lr 0)" if "ctrl" in n else ""))
            if zoom or y[-1] < 0.7:
                ax.annotate(f"ep{rows[-1]['epoch']}", (x[-1], y[-1]), textcoords="offset points", xytext=(4, 4),
                            fontsize=8, color="#555555")
        ax.axhline(0.78, color="#bbbbbb", lw=1, ls="--")
        if zoom:
            ax.set_xlim(0.395, 0.445); ax.set_ylim(0.785, 0.815)
            ax.set_title("zoom: runs that keep segmentation", fontsize=11)
        else:
            ax.set_title("From A's decoder (ep 46): epoch 0 -> 4 per run", fontsize=11)
            ax.legend(fontsize=8, frameon=False, loc="center right")
            ax.set_ylabel("human GT box -> fine-tuned features -> frozen decoder mIoU")
        ax.set_xlabel("human-dev box IoU (predicted box)")
        ax.grid(alpha=0.25)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.suptitle("Encoder LR sweep (partial, cancelled): segmentation preserved vs grounding; dashed = seg 0.78",
                 fontsize=12)
    fig.tight_layout()
    (Path(__file__).resolve().parents[1] / "figures").mkdir(exist_ok=True)
    fig.savefig(Path(__file__).resolve().parents[1] / "figures" / "fig_ft_sweep.png", dpi=150)


if __name__ == "__main__":
    main()

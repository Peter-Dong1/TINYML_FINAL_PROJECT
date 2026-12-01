"""Collect results/eval_ft_*_val.json into results/ft_summary.json + results/ft_summary.md, next to the
`final` reference numbers (results/final_ref/)."""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"


def row(name, s):
    p, z = s["positives"], s["by_size"]
    lvs = s.get("localization_vs_segmentation", {})
    return {"system": name, "e2e_mIoU": p["e2e_mIoU"], "cond_mIoU": p["cond_mIoU"], "box_mIoU": p["box_mIoU"],
            "e2e_small": z["small"]["e2e_mIoU"], "e2e_medium+large": z["medium+large"]["e2e_mIoU"],
            "presence_f1": s["presence"]["f1"],
            "gt_box_seg_mIoU": lvs.get("human_box", {}).get("all", {}).get("mIoU"),
            "sam3_box_seg_mIoU": lvs.get("sam3_box", {}).get("all", {}).get("mIoU")}


rows = []
for name, f in [("final: head on SAM 3 boxes (seed 0)", "final_ref/eval_head_sam3_val.json"),
                ("final: SAM 3 box -> EViT-SAM", "final_ref/eval_teacher_sam3_val.json"),
                ("final: G-DINO + EViT-SAM", "final_ref/eval_teacher_groundingdino_val.json")]:
    if (R / f).exists():
        rows.append(row(name, json.loads((R / f).read_text())))
for f in sorted(R.glob("eval_ft_*_val.json")):
    rows.append(row("ft:" + f.stem[len("eval_ft_"):-len("_val")], json.loads(f.read_text())))
(R / "ft_summary.json").write_text(json.dumps(rows, indent=2))
keys = list(rows[0])
md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
md += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
(R / "ft_summary.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

#!/bin/bash
#SBATCH -J label-more
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x-%j.out
# GPU step of experiments/00_data/LABEL_MORE.md: SAM 3 labels for data/distill/poolx.jsonl (pool ranks 20000..69999)
# -> NEW files data/distill/sam3_poolx.jsonl + sam3_poolx_maps.npy. Existing pool files are untouched.
# Needs experiments/00_data/slurm/download_poolx.sbatch first (distill_label.py exits if any image is missing).
# Re-submitting resumes (labelled ranks are skipped).
source slurm/common.sh

step python experiments/00_data/scripts/distill_label.py --source sam3 --set poolx
step python - <<'PY'
import sys; sys.path.insert(0, "src")
from tgsam.data import box_iou
from tgsam.distill import CATS, Labels
L = Labels("sam3", "poolx")
n = len(L.recs)
pos = {c: 0 for c in CATS}; single = {c: 0 for c in CATS}
for r in L.recs:
    for c in CATS:
        inst = r["cats"][c]["inst"]
        if r["cats"][c]["score"] < 0.5 or not inst:
            continue
        pos[c] += 1
        top = inst[0]
        others = [i for i in inst[1:] if i[4] >= 0.5 and box_iou(i[:4], top[:4]) < 0.8]
        single[c] += not others
print(f"poolx: {n} images")
print("positives (score >= 0.5):", {c: f"{v} ({v / n:.1%})" for c, v in pos.items()})
print("single-instance positives (no other non-duplicate inst >= 0.5; dup = box IoU >= 0.8):",
      {c: v for c, v in single.items()}, "total", sum(single.values()))
PY
echo; echo "== LABEL-MORE DONE $(date -Is)"

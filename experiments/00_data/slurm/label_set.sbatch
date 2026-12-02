#!/bin/bash
#SBATCH -J label-pooly
#SBATCH -p mit_preemptable
#SBATCH -G 1
#SBATCH --requeue
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH --open-mode=append
# GPU step of experiments/00_data/README.md: SAM 3 labels for data/distill/${SET}.jsonl (default pooly)
# -> data/distill/sam3_${SET}.jsonl + sam3_${SET}_maps.npy. Preemptable + --requeue: a requeued run
# resumes (labelled ranks skipped; read_done drops a half-written last line; maps opened r+), and
# --open-mode=append keeps the log of every attempt. Needs the images (experiments/00_data/slurm/download_pooly.sbatch).
#   sbatch --export=ALL,SET=pooly experiments/00_data/slurm/label_set.sbatch
SET="${SET:-pooly}"
source slurm/common.sh
echo "== restart count: ${SLURM_RESTART_COUNT:-0}"

step python experiments/00_data/scripts/distill_label.py --source sam3 --set "$SET"
SET="$SET" step python - <<'PY'
import os, sys; sys.path.insert(0, "src")
from tgsam.data import box_iou
from tgsam.distill import CATS, Labels
s = os.environ["SET"]
L = Labels("sam3", s)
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
print(f"{s}: {n} images")
print("positives (score >= 0.5):", {c: f"{v} ({v / n:.1%})" for c, v in pos.items()})
print("single-instance positives (no other non-duplicate inst >= 0.5; dup = box IoU >= 0.8):",
      {c: v for c, v in single.items()}, "total", sum(single.values()))
PY
echo; echo "== LABEL-SET $SET DONE $(date -Is)"

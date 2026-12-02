#!/bin/bash
#SBATCH -J distill
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x-%j.out
# Full distillation from SAM 3 (experiments/archive/full_distill/README.md), end to end:
#   1. SAM 3 labels for the 300 dev images and the 20K-image pool (resumable), checked against COCO on dev
#   2. data-scaling curve: heads on the first N pool images with SAM 3 labels vs COCO labels
#   3. ablations at 20K (attention target, hard presence) and extra seeds at 2K / 20K
#   4. every head evaluated on human-labelled val with the unchanged experiments/01_grounding_head/scripts/evaluate.py
# Needs (CPU, done beforehand): build_distill_pool.py, download_images.py --distill-pool 20000,
# distill_label.py --source coco --set {dev,pool}. Re-submitting resumes: labelled images and
# finished runs are skipped.
source slurm/common.sh
SIZES="${SIZES:-2000 5000 10000 20000}"

step python experiments/00_data/scripts/distill_label.py --source sam3 --set dev
step python - <<'EOF'
# SAM 3 dev labels vs COCO dev labels: same images, so on COCO positives the SAM 3 top box should
# match the COCO box about as well as the cached SAM 3 teacher did (dev box mIoU ~0.81).
import sys; sys.path.insert(0, "src")
import numpy as np
from tgsam.data import box_iou
from tgsam.distill import CATS, Labels
s, c = Labels("sam3", "dev"), Labels("coco", "dev")
ious, tp, fp, fn = [], 0, 0, 0
for rs, rc in zip(s.recs, c.recs):
    for k in CATS:
        a, b = rs["cats"][k], rc["cats"][k]
        if b["score"] == 1 and len(b["inst"]) == 1:
            ious.append(box_iou(a["inst"][0][:4], b["inst"][0][:4]) if a["inst"] else 0.0)
        tp += a["score"] >= 0.5 and b["score"] == 1; fp += a["score"] >= 0.5 and b["score"] == 0; fn += a["score"] < 0.5 and b["score"] == 1
print(f"SAM 3 vs COCO on dev: single-instance top-box mIoU {np.mean(ious):.3f} (n={len(ious)}), "
      f"presence P {tp / max(1, tp + fp):.3f} R {tp / max(1, tp + fn):.3f}")
assert np.mean(ious) > 0.7, "SAM 3 dev labels disagree with COCO: check distill_label.py frames"
EOF
step python experiments/00_data/scripts/distill_label.py --source sam3 --set pool

for arm in sam3 coco; do
  step python experiments/archive/full_distill/scripts/train_distill.py --labels $arm --sizes $SIZES
done
step python experiments/archive/full_distill/scripts/train_distill.py --labels sam3 --sizes 20000 --attn-target box --tag _attnbox
step python experiments/archive/full_distill/scripts/train_distill.py --labels sam3 --sizes 20000 --attn-target all  --tag _attnall
step python experiments/archive/full_distill/scripts/train_distill.py --labels sam3 --sizes 20000 --hard-presence    --tag _hardpres
for seed in 1 2; do
  for arm in sam3 coco; do
    step python experiments/archive/full_distill/scripts/train_distill.py --labels $arm --sizes 2000 20000 --seed $seed
  done
done

for r in outputs/runs/fd_*; do
  n=$(basename "$r")
  [ -f "experiments/01_grounding_head/results/eval_head_${n}_val.json" ] || step python experiments/01_grounding_head/scripts/evaluate.py --system "head:$n"
done
step python experiments/archive/full_distill/scripts/distill_summary.py
echo; echo "== DISTILL DONE $(date -Is)"

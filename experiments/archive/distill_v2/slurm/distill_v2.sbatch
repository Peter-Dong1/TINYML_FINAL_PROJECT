#!/bin/bash
#SBATCH -J distill-v2
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x-%j.out
# Full distillation v2 (DISTILL_V2.md). STAGE=sanity | curve | extra. Uses the SAM 3 / COCO labels
# already in data/distill/ (no relabelling). Finished runs and evals are skipped on resubmission.
source slurm/common.sh
STAGE="${STAGE:-sanity}"
T=scripts/train_distill_v2.py

sanity_report() {
python - <<'PY'
import json, glob
for f in sorted(glob.glob("results/eval_head_v2_filtered_*_2k_s*_val.json")) + ["results/eval_head_ref_human_val.json"]:
    try:
        d = json.load(open(f)); p = d["positives"]
        print(f"SANITY {f}: e2e {p['e2e_mIoU']:.4f} cond {p['cond_mIoU']:.4f} box {p['box_mIoU']:.4f} F1 {d['presence']['f1']:.4f}")
    except FileNotFoundError:
        print("SANITY missing", f)
print("SANITY target: original human head 0.232 +- 0.018 (3 seeds); SAM 3-box head 0.251 +- 0.006")
PY
}
sanity_report || true

case "$STAGE" in
sanity)
  # (g) v2 recipe + COCO labels on the curated 2K images should reproduce the original human head
  [ -f outputs/runs/ref_human/head.pt ] || step python scripts/train_head.py --supervision human --name ref_human
  step python $T --labels coco sam3 --order filtered --sizes 2000 --seeds 0 1 2
  ;;
curve)
  step python $T --labels sam3 coco --order filtered --sizes 2000 3000 4000 5000 20000 --seeds 0
  step python $T --labels sam3 coco --order filtered --sizes 2000 20000 --seeds 1 2
  step python $T --labels sam3 coco --order filtered --sizes 20000 --steps-mult 2 --tag _2x
  step python $T --labels sam3 coco --order nested --sizes 5000 10000 --seeds 0
  ;;&
curve|extra)
  step python $T --labels sam3 --order filtered --sizes 20000 --single-cut 0.3 --tag _cut03
  step python $T --labels sam3 --order filtered --sizes 20000 --attn-target map --tag _attnmap
  step python $T --labels sam3 --order filtered --sizes 20000 --presence soft --tag _softpres
  step python $T --labels sam3 --order filtered --sizes 20000 --no-single-only --tag _allpos
  ;;
esac

for r in outputs/runs/v2_* outputs/runs/ref_*; do
  [ -f "$r/head.pt" ] || continue
  n=$(basename "$r")
  [ -f "results/eval_head_${n}_val.json" ] || step python scripts/evaluate.py --system "head:$n"
done
[ "$STAGE" = sanity ] || step python scripts/distill_v2_summary.py
sanity_report || true
echo; echo "== DISTILL V2 $STAGE DONE $(date -Is)"

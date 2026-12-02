#!/bin/bash
#SBATCH -J final
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x-%j.out
# Regenerate EVERY number and figure from one commit, one env and one GPU type (L40S), so nothing
# in results/ or figures/ mixes machines (Mac MPS / Colab T4 / L40S). Run it from a checkout whose
# data/teacher_boxes/, results/ and figures/ were cleared (the `final` branch), with the gitignored
# inputs (data/annotations, data/images, checkpoints/, third_party/) present.
#
#   inputs      build_pairs (must reproduce the committed data/pairs exactly), CLIP text embeddings
#   upper bound human box -> frozen EfficientViT-SAM
#   teachers    Grounding DINO and SAM 3 boxes for dev/val/train, validated; dev thresholds; baselines
#   heads       human, groundingdino, human_matched, sam3, human_matched_sam3, each for SEEDS
#               (seed 0 = plain name, evaluated with --analysis; others = <name>_s<k>)
#   summary     seed mean ± std, qualitative examples, benchmark (all systems, this GPU), figures
source slurm/common.sh
SEEDS="${SEEDS:-0 1 2}"
HEADS="human groundingdino human_matched sam3 human_matched_sam3"

step python experiments/00_data/scripts/build_pairs.py
git diff --quiet -- data/pairs || { echo "== ERROR: build_pairs changed data/pairs"; git diff --stat -- data/pairs; exit 1; }
step python experiments/00_data/scripts/cache_text_embeddings.py
step python experiments/01_grounding_head/scripts/sanity_gt_box_masks.py --split val

for t in groundingdino sam3; do
  step python experiments/01_grounding_head/scripts/cache_teacher_boxes.py --teacher $t --splits dev val train
done
for t in groundingdino sam3; do
  step python experiments/01_grounding_head/scripts/check_teacher_boxes.py --teacher $t --splits dev val train
  step python experiments/01_grounding_head/scripts/teacher_reliability.py --teacher $t
  step python experiments/01_grounding_head/scripts/evaluate.py --system teacher:$t
done

train() {  # train <name> <train_head args...>: every seed, then evaluate
  local name=$1; shift
  for s in $SEEDS; do
    local run=$name; [ "$s" = 0 ] || run=${name}_s$s
    step python experiments/01_grounding_head/scripts/train_head.py "$@" --teacher-thr auto --seed "$s" --name "$run"
    if [ "$s" = 0 ]; then step python experiments/01_grounding_head/scripts/evaluate.py --system head:$run --analysis
    else step python experiments/01_grounding_head/scripts/evaluate.py --system head:$run; fi
  done
}
train human              --supervision human
train groundingdino      --supervision groundingdino
train human_matched      --supervision human --retain-from groundingdino
train sam3               --supervision sam3
train human_matched_sam3 --supervision human --retain-from sam3

step python experiments/01_grounding_head/scripts/seed_summary.py --heads $HEADS
step python experiments/01_grounding_head/scripts/qualitative.py --run human
rm -f experiments/01_grounding_head/results/benchmark_cuda.json   # this job's benchmark is the only one on the final branch
step python experiments/01_grounding_head/scripts/benchmark.py --systems ours groundingdino sam3 --device cuda --run human \
     --sam3-conf "${SAM3_CONF:-0.5}" --n "${BENCH_N:-100}"
step python experiments/01_grounding_head/scripts/make_figures.py
echo; echo "== FINAL DONE $(date -Is)"

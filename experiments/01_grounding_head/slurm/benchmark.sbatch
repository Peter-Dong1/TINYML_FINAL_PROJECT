#!/bin/bash
#SBATCH -J benchmark
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
# Latency / peak memory of ours vs Grounding DINO + EViT-SAM vs SAM 3, ALL on this one GPU,
# -> results/benchmark_cuda_${TAG}.json (never overwrites the committed T4 benchmark_cuda.json).
# 'ours' needs a trained head: RUN=sam3 (default; from sam3_downstream) — head weights do not
# change latency. Figures from it:  TGSAM_BENCHMARK=benchmark_cuda_l40s.json python experiments/01_grounding_head/scripts/make_figures.py
source slurm/common.sh
TAG="${TAG:-l40s}"
RUN="${RUN:-sam3}"
SYSTEMS="${SYSTEMS:-ours groundingdino sam3}"
step python experiments/01_grounding_head/scripts/benchmark.py --systems $SYSTEMS --device cuda --run "$RUN" --tag "$TAG" \
     --sam3-conf "${SAM3_CONF:-0.0}"
echo; echo "== BENCHMARK DONE $(date -Is)"

#!/bin/bash
# Short L40S job: (1) end-to-end latency benchmark -> results/benchmark_adapter_cuda_l40s.json
# (2) label-free presence thresholds for run main (re-thresholds the saved per-pair rows; runs the adapter
#     on the 300 SAM 3-labelled distill dev images) -> results/eval_adapter_main_val.json
#   sbatch experiments/03_sam3_adapter/slurm/adapter_bench.sbatch
#SBATCH --job-name=sam3-adapter-bench
#SBATCH --partition=mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH -t 00:45:00
#SBATCH --output=logs/%x-%j.out
source slurm/common.sh
: "${BENCH:=1}"; : "${RETHR:=1}"
[ "$RETHR" = 1 ] && step python experiments/03_sam3_adapter/scripts/evaluate_adapter.py --run main --reuse-rows
[ "$BENCH" = 1 ] && step python experiments/03_sam3_adapter/scripts/benchmark_adapter.py --run main --tag l40s
echo "== $(date +%T) job finished"

#!/bin/bash
#SBATCH -J bench-ft
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out
# Latency of the decoder-track system (A) + old head re-timed, same protocol as final's benchmark_cuda.json
source slurm/common.sh
step python experiments/02_detr_decoder/scripts/benchmark_ft.py --run "${RUN:-A}" --tag "${TAG:-l40s}"

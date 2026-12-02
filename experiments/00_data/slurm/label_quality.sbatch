#!/bin/bash
#SBATCH -J label-quality
#SBATCH -p mit_normal
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
# CPU: score SAM 3 labels against COCO (experiments/00_data/README.md) on whatever ranks are labelled so far.
#   sbatch --export=ALL,SETS="pool poolx",FIG=pool experiments/00_data/slurm/label_quality.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}"
module load miniforge
set +u; eval "$(conda shell.bash hook)"; conda activate "${TGSAM_ENV:-tgsam}"; set -u
export PYTHONUNBUFFERED=1
echo "== $(date -Is) job ${SLURM_JOB_ID:-none} on $(hostname), git $(git rev-parse --short HEAD), sets: ${SETS:-pool}"
FIGARG=(); [ -n "${FIG:-}" ] && FIGARG=(--fig-set "$FIG")
python experiments/00_data/scripts/label_quality.py --sets ${SETS:-pool} "${FIGARG[@]}"
echo "== LABEL-QUALITY DONE $(date -Is)"

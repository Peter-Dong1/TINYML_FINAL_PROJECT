#!/bin/bash
# Smoke test of train_dense / evaluate_dense (submit: sbatch -p mit_preemptable -G 1 --requeue -c 16 --mem 64G -t 0:40:00 --job-name=dense-smoke --output=logs/%x-%j.out slurm/dense_smoke.sh)
source slurm/common.sh
rm -rf outputs/runs_dense/smoke_*
S="--max-steps 60 --dev-images 30 --eval-every 1 --epochs 80"
step python scripts/train_dense.py --name smoke_main $S --branch-stages 1 --w-map 2 --map-img-frac 0.3
step python scripts/train_dense.py --name smoke_main --max-steps 90 --dev-images 30 --eval-every 1 --epochs 80 --branch-stages 1 --w-map 2 --map-img-frac 0.3   # resume
step python scripts/train_dense.py --name smoke_nomap $S --branch-stages 1 --w-map 0
step python scripts/train_dense.py --name smoke_frozenmap $S --branch-stages 0 --w-map 2 --map-src dec
step python scripts/train_dense.py --name smoke_k2prior $S --branch-stages 2 --w-map 2 --map-prior
step python scripts/evaluate_dense.py --run smoke_main --which last --limit 120
step python scripts/evaluate_dense.py --run smoke_frozenmap --which last --limit 40

#!/bin/bash
#SBATCH -J dl-poolx
#SBATCH -p mit_normal
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
# CPU step of experiments/00_data/LABEL_MORE.md: fetch the 50K data/distill/poolx.jsonl images (~8 GB) into data/images
# (resumable, existing files skipped) and fail unless every image is present. No GPU, so it does
# not source slurm/common.sh (which asserts CUDA).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}"
module load miniforge
set +u; eval "$(conda shell.bash hook)"; conda activate "${TGSAM_ENV:-tgsam}"; set -u
export PYTHONUNBUFFERED=1
echo "== $(date -Is) job ${SLURM_JOB_ID:-none} on $(hostname), git $(git rev-parse --short HEAD)"
N=$(wc -l < data/distill/poolx.jsonl)
for try in 1 2 3; do   # urllib retries per file; re-run the whole list for anything still missing
  python experiments/00_data/scripts/download_images.py --splits --distill-pool "$N" --distill-set poolx --workers 16 && break
  echo "== download pass $try had failures; retrying"
done
python - <<'PY'
import json, sys; sys.path.insert(0, "src")
from tgsam.paths import image_path
ims = [json.loads(l) for l in open("data/distill/poolx.jsonl")]
miss = [im["file_name"] for im in ims if not (p := image_path(im["file_name"], im["coco_split"])).exists() or p.stat().st_size == 0]
print(f"poolx images present: {len(ims) - len(miss)}/{len(ims)}")
sys.exit(1 if miss else 0)
PY
du -sh data/images/train2017/
echo "== DOWNLOAD DONE $(date -Is)"

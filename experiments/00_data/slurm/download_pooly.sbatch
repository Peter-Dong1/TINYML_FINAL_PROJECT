#!/bin/bash
#SBATCH -J dl-pooly
#SBATCH -p mit_normal
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH --open-mode=append
# CPU step of experiments/00_data/README.md: build data/distill/pooly.jsonl (ALL train2017 images after pool+poolx
# in the same seeded order, capped at 10 GB of JPEGs; skipped if it already exists), fetch its images
# into data/images/train2017 (resumable, existing files skipped) and fail unless every one is present.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}"
module load miniforge
set +u; eval "$(conda shell.bash hook)"; conda activate "${TGSAM_ENV:-tgsam}"; set -u
export PYTHONUNBUFFERED=1
echo "== $(date -Is) job ${SLURM_JOB_ID:-none} on $(hostname), git $(git rev-parse --short HEAD)"
if [ ! -f data/distill/pooly.jsonl ]; then
  python experiments/00_data/scripts/build_poolx.py --start 70000 --size 0 --max-gb 10 --avg-kb 160 --name pooly
fi
N=$(wc -l < data/distill/pooly.jsonl)
echo "== pooly: $N images"
for try in 1 2 3; do   # urllib retries per file; re-run the whole list for anything still missing
  python experiments/00_data/scripts/download_images.py --splits --distill-pool "$N" --distill-set pooly --workers 16 && break
  echo "== download pass $try had failures; retrying"
done
python - <<'PY'
import json, sys; sys.path.insert(0, "src")
from PIL import Image
from tgsam.paths import image_path
ims = [json.loads(l) for l in open("data/distill/pooly.jsonl")]
miss, bad, tot = [], [], 0
for im in ims:
    p = image_path(im["file_name"], im["coco_split"])
    if not p.exists() or p.stat().st_size == 0:
        miss.append(im["file_name"]); continue
    tot += p.stat().st_size
    try:                                   # header check: size must match the COCO metadata
        with Image.open(p) as x:
            if x.size != (im["width"], im["height"]):
                bad.append(im["file_name"])
    except Exception:  # noqa: BLE001
        bad.append(im["file_name"])
print(f"pooly images present: {len(ims) - len(miss)}/{len(ims)}, bad headers: {len(bad)} {bad[:5]}, "
      f"{tot / 1024 ** 3:.2f} GB")
sys.exit(1 if miss or bad else 0)
PY
echo "== DOWNLOAD DONE $(date -Is)"

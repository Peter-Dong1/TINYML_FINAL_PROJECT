# Sourced by every slurm/*.sbatch. Submit from the repo root:  sbatch slurm/<name>.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit with sbatch from the repo root}"
[ -f src/tgsam/paths.py ] || { echo "ERROR: submit from the repo root (cwd=$PWD)"; exit 2; }
mkdir -p logs

module load miniforge
set +u                                   # conda's activate scripts reference unset variables
eval "$(conda shell.bash hook)"
conda activate "${TGSAM_ENV:-tgsam}"
set -u

export HF_HOME="${HF_HOME:-$HOME/orcd/pool/hf_cache}"   # SAM 3 / Grounding DINO cache + HF token
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"            # everything is pre-downloaded; fail fast if not
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1                             # dump a Python traceback even on segfaults

echo "== $(date -Is) job ${SLURM_JOB_ID:-none} ${SLURM_JOB_NAME:-} on $(hostname)"
echo "== git $(git rev-parse --short HEAD) ($(git branch --show-current)), dirty files: $(git status --porcelain | wc -l)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
python - <<'PY'
import torch, numpy, transformers
print(f"== python env: torch {torch.__version__} (cuda {torch.version.cuda}), numpy {numpy.__version__}, "
      f"transformers {transformers.__version__}")
assert torch.cuda.is_available(), "no CUDA device visible"
print(f"== GPU: {torch.cuda.get_device_name()}, capability {torch.cuda.get_device_capability()}, "
      f"native bf16: {torch.cuda.is_bf16_supported(including_emulation=False)}")
PY

# Every step echoes itself; set -e stops the job at the first failure.
step() { echo; echo "== $(date +%T) STEP: $*"; "$@"; }

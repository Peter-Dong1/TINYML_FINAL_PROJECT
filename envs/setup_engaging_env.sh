#!/bin/bash
# Create the single conda env used for every step on Engaging.  Run from the repo root on a
# node with internet (login node or an interactive CPU job):   bash envs/setup_engaging_env.sh
set -euo pipefail
ENV_NAME=${ENV_NAME:-tgsam}
SAM3_COMMIT=${SAM3_COMMIT:-31cb7e624e4fe95301b1be1d4e809111593d2e45}
EVIT_COMMIT=${EVIT_COMMIT:-de7d7733cc0329f391b33f1f459271562ec27bd5}

module load miniforge
eval "$(conda shell.bash hook)"
conda env list | grep -qE "^${ENV_NAME}\s" || conda create -y -n "$ENV_NAME" python=3.12
conda activate "$ENV_NAME"
python -m pip install -U pip
python -m pip install -c envs/constraints-engaging.txt -r envs/requirements-engaging.txt

mkdir -p third_party
[ -d third_party/sam3 ] || git clone https://github.com/facebookresearch/sam3 third_party/sam3
git -C third_party/sam3 checkout -q "$SAM3_COMMIT"
[ -d third_party/efficientvit ] || git clone https://github.com/mit-han-lab/efficientvit.git third_party/efficientvit
git -C third_party/efficientvit fetch -q --depth 1 origin "$EVIT_COMMIT" 2>/dev/null || true
git -C third_party/efficientvit checkout -q "$EVIT_COMMIT"
# With deps this time (numpy<2 is satisfied above); pip must not change torch.
python -m pip install -c envs/constraints-engaging.txt -e third_party/sam3
python -c "import torch, sam3, numpy, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| numpy', numpy.__version__, '| transformers', transformers.__version__)"

#!/usr/bin/env bash
# One-command reproduction of the headline results. No GitHub or Hugging Face token is needed:
# the SAM 3 and Grounding DINO teacher boxes are committed in data/teacher_boxes/, so nothing gated runs.
#
#   bash reproduce.sh              # everything below, in order (~40 min on a free Colab T4)
#   bash reproduce.sh figures      # CPU only, ~1 min: rebuild every table and figure from committed results/
#   bash reproduce.sh <stage> ...  # any subset, e.g.  bash reproduce.sh baselines compare
#
# Stages
#   setup      pip install, clone EfficientViT at the pinned commit, download EfficientViT-SAM L0 (139 MB)
#   data       COCO 2017 annotations (241 MB zip, deleted after filtering) + the 3,166 images we use (~500 MB)
#   snapshot   copy the committed results to outputs/reference_results/ so `compare` can check against them
#   baselines  human box -> EfficientViT-SAM (upper bound); teacher thresholds on dev;
#              Grounding DINO -> EfficientViT-SAM and SAM 3 -> EfficientViT-SAM on val
#   train      train our grounding head on SAM 3 boxes (approach 1), then evaluate it on val
#   demo       run the trained head on 8 random val pairs -> outputs/demo/
#   bench      latency / memory / params of our pipeline on this GPU
#   figures    seed summaries, report figures, approach 2/3 tables, poster figures (CPU, committed results)
#   compare    print reproduced vs reported numbers
#
# Options (environment variables)
#   SEED=0           training seed for the head
#   RUN=repro_sam3   name of the trained head (outputs/runs/<RUN>/); a new name never overwrites committed results
#   HUMAN=0          1 = also train the human-box head (+~10 min)
#   BENCH_GDINO=0    1 = also time Grounding DINO + EfficientViT-SAM (downloads grounding-dino-tiny, ~700 MB)
#
# Approaches 2 and 3 (DETR-style decoder on 20K-118K SAM 3-labelled images; SAM 3 feature adapter) need
# hours on an L40S and SAM 3 weights; see the SLURM commands in README.md. `figures` rebuilds their tables.
set -euo pipefail
cd "$(dirname "$0")"

SEED=${SEED:-0}
RUN=${RUN:-repro_sam3}
HUMAN=${HUMAN:-0}
BENCH_GDINO=${BENCH_GDINO:-0}
EVIT_COMMIT=de7d7733cc0329f391b33f1f459271562ec27bd5
PY=${PYTHON:-python}
H=experiments/01_grounding_head/scripts
D=experiments/00_data/scripts

say() { printf '\n\033[1m== %s  %s\033[0m\n' "$(date +%T)" "$*"; }
run() { echo "+ $*"; "$@"; }
has_gpu() { $PY -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; }
quiet_warnings() { grep -v -E "Warning|warn\(" || true; }

stage_setup() {
  say "setup"
  if $PY -c "import torch" 2>/dev/null; then
    # keep the installed torch (Colab, or a CUDA env you made); the torch==2.5.1 pin is only for Apple MPS
    grep -vE '^(torch|torchvision)==' requirements.txt > /tmp/tgsam_req.txt
  else
    cp requirements.txt /tmp/tgsam_req.txt
  fi
  run $PY -m pip install -q -r /tmp/tgsam_req.txt
  mkdir -p third_party
  if [ ! -d third_party/efficientvit ]; then
    run git clone -q https://github.com/mit-han-lab/efficientvit.git third_party/efficientvit
  fi
  git -C third_party/efficientvit checkout -q "$EVIT_COMMIT" 2>/dev/null \
    || { git -C third_party/efficientvit fetch -q origin "$EVIT_COMMIT" && git -C third_party/efficientvit checkout -q "$EVIT_COMMIT"; }
  [ -f checkpoints/efficientvit_sam_l0.pt ] || run $PY $D/download_checkpoints.py
  $PY -c "import torch; print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name() if torch.cuda.is_available() else '')"
}

stage_data() {
  say "data"
  if [ ! -f data/annotations/tabletop_val2017.json ] || [ ! -f data/annotations/tabletop_train2017.json ]; then
    mkdir -p data/raw
    run curl -fL --retry 3 -o data/raw/annotations_trainval2017.zip \
      http://images.cocodataset.org/annotations/annotations_trainval2017.zip
    run $PY $D/prepare_annotations.py
    rm -f data/raw/annotations_trainval2017.zip
  fi
  # COCO's image server rate-limits (HTTP 503) above ~4 parallel downloads; the script skips files it already has
  run $PY $D/download_images.py --workers 4
}

stage_snapshot() {
  say "snapshot of committed results -> outputs/reference_results/"
  if [ -d outputs/reference_results ]; then echo "already there, kept"; return; fi
  mkdir -p outputs/reference_results
  cp experiments/01_grounding_head/results/*.json outputs/reference_results/
}

stage_baselines() {
  say "baselines (no training)"
  [ -d outputs/reference_results ] || stage_snapshot
  run $PY $H/sanity_gt_box_masks.py --split val 2>&1 | quiet_warnings | tail -15
  for t in sam3 groundingdino; do
    run $PY $H/teacher_reliability.py --teacher $t | tail -4
    run $PY $H/evaluate.py --system teacher:$t 2>&1 | quiet_warnings | tail -12
  done
}

stage_train() {
  say "train head '$RUN' on SAM 3 boxes (seed $SEED)"
  has_gpu || echo "WARNING: no CUDA GPU found; training will take much longer on CPU"
  [ -d outputs/reference_results ] || stage_snapshot
  run $PY -u $H/train_head.py --supervision sam3 --teacher-thr auto --seed "$SEED" --name "$RUN" 2>&1 | quiet_warnings | tail -12
  run $PY -u $H/evaluate.py --system "head:$RUN" --analysis 2>&1 | quiet_warnings | tail -25
  if [ "$HUMAN" = 1 ]; then
    say "train head '${RUN}_human' on human COCO boxes (seed $SEED)"
    run $PY -u $H/train_head.py --supervision human --seed "$SEED" --name "${RUN}_human" 2>&1 | quiet_warnings | tail -12
    run $PY -u $H/evaluate.py --system "head:${RUN}_human" 2>&1 | quiet_warnings | tail -25
  fi
}

stage_demo() {
  say "demo: head '$RUN' on 8 random val pairs"
  run $PY $H/demo.py --run "$RUN" --val 8 --seed 0 2>&1 | quiet_warnings | tail -12
}

stage_bench() {
  say "benchmark on this machine"
  local systems="ours"
  [ "$BENCH_GDINO" = 1 ] && systems="ours groundingdino"
  local tag; tag=$($PY -c "import torch,re; print(re.sub(r'[^a-z0-9]+','_',torch.cuda.get_device_name().lower()).strip('_') if torch.cuda.is_available() else 'cpu')")
  run $PY $H/benchmark.py --systems $systems --run "$RUN" --tag "repro_${tag}" --n 100 2>&1 | quiet_warnings | tail -15
}

stage_figures() {
  say "tables and figures from committed results (CPU)"
  run $PY $H/seed_summary.py --heads human groundingdino human_matched sam3 human_matched_sam3 >/dev/null
  run $PY $H/make_figures.py 2>&1 | grep -v findfont || true
  run $PY experiments/02_detr_decoder/scripts/ft_summary.py >/dev/null
  echo "   approach 2 table -> experiments/02_detr_decoder/results/ft_summary.md"
  run $PY experiments/03_sam3_adapter/scripts/adapter_summary.py > outputs/adapter_summary.md
  echo "   approach 3 table -> outputs/adapter_summary.md"
  run $PY poster/make_figures.py 2>&1 | grep -v findfont || true
}

stage_compare() {
  say "reproduced vs reported"
  run $PY scripts/compare_results.py --run "$RUN"
}

STAGES=("$@")
[ ${#STAGES[@]} -eq 0 ] && STAGES=(setup data snapshot baselines train demo bench figures compare)
mkdir -p outputs
for s in "${STAGES[@]}"; do
  declare -F "stage_$s" >/dev/null || { echo "unknown stage '$s' (see the top of reproduce.sh)"; exit 2; }
  "stage_$s"
done
say "done: ${STAGES[*]}"

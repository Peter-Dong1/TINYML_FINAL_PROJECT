# Running on MIT Engaging (ORCD)

One conda env (`tgsam`) serves every step: data prep, the native SAM 3 teacher, Grounding DINO,
training, eval, benchmark and figures. The macOS setup in the README (Python 3.11, torch 2.5.1)
is still the one for Macs.

## Env `tgsam` (created 2026-11-27)

| | version |
|---|---|
| Python | 3.12.16 (conda, `module load miniforge` → miniforge 26.7.2) |
| torch / torchvision | 2.10.0+cu128 / 0.25.0+cu128 (SAM 3 README's pinned build; needs torch ≥ 2.7, CUDA ≥ 12.6) |
| triton | 3.6.0 (comes with torch) |
| numpy | 1.26.4 (SAM 3 pins `numpy<2`) |
| setuptools | 80.10.2 (`<81`: `sam3.model_builder` imports `pkg_resources`) |
| transformers | 4.57.6 (`<5`; the CLIP and Grounding DINO code paths the committed results came from) |
| huggingface_hub | 0.36.2 |
| timm | 1.0.31 (SAM 3 needs ≥ 1.0.17) |
| opencv-python-headless | 4.11.0.86 (4.12+ needs numpy ≥ 2) |
| segment-anything | git dca509f |
| SAM 3 | `third_party/sam3` @ `31cb7e624e4fe95301b1be1d4e809111593d2e45`, `pip install -e` **with** its deps |
| EfficientViT | `third_party/efficientvit` @ `de7d7733cc0329f391b33f1f459271562ec27bd5` |

You can find the full list in `envs/tgsam-engaging.lock.txt`, the inputs in `envs/requirements-engaging.txt` and the
constraints in `envs/constraints-engaging.txt`. To recreate it:

```bash
cd ~/TINYML_FINAL_PROJECT          # repo root, on a node with internet
bash envs/setup_engaging_env.sh    # ENV_NAME=... to use another name; clones third_party/ at the pinned commits
```

Why one env: SAM 3 needs Python ≥ 3.12, torch ≥ 2.7, numpy < 2 and setuptools < 81. The project needs only
transformers < 5 and any CUDA torch, so one env satisfies both, and teacher, training, eval and the
benchmark all run on the same torch build. We use the native SAM 3 repo, not `transformers.Sam3Model`,
because that needs transformers ≥ 5.

## Where things live

| what | where | size |
|---|---|---|
| repo (code, small results, plain gitignored dirs `data/{raw,annotations,images}`, `checkpoints/`, `third_party/`, `outputs/`, `logs/`) | `~/TINYML_FINAL_PROJECT` (home: 200 GB, backed up) | < 1.5 GB |
| HF cache (SAM 3 `sam3.pt`, Grounding DINO-tiny) + HF token | `$HF_HOME = ~/orcd/pool/hf_cache` (set in `~/.bashrc` and in `slurm/common.sh`) | ~4 GB |
| conda env | `~/orcd/pool/conda/envs/tgsam` | 6.4 GB |

We don't use symlinks into scratch. The large dirs total under 1 GB, images are read once per run (I/O is negligible),
and `outputs/runs/*/head.pt` (trained heads) should not sit on un-backed-up scratch. `src/tgsam/paths.py`
is unchanged.

## Data and checkpoints (already done on Engaging; they're idempotent if you rerun them)

```bash
mkdir -p data/raw && curl -L -o data/raw/annotations_trainval2017.zip \
  http://images.cocodataset.org/annotations/annotations_trainval2017.zip   # md5 f4bbac642086de4f52a3fdda2de5fa2c
python experiments/00_data/scripts/prepare_annotations.py
python experiments/00_data/scripts/download_images.py --workers 4      # 3166 images, 500 MB; COCO rate-limits (503) above ~4 workers
python experiments/00_data/scripts/download_checkpoints.py             # EfficientViT-SAM L0 -> checkpoints/
hf auth login                                       # account with facebook/sam3 access; token -> $HF_HOME/token
hf download facebook/sam3 config.json sam3.pt       # what build_sam3_image_model() fetches
python -c "from huggingface_hub import snapshot_download as s; s('IDEA-Research/grounding-dino-tiny', allow_patterns=['*.json','*.txt','model.safetensors'])"
```

CLIP isn't needed: the five category embeddings are committed in `data/text_embeddings/`.

## SLURM

All jobs run from the repo root, use `-p mit_normal_gpu -G l40s:1` (6 h cap; QoS allows 2 GPUs / 32 CPUs per user)
and log to `logs/<job>-<id>.out`. `slurm/common.sh` sets `HF_HUB_OFFLINE=1` (everything is pre-downloaded)
and `PYTHONFAULTHANDLER=1`.

| script | does |
|---|---|
| `experiments/01_grounding_head/slurm/sam3_smoke.sbatch` | SAM 3 on 3 dev images (8 pairs) → `outputs/smoke/`, validated, compared with the colab-sam3 dev rows |
| `experiments/01_grounding_head/slurm/sam3_teacher.sbatch` | SAM 3 dev → val → train → `data/teacher_boxes/sam3_*.jsonl`, resumable, validated at the end |
| `experiments/01_grounding_head/slurm/sam3_downstream.sbatch` | reliability (threshold on dev), `teacher:sam3` eval, sam3 + human_matched_sam3 heads, their evals |
| `experiments/01_grounding_head/slurm/benchmark.sbatch` | ours / Grounding DINO + EViT-SAM / SAM 3 on one L40S → `results/benchmark_cuda_l40s.json` |

`experiments/01_grounding_head/scripts/check_teacher_boxes.py --teacher sam3` validates a teacher cache (count, schema, coverage) on CPU in seconds.

# Distilling SAM 3's text prompting into EfficientViT-SAM

TinyML 6.5940 final project. SAM 3 segments any object you name, but it has ~841M parameters and takes
76 ms per image on an L40S. EfficientViT-SAM L0 has 35M parameters but takes only clicks or boxes.
We distill SAM 3's language grounding into EfficientViT-SAM at three depths and measure how much of
its accuracy survives at each cost. EfficientViT-SAM's encoder and mask decoder stay frozen throughout.

## Results

Val set: COCO val2017, 5 categories (cup, bottle, bowl, fork, spoon), 793 positive and 793 negative
(image, category) pairs. **e2e mIoU** = mask IoU on positives, scored 0 when the system says "not
present". Latency = median, batch 1, one L40S.

| System | What it takes from SAM 3 | e2e mIoU | Latency | Params | Folder |
|---|---|---|---|---|---|
| Grounding head | output boxes (2K images) | 0.251 ± 0.006 (3 seeds) | 9.1 ms | 35.3M | `experiments/01_grounding_head` |
| DETR-style decoder, "run A" | outputs (20K images) | 0.339 ± 0.005 (3 seeds) | 11.7 ms | 40.1M | `experiments/02_detr_decoder` |
| Run A, 118K images | outputs (118K images) | 0.403 (1 seed) | 11.7 ms | 40.1M | `experiments/02_detr_decoder` |
| SAM 3 feature adapter | internal features + frozen SAM 3 head | 0.425 (1 seed) | 28.0 ms bf16 | 69.9M | `experiments/03_sam3_adapter` |
| Grounding DINO → EfficientViT-SAM | (external detector) | 0.556 | 58.2 ms | 207M | baseline |
| SAM 3 → EfficientViT-SAM | (teacher) | 0.633 | 75.7 ms | ~841M | baseline |
| Human box → EfficientViT-SAM | (upper bound) | 0.790 | – | – | ceiling |

No human labels are needed: SAM 3 pseudo-labels train the students as well as human COCO labels do.

## Layout

```
src/tgsam/                 shared library: data, frozen EfficientViT-SAM, heads, decoder, adapter, paths
experiments/
  00_data/                 pairs, images, CLIP text embeddings; SAM 3 labels for 117,987 COCO images + quality vs COCO
  01_grounding_head/       approach 1 + baselines (SAM 3 / Grounding DINO teachers), shared evaluate.py / benchmark.py, figures 1-10
  02_detr_decoder/         approach 2 ("run A"): seeds, ablations, 118K-image scale-up
  03_sam3_adapter/         approach 3: feature-level distillation into SAM 3's detector head
  archive/                 dropped experiments, kept for the negative results (see archive/README.md)
poster/                    poster figures: make_figures.py (all chart numbers in one place) + figures/, see poster/README.md
docs/                      REPORT.md (status report), JOB_LOG.md (every SLURM job), environment.md
envs/                      conda environment for MIT Engaging
slurm/common.sh            sourced by every sbatch file
data/                      committed pair lists, teacher boxes, text embeddings (large data is gitignored)
```

Each experiment folder has `scripts/`, `slurm/`, `results/` (committed JSON) and a `README.md`
with its design, results and job IDs. Scripts write to their own folder's `results/` and `figures/`.
Checkpoints and logs go to the gitignored `outputs/` and `logs/` at the repo root.

## Running

Everything runs from the repo root on MIT Engaging (L40S, `mit_normal_gpu`):

```bash
bash envs/setup_engaging_env.sh                                  # once: conda env `tgsam`
sbatch experiments/01_grounding_head/slurm/final.sbatch          # approach 1 + baselines + figures
RUNS="A|" sbatch --export=ALL experiments/02_detr_decoder/slurm/ft_multi.sbatch
sbatch experiments/03_sam3_adapter/slurm/adapter.sbatch
```

Pass arguments containing commas through the environment (`RUNS="..." sbatch --export=ALL ...`),
never inside `--export=...`: sbatch splits that value on commas. See `docs/environment.md` for the
data and checkpoint setup.

## Provenance

Branch `clean-final` merges `final`, `finetune`, `sam3-adapter` and `label-more`. Their per-branch
docs moved into the experiment folders (`FINDINGS.md`, `FINETUNE.md` → `02_detr_decoder/README.md`,
`ADAPTER.md` → `03_sam3_adapter/README.md`, `LABEL_QUALITY.md` → `00_data/README.md`).
Not merged:
- `main`: Priyanka's mask-loss heads.
- `zaee-seeds`: Zaee's multi-seed and bootstrap tooling.

Both are described in `docs/REPORT.md`.

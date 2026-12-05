# Archived experiments

Dropped from the final results. Kept because their negative results inform the report.

| Folder | Idea | Outcome | Why dropped | Source |
|---|---|---|---|---|
| `full_distill/` | Old grounding head trained on SAM 3 labels for 2K–20K images | SAM 3 labels ≈ COCO labels at every size (0.178 vs 0.170 at 20K). This recipe peaks around 0.18–0.21, below the original head's 0.25. | More data did not help this small head (confounded: few extra positives, fewer steps per image). | branch `full-distill`, job 30754611 |
| `distill_v2/` | Cleaner scaling curve for the old head: box attention, single-instance positives, hard negatives, constant steps | Sanity stage at 2K only (results/); curve stage never finished. | Superseded by run A, whose 118K run answers the data question. | branch `full-distill-v2`, jobs 31149076 / 31150574; DISTILL_V2.md is a stub |
| `encoder_sweep/` | Fine-tune the EfficientViT-SAM encoder with SAM 3 feature distillation | No gain at lr 1e-6; lr ≥ 1e-5 damages the frozen mask decoder's segmentation. | Frozen encoder is as good and cheaper. | branch `finetune` (commit 635d684), README = SWEEP.md |
| `colab_notebooks/` | Colab notebooks the team used before we moved to Engaging (Grounding DINO head, CUDA benchmark, SAM 3 caching) | Their runs are in the final results. | Use the old `scripts/` paths and a GitHub token. `reproduce.ipynb` at the repo root replaces them. | branches `colab-results`, `colab-sam3` |
| `ft_dense/` | Split encoder (trainable grounding branch) + dense SAM 3 map distillation | Implemented, never trained. | Parked in favour of the adapter. | branch `ft-dense` (79e8036) |

Runnability:
- **`full_distill/` and `encoder_sweep/`:** wired into this layout.
  - Their scripts use the shared `src/tgsam`.
  - `evaluate.py` writes `eval_head_*` files into `experiments/01_grounding_head/results/`.
- **`distill_v2/`, `ft_dense/` and `colab_notebooks/`:** file snapshots only, not wired in.
  - Their scripts still use the old `scripts/` and `results/` paths.
  - `ft_dense/src_snapshot/` holds that branch's modified `src/tgsam` files.
  - To run either one, check out its branch.

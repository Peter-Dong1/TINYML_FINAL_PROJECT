# Distilling SAM 3's text prompting into EfficientViT-SAM

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Peter-Dong1/TINYML_FINAL_PROJECT/blob/main/reproduce.ipynb)

MIT 6.5940 (TinyML) final project, Fall 2026. Peter Dong, Priyanka Karunakaran, Zaee Shah.

SAM 3 segments any object you name, but it has ~841M parameters and takes
76 ms per image on an L40S. EfficientViT-SAM L0 has 35M parameters but takes only clicks or boxes.
We distill SAM 3's language grounding into EfficientViT-SAM at three depths and measure how much of
its accuracy survives at each cost. EfficientViT-SAM's encoder and mask decoder stay frozen throughout.

## Quickstart: reproduce the results

**One click:** open [`reproduce.ipynb`](reproduce.ipynb) in Colab with the badge above, pick a T4 GPU and choose *Run all*
(~40 min, free tier). **No GitHub or Hugging Face token is needed.** SAM 3's weights are gated, so we committed its
predicted boxes in `data/teacher_boxes/` and nothing in the quickstart runs SAM 3.

The notebook:
1. installs everything and downloads COCO;
2. reruns the baselines;
3. trains our grounding head on SAM 3 boxes;
4. evaluates it on COCO val2017, runs a demo and times it on your GPU;
5. rebuilds every table and figure and prints reported vs reproduced numbers.

**From a terminal** (Linux, CUDA GPU, Python ≥ 3.10, ~2 GB disk):

```bash
git clone https://github.com/Peter-Dong1/TINYML_FINAL_PROJECT.git && cd TINYML_FINAL_PROJECT
bash reproduce.sh                 # all stages; same steps as the notebook
bash reproduce.sh figures         # CPU only, ~1 min: every table and figure from the committed results/
```

`reproduce.sh` runs in stages (`setup data snapshot baselines train demo bench figures compare`), and you can run any subset,
e.g. `bash reproduce.sh baselines compare`. `HUMAN=1` also trains the human-label head, and `SEED=1` changes the seed. See the
top of the script for the rest. The last stage prints a table like this one:

```
metric (COCO val2017, 5 classes)                     reported      reproduced
Upper bound: human box -> EViT-SAM L0, mIoU          0.7905        ...   ✓
Grounding DINO -> EViT-SAM L0, e2e mIoU              0.5560        ...   ✓
SAM 3 box -> EViT-SAM L0, e2e mIoU                   0.6334        ...   ✓
Ours (SAM 3 boxes), e2e mIoU                         0.2514 ± 0.006 ...  ~   (within seed spread)
```

| What | How | Needs |
|---|---|---|
| Tables and figures from committed results | `bash reproduce.sh figures` | CPU, 1 min |
| Approach 1 + all baselines, retrained and re-evaluated | `reproduce.ipynb` or `bash reproduce.sh` | 1 GPU (T4 is fine), ~40 min |
| Approaches 2 and 3, every seed and ablation | SLURM scripts, see [Full reproduction](#full-reproduction-on-a-slurm-cluster) | L40S, hours; SAM 3 access for approach 3 |

**Try the trained head on your own photo** (after `bash reproduce.sh` or the notebook; CPU is fine). Only the five
trained categories work:

```bash
python experiments/01_grounding_head/scripts/demo.py --run repro_sam3 --image my_kitchen.jpg --categories cup bottle spoon
# -> outputs/demo/repro_sam3_my_kitchen.png
```

## Demo: SAM 3 vs our model

![SAM 3 vs our Large head (B), segmenting 50 COCO val photos side by side](demo/race_sam3_vs_decoder_50.gif)

SAM 3 and our Large head (B) segment the same 50 COCO val photos, one at a time, on one L40S. SAM 3 took
**3.83 s** (77 ms per photo) and ours took **0.59 s** (12 ms per photo), so ours is **6.5x faster**.
Full-quality video: [`demo/race_sam3_vs_decoder_50.mp4`](demo/race_sam3_vs_decoder_50.mp4).
A longer 100-photo run is in [`demo/race_sam3_vs_decoder.mp4`](demo/race_sam3_vs_decoder.mp4)
(7.84 s vs 1.34 s, 5.9x faster).

To make it yourself, or to compare any two systems (SAM 3, Grounding DINO, heads A/B/C), run
[`demo/live_demo.ipynb`](demo/live_demo.ipynb) on a GPU. Setup and step-by-step instructions for MIT Engaging
are in [`demo/README.md`](demo/README.md).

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
reproduce.ipynb            one-click Colab reproduction (wraps reproduce.sh)
reproduce.sh               push-the-button script: setup, data, baselines, train, demo, benchmark, figures, compare
demo/                      presentation demo: SAM 3 vs our model side by side, race videos of 50 and 100 photos (see demo/README.md)
scripts/compare_results.py reported vs reproduced numbers
src/tgsam/                 shared library: data, frozen EfficientViT-SAM, heads, decoder, adapter, paths
experiments/
  00_data/                 pairs, images, CLIP text embeddings; SAM 3 labels for 117,987 COCO images + quality vs COCO
  01_grounding_head/       approach 1 + baselines (SAM 3 / Grounding DINO teachers), shared evaluate.py / benchmark.py, figures 1-10
  02_detr_decoder/         approach 2 ("run A"): seeds, ablations, 118K-image scale-up
  03_sam3_adapter/         approach 3: feature-level distillation into SAM 3's detector head
  archive/                 dropped experiments, kept for the negative results (see archive/README.md)
poster/                    final poster (poster_final.pdf), its figures and scripts; poster/README.md maps every poster number to its result file
docs/                      REPORT.md (status report), JOB_LOG.md (every SLURM job), environment.md
envs/                      conda environment for MIT Engaging
slurm/common.sh            sourced by every sbatch file
data/                      committed pair lists, teacher boxes, text embeddings (large data is gitignored)
```

Each experiment folder has `scripts/`, `slurm/`, `results/` (committed JSON) and a `README.md`
with its design, results and job IDs. Scripts write to their own folder's `results/` and `figures/`.
Checkpoints and logs go to the gitignored `outputs/` and `logs/` at the repo root.

## Full reproduction on a SLURM cluster

We ran the full results on MIT Engaging (L40S, `mit_normal_gpu`), from the repo root. On another cluster,
change the `#SBATCH -p` / `-G` lines and the `module load` in `slurm/common.sh`:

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
- `mask-loss` (the old `main`, renamed when this branch became `main`): Priyanka's mask-loss heads.
- `zaee-seeds`: Zaee's multi-seed and bootstrap tooling.

Both are described in `docs/REPORT.md`.

## License and acknowledgements

Our code is released under the MIT License (see `LICENSE`). It builds on:
- [EfficientViT-SAM](https://github.com/mit-han-lab/efficientvit) (Apache-2.0), cloned into `third_party/` at a pinned commit;
- [SAM 3](https://github.com/facebookresearch/sam3) (SAM License; weights gated on Hugging Face), used only as a teacher, with its predictions committed in `data/teacher_boxes/`;
- [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-tiny) (Apache-2.0) as a baseline;
- [COCO 2017](https://cocodataset.org) annotations (CC BY 4.0). Images are downloaded from the COCO servers, not redistributed.

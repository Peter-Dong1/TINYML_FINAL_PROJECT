# LABEL_MORE: SAM 3 labels for 50K more COCO train images

**What gets labelled:** pool ranks 20000..69999. This continues the exact order from
`build_distill_pool.py` (seed 0, dev images excluded). `experiments/00_data/scripts/build_poolx.py` recreates that
order, checks that its first 20000 entries match `data/distill/pool.jsonl`, and writes the next
50000 to `data/distill/poolx.jsonl`. In that file the images are re-ranked 0..49999 and each keeps
its original rank as `pool_rank`. Nothing under `data/distill/` that existed before is modified.

**Jobs (submitted 2026-11-30):**
- `31151121` (`experiments/00_data/slurm/download_poolx.sbatch`, CPU, mit_normal): downloads the poolx JPEGs (~8 GB,
  about 160 KB each) into `data/images/train2017` and fails unless all 50000 are present.
- `31151126` (`experiments/00_data/slurm/label_more.sbatch`, L40S, `afterok:31151121`): runs
  `distill_label.py --source sam3 --set poolx` (about 0.163 s/image, so about 2.3 h), then prints
  the positive rates and the number of single-instance positives.

**Files produced:** `data/distill/sam3_poolx.jsonl` and `data/distill/sam3_poolx_maps.npy`
(uint8, shape (50000, 2, 5, 64, 64)). The format matches `sam3_pool` (see `src/tgsam/distill.py`).
Load them with `Labels("sam3", "poolx")`.

**Training on 70K:** concatenate `Labels("sam3", "pool")` (first 20000) with
`Labels("sam3", "poolx")`: records `a.recs + b.recs`, images `a.images + b.images`, and maps
`a.maps[i]` for i < 20000, otherwise `b.maps[i - 20000]`. `train_distill.py` cannot do this yet.

**Resume:** run `sbatch experiments/00_data/slurm/download_poolx.sbatch` (skips files already on disk), then
`sbatch experiments/00_data/slurm/label_more.sbatch` (skips ranks already labelled). Do not re-run
`build_poolx.py`: it refuses to run while `poolx.jsonl` exists.

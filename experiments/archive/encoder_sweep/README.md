# Encoder LR sweep for the run-B collapse (partial: cancelled 2026-12-01 00:55)

**Status:** the user decided to drop encoder fine-tuning. The coordinator cancelled sweep job 31155892 partway through
run 7 of 10, and the chained follow-up 31157542 before it started. Below: what ran, the partial numbers, and how to resume.

## Question
Run B (enc-lr 1e-5, w-feat 20 MSE) collapsed at unfreeze: grad norm 1,222, human-box segmentation 0.80 → 0.48, box IoU about 0.1.
Is that LR or unfreeze shock (fixable), or a real conflict between grounding and preserving the frozen SAM decoder's input?

## Diagnostics (`experiments/archive/encoder_sweep/scripts/ft_diag.py` → `results/ft_diag.json`)
- **The feature MSE was not small.** The encoder output F has variance **0.0101** (mean square 0.0101; per-location
  L2 norm about 1.6). B's "MSE 0.0067" is a **normalised MSE of 0.66 and 1−cos of 0.45**: B wiped out about 2/3 of the
  feature signal while its weights moved only 0.4–1.6% (relative L2 per module, largest in the neck and final norm).
  w-feat 20 × 0.008 ≈ 0.16 against a grounding loss of about 20, so **B had effectively no feature preservation**.
- **Gradient scale.** Through A's trained decoder, the encoder gradient norm is **about 3,200 vs 25 for the decoder**,
  concentrated in the stage3/stage4 (attention) point-conv weights (stage4 2,480, stage3 1,870, neck 650). So the joint
  clip at 1.0 scaled the decoder gradient about 100× down. Adam mostly normalises this away, but see sw_a_lr1e-5_joint below.
- **Correction:** B *did* have encoder warmup (`lr_lambda_factory` ramps 300 steps after the freeze). Its grad norm was
  1,225 at step 300 with lr_enc = 8e-7. The large norm is intrinsic, not an LR shock.

## Design
New `experiments/02_detr_decoder/scripts/train_ft.py` flags (defaults keep the old behaviour): `--enc-warmup`, `--enc-train-stages N` (last N
backbone stages + neck + norm), `--freeze-norm-bias`, `--feat-loss mse|nmse|cos`, `--clip-mode joint|separate`,
`--clip`, `--init-from ckpt`, `--eval-at-start`. Every step now also logs feat_mse/feat_nmse/feat_cos/feat_var0 and
gn_enc/gn_dec. With `--enc-lr 0`, the encoder path now really runs (control).
Runs `sw_a_*`: decoder initialised from **A's best.pt (epoch 46)**, copied to `outputs/runs_ft/sweep_init/A_best.pt`;
encoder trains from step 0 with a 300-step warmup; dec lr 1e-4, separate clipping unless noted; 4 epochs, eval every
epoch, epoch 0 = before any update. The fair baseline is **sw_a_ctrl** (same everything, enc-lr 0).

## Results (seg = human GT box → features → frozen decoder mIoU; hbox / dbox = human / SAM 3 dev box IoU)
| run | ep | seg | hbox | dbox | nmse | 1−cos | gn_enc |
|---|---|---|---|---|---|---|---|
| ctrl (enc-lr 0) | 0 → 4 | 0.799 → 0.799 | 0.416 → 0.424 | 0.514 → 0.505 | 0 | 0 | ~2,100 |
| lr 1e-6 | 1 / 2 / 3 / 4 | 0.794 / 0.805 / 0.809 / **0.804** | 0.413 / 0.408 / 0.423 / **0.435** | 0.492 / 0.475 / 0.504 / **0.525** | 0.05–0.12 | 0.03–0.06 | 1,360–2,200 |
| lr 1e-6, last stage only | 1 / 2 / 3 / 4 | 0.808 / 0.796 / 0.809 / **0.808** | 0.426 / 0.421 / 0.437 / **0.433** | 0.515 / 0.486 / 0.504 / **0.517** | 0.03–0.09 | 0.02–0.05 | 1,050–1,660 |
| lr 3e-6 | 1 / 2 / 3 / 4 | 0.788 / 0.777 / 0.779 / 0.786 | 0.281 / 0.309 / 0.325 / 0.380 | 0.354 / 0.368 / 0.395 / 0.451 | 0.13–0.36 | 0.07–0.19 | 1,020–2,390 |
| lr 1e-5 | 1 / 4 | 0.563 / 0.571 | 0.041 / 0.075 | 0.044 / 0.094 | 0.96 → 1.55 | 0.43 → 0.71 | 2,260 → 171 |
| lr 1e-5, joint clip (= B) | 1 / 4 | 0.559 / 0.555 | 0.053 / 0.076 | 0.062 / 0.091 | 1.03 → 1.45 | 0.46 → 0.70 | 1,900 → 145 |
| lr 1e-5 nmse w100, lr 1e-5 cos w100, scratch lr 1e-6 / 3e-6, follow-up (3e-7, 8-epoch 1e-6 + ctrl) | – | not run (cancelled) | | | | | |

Full per-epoch table: `results/ft_sweep_table.md`. Figure: `figures/fig_ft_sweep.png`. Logs: `outputs/runs_ft/sweep_sw_*/log.jsonl`, `logs/ft-sweep-31155892.out`.

## Reading (partial)
- **The training path is clean.** The lr 0 control keeps seg at exactly 0.799, so B's collapse is not a BN/train-mode bug.
- **It is an LR problem, and the usable window is narrow.** At 1e-5 the features are destroyed within one epoch
  (nmse ≈ 1, i.e. about as far from the original as the features' own spread), with separate *or* joint clipping, even with a trained decoder.
  The clip coupling is not the cause. 3e-6 already costs seg (0.777–0.79) and box IoU (−0.04 to −0.13 vs ctrl). At 1e-6 the
  feature drift stays at nmse ≈ 0.1, seg stays ≥ 0.79 (slightly *up*, 0.804–0.809), and the box metrics end slightly above the control.
- **Verdict, tentatively (a) but marginal:** 1e-6 (full or last stage) keeps seg ≥ 0.78 and ends +0.009 to +0.011 hbox and
  +0.012 to +0.020 dbox over the control at epoch 4. That is one seed, the epoch-to-epoch noise is about ±0.01, and epochs 1–2 sit below the control.
  So "encoder fine-tuning at 1e-6 is safe" is established; "it beats a frozen encoder" is not. The pending 8-epoch 1e-6
  vs control pair was meant to settle that.
- B2 (w-feat 100, enc-lr 1e-5, w-mask 1) would have failed: w-feat 100 × MSE is only about 1 × nmse, too weak at 1e-5. It is cancelled; don't resubmit as is.

## How to resume (if encoder fine-tuning is revisited)
```bash
cd ~/TINYML_FINAL_PROJECT_finetune
# remaining sweep runs (runs with done.json are skipped; results/ft_diag.json exists so diag is skipped)
sbatch --export=ALL,ONLY="sw_a_lr1e-5_nmse sw_a_lr1e-5_cos sw_s_lr1e-6 sw_s_lr3e-6" experiments/archive/encoder_sweep/slurm/ft_sweep.sbatch
sbatch -t 01:00:00 --job-name=ft-sweep2 --export=ALL,ONLY="sw_a_lr3e-7 sw_a_lr1e-6_e8 sw_a_ctrl_e8" experiments/archive/encoder_sweep/slurm/ft_sweep.sbatch
# sw_a_lr1e-5_nmse has a partial log/last.pt from the cancelled job: delete outputs/runs_ft/sweep_sw_a_lr1e-5_nmse first
python experiments/archive/encoder_sweep/scripts/ft_sweep_summary.py      # table + figure
# full run if the 8-epoch check holds up (untested suggestion):
sbatch --job-name=ft-E --export=ALL,RUN=E,TRAIN_ARGS="--epochs 80 --eval-every 2 --enc-lr 1e-6 --enc-train-stages 1 --feat-loss nmse --w-feat 1 --clip-mode separate" experiments/02_detr_decoder/slurm/ft.sbatch
```

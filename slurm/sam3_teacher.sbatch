#!/bin/bash
#SBATCH -J sam3_teacher
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH --signal=B:USR1@600
# Cache SAM 3 boxes for dev, val, train -> data/teacher_boxes/sam3_{split}.jsonl (938/1586/6340 lines).
# Resumable: cached pair_ids are skipped (flushed after every image), so if the job hits the 6 h
# limit or dies, just `sbatch slurm/sam3_teacher.sbatch` again. Set AUTO_RESUBMIT=1 at submit time
# (sbatch --export=ALL,AUTO_RESUBMIT=1 ...) to have it queue its own continuation 10 min before
# the limit. SAM3_PRECISION=fp32 overrides bf16 (do not mix precisions across splits).
source slurm/common.sh
SAM3_PRECISION="${SAM3_PRECISION:-bf16}"
SPLITS="${SPLITS:-dev val train}"

on_timeout() {
  echo "== $(date +%T) time limit in 10 min; progress is saved per image."
  if [ "${AUTO_RESUBMIT:-0}" = 1 ]; then
    sbatch --dependency=afterany:"$SLURM_JOB_ID" --export=ALL,AUTO_RESUBMIT=1 slurm/sam3_teacher.sbatch
  else
    echo "== resubmit to continue:  sbatch slurm/sam3_teacher.sbatch"
  fi
}
trap on_timeout USR1

# run in the background + wait so the USR1 trap fires while python is running
python scripts/cache_teacher_boxes.py --teacher sam3 --splits $SPLITS --sam3-precision "$SAM3_PRECISION" &
pid=$!
set +e; wait $pid; rc=$?
if [ $rc -gt 128 ] && kill -0 $pid 2>/dev/null; then wait $pid; rc=$?; fi   # wait was interrupted by the trap
set -e
[ $rc -eq 0 ] || { echo "== cache_teacher_boxes.py FAILED (exit $rc)"; exit $rc; }

step python scripts/check_teacher_boxes.py --teacher sam3 --splits $SPLITS
wc -l data/teacher_boxes/sam3_*.jsonl
echo; echo "== SAM 3 TEACHER DONE $(date -Is)"

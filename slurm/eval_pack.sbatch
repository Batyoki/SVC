#!/bin/bash
# Evaluate saved sweep weights without training, K cells at a time on one GPU. Items are <index>@<epoch>.
#   sbatch -p gpu-a100 slurm/eval_pack.sbatch libero_svc 17@50 18@50 3@40 4@40 ...
# Final-epoch logs keep the sweep's name (train_<sweep>_<i>_<job>.log) so make_figures.py --only sweep counts them
# (cells 17/18 of job 34514 crashed at evaluation); earlier checkpoints log to ckpt_<sweep>_<i>_ep<E>_<job>.log.
#SBATCH --job-name=svc-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=8:00:00
#SBATCH --output=outputs/slurm/%x_%j.log
source slurm/common.sh
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
SWEEP=$1; shift
K=${K:-4}                       # concurrent evaluations (8 rollout workers each)
for item in "$@"; do
  i=${item%@*}; e=${item#*@}
  if [ "$e" = 50 ]; then log=outputs/slurm/train_${SWEEP}_${i}_${SLURM_JOB_ID}.log
  else log=outputs/slurm/ckpt_${SWEEP}_${i}_ep${e}_${SLURM_JOB_ID}.log; fi
  python -m svc.train sweep=$SWEEP sweep_index=$i eval_only=true eval_epoch=$e num_procs=8 > $log 2>&1 &
  while [ $(jobs -rp | wc -l) -ge $K ]; do wait -n; done
done
wait
grep -H "All task succ" outputs/slurm/*_${SWEEP}_*_${SLURM_JOB_ID}.log

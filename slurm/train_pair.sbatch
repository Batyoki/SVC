#!/bin/bash
# Two policy-sweep cells side by side on one GPU (BC-Transformer is small; QOS allows one job per partition).
#   sbatch -p gpu-a100 slurm/train_pair.sbatch libero_main 0 35
#SBATCH --job-name=svc-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --output=outputs/slurm/%x_%j.log
source slurm/common.sh
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1   # live epoch lines in the logs
SWEEP=$1; shift
for i in "$@"; do
  python -m svc.train sweep=$SWEEP sweep_index=$i num_procs=8 > outputs/slurm/train_${SWEEP}_${i}_${SLURM_JOB_ID}.log 2>&1 &
done
wait
grep -h "All task succ" outputs/slurm/train_${SWEEP}_*_${SLURM_JOB_ID}.log

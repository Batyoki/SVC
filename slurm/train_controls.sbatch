#!/bin/bash
# Oracle control conditions (configs/sweep/libero_controls.yaml): several cells side by side on one GPU, each trained
# and evaluated live on its own condition (svc/train_controls.py), then re-evaluated on the current overlay
# (svc/cross_eval_v2.py). Reads/writes data/xeval_stage/ (shared disk). Three cells per job fit the 12 h limit on the
# H100 (the noise-matched runs took 7 h for two cells on the H100, 11 h for three on the A100).
#   sbatch -p gpu-h100 slurm/train_controls.sbatch libero_controls svc_point 0 1 2
#SBATCH --job-name=svc-controls
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=outputs/slurm/%x_%j.log
source slurm/common.sh
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
SWEEP=$1; SECOND=$2; shift 2
for i in "$@"; do
  python -m svc.train_controls sweep=$SWEEP sweep_index=$i stage=data/xeval_stage num_procs=8 \
    > outputs/slurm/ctrain_${SWEEP}_${i}_${SLURM_JOB_ID}.log 2>&1 &
done
wait
grep -H "All task succ" outputs/slurm/ctrain_${SWEEP}_*_${SLURM_JOB_ID}.log
for i in "$@"; do
  python -m svc.cross_eval_v2 sweep=$SWEEP sweep_index=$i test_condition=$SECOND stage=data/xeval_stage num_procs=8 \
    > outputs/slurm/cxeval_${SWEEP}_${i}_${SECOND}_${SLURM_JOB_ID}.log 2>&1 &
done
wait
grep -H "All task succ" outputs/slurm/cxeval_${SWEEP}_*_${SLURM_JOB_ID}.log

#!/bin/bash
# Noise-matched training (svc/train_xsensor.py), several sweep cells side by side on one GPU, then each policy
# re-evaluated on a second contact source (svc/cross_eval.py). Reads/writes data/xeval_stage/ (shared disk).
#   sbatch -p gpu-a100 -c 64 slurm/train_xsensor.sbatch libero_nm svc_point oracle 0 1 2
#SBATCH --job-name=svc-xtrain
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=outputs/slurm/%x_%j.log
source slurm/common.sh
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
# one thread per process (common.sh would give every process all job CPUs; see slurm/xeval_pack.sbatch)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
SWEEP=$1; DEPLOY=$2; SECOND=$3; shift 3
for i in "$@"; do
  python -m svc.train_xsensor sweep=$SWEEP sweep_index=$i deploy_condition=$DEPLOY stage=data/xeval_stage num_procs=8 \
    > outputs/slurm/xtrain_${SWEEP}_${i}_${DEPLOY}_${SLURM_JOB_ID}.log 2>&1 &
done
wait
grep -H "All task succ" outputs/slurm/xtrain_${SWEEP}_*_${SLURM_JOB_ID}.log
for i in "$@"; do
  python -m svc.cross_eval sweep=$SWEEP sweep_index=$i test_condition=$SECOND stage=data/xeval_stage num_procs=8 \
    > outputs/slurm/xeval_${SWEEP}_${i}_${SECOND}_${SLURM_JOB_ID}.log 2>&1 &
done
wait
grep -H "All task succ" outputs/slurm/xeval_${SWEEP}_*_${SLURM_JOB_ID}.log

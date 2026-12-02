#!/bin/bash
# LIBERO suite pipeline in one job (QOS: one GPU job per user): replay every demo with SVC logging
# (tasks in parallel), calibrate σ on the first demos of each task, then run the estimator on all of them.
#   sbatch slurm/libero_pipeline.sbatch libero_object
#SBATCH --job-name=svc-libero
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=outputs/slurm/%x_%j.log
source slurm/common.sh
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
P=${LIBERO_ENV:-$HOME/.conda/envs/svc-libero}/bin/python
SUITE=${1:-libero_object}; NT=${2:-10}
LOGS=$SVC_DATA/libero_logs; EST=$SVC_DATA/libero_estimates; CAL=$SVC_DATA/calib/panda_libero_$SUITE.yaml
mkdir -p outputs/slurm/libero_$SLURM_JOB_ID
echo "[$(date +%T)] replay"
seq 0 $((NT - 1)) | xargs -P $NT -I{} sh -c "$P -m svc.data.libero_replay log --suite $SUITE --tasks {} --out $LOGS > outputs/slurm/libero_$SLURM_JOB_ID/log_{}.txt 2>&1"
grep -h "success=" outputs/slurm/libero_$SLURM_JOB_ID/log_*.txt | awk '{print $2}' | sort | uniq -c
echo "[$(date +%T)] calibrate"
[ -f $CAL ] || $P -m svc.data.libero_replay calib --suite $SUITE --logs $LOGS --calib $CAL 2>&1 | grep -- "->"
echo "[$(date +%T)] estimate"
seq 0 $((NT - 1)) | xargs -P $NT -I{} sh -c "$P -m svc.data.libero_replay estimate --suite $SUITE --tasks {} --logs $LOGS --out $EST --calib $CAL > outputs/slurm/libero_$SLURM_JOB_ID/est_{}.txt 2>&1"
echo "[$(date +%T)] done: $(ls $EST/$SUITE | wc -l) estimates"

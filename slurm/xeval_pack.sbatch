#!/bin/bash
# Cross-sensor evaluation (svc/cross_eval.py): trained LIBERO weights, tested with another contact source, K at a time
# on one GPU. Items are <sweep>:<index>:<test_condition>. Reads the staged copy in data/xeval_stage/.
#   sbatch -p gpu slurm/xeval_pack.sbatch libero_svc:21:svc_point libero_svc:15:oracle ...
#SBATCH --job-name=svc-xeval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=8:00:00
#SBATCH --output=outputs/slurm/%x_%j.log
source slurm/common.sh
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
# common.sh sets OMP/MKL threads = all job CPUs in *every* process; with K x (1 + 8) processes that oversubscribed
# node1 ~4x (load 260 on 128 cores, job 36404, 10x slower). One thread per process: K x 9 processes <= job CPUs.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
K=${K:-4}                       # concurrent evaluations (1 main + 8 rollout workers each)
for item in "$@"; do
  IFS=: read -r sw i tc <<< "$item"
  log=outputs/slurm/xeval_${sw}_${i}_${tc}_${SLURM_JOB_ID}.log
  python -m svc.cross_eval sweep=$sw sweep_index=$i test_condition=$tc stage=data/xeval_stage num_procs=8 > $log 2>&1 &
  while [ $(jobs -rp | wc -l) -ge $K ]; do wait -n; done
done
wait
grep -H "All task succ" outputs/slurm/xeval_*_${SLURM_JOB_ID}.log

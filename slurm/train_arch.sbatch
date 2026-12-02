#!/bin/bash
# Second imitation architecture (configs/sweep/libero_arch.yaml, svc/train_arch.py): LIBERO's ViLT policy
# (bc_vilt_policy) on the same v2 datasets as the BC-Transformer results, several cells side by side on one GPU, each
# trained 50 epochs and evaluated live (eval every 10 epochs, 20 episodes per task). Cells: index = condition*3 + seed,
# conditions [plain, svc_point, oracle]. Runs go to data/xeval_stage/policies/libero_arch/<cell>_bc_vilt_policy/.
#   sbatch -p gpu-h100 slurm/train_arch.sbatch bc_vilt_policy 0 3 6      (seed 0 of each condition)
#SBATCH --job-name=svc-arch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=outputs/slurm/%x_%j.log
source slurm/common.sh
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ARCH=$1; shift
for i in "$@"; do
  python -m svc.train_arch sweep=libero_arch sweep_index=$i arch=$ARCH stage=data/xeval_stage num_procs=8 \
    > outputs/slurm/arch_${ARCH}_${i}_${SLURM_JOB_ID}.log 2>&1 &
done
wait
grep -H "All task succ" outputs/slurm/arch_${ARCH}_*_${SLURM_JOB_ID}.log

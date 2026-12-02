#!/bin/bash
#SBATCH --job-name=peg_media
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/slurm/%x_%j.log
source /export/apps/anaconda/anaconda-24.1.1/etc/profile.d/conda.sh
conda activate /export/home/kote/.conda/envs/svc
cd /export/home/kote/yash/BTP
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
for o in svc blind oracle cat current; do
  python -m svc.rl.run_media data/rl_tasks/peg_insert_v2/vx300s/${o}-peg_search_s0 --ckpt final --search 12 &
done
wait

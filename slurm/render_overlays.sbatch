#!/bin/bash
# Overlay job (needs EGL -> GPU node). One shard of episodes per array task.
#   sbatch --array=0-9 slurm/render_overlays.sbatch vx300s probe_vx300s
#SBATCH --job-name=svc-overlay
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/slurm/%x_%A_%a.log
source slurm/common.sh
ROBOT=$1; TASK=$2; shift 2; PER=${EPISODES_PER_TASK:-4}
python scripts/render_overlays.py robot=$ROBOT task=$TASK n_episodes=$PER episode_offset=$((SLURM_ARRAY_TASK_ID * PER)) "$@"

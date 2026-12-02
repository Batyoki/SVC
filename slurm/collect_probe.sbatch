#!/bin/bash
# Dataset job (CPU array): EPISODES_PER_TASK probe episodes per array task.
#   sbatch --array=0-49 slurm/collect_probe.sbatch vx300s probe_vx300s
#   sbatch --array=0-49 slurm/collect_probe.sbatch leap_right probe_leap
#SBATCH --job-name=svc-collect
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/slurm/%x_%A_%a.log
source slurm/common.sh
ROBOT=$1; TASK=$2; PER=${EPISODES_PER_TASK:-4}
python scripts/collect_probe.py robot=$ROBOT task=$TASK n_episodes=$PER episode_offset=$((SLURM_ARRAY_TASK_ID * PER))

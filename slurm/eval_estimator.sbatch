#!/bin/bash
# Estimator job (CPU array): one shard of episodes per task; extra Hydra overrides after the robot/task.
#   sbatch --array=0-49 slurm/eval_estimator.sbatch vx300s probe_vx300s estimator.learned_weight=0.5
#SBATCH --job-name=svc-estimate
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=outputs/slurm/%x_%A_%a.log
source slurm/common.sh
ROBOT=$1; TASK=$2; shift 2; PER=${EPISODES_PER_TASK:-4}
python scripts/eval_estimator.py robot=$ROBOT task=$TASK n_episodes=$PER \
  episode_offset=$((SLURM_ARRAY_TASK_ID * PER)) est_dir=$SVC_DATA/estimates/$ROBOT/shard_${SLURM_ARRAY_TASK_ID} "$@"

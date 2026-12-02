#!/bin/bash
#   sbatch slurm/train_learned.sbatch vx300s probe_vx300s n_episodes=200
#SBATCH --job-name=svc-learned
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=outputs/slurm/%x_%j.log
source slurm/common.sh
ROBOT=$1; TASK=$2; shift 2
python scripts/train_learned.py robot=$ROBOT task=$TASK "$@"

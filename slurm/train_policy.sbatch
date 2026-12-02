#!/bin/bash
# Policy training array: index -> (condition, seed, task) via configs/sweep/<sweep>.yaml.
#   sbatch --array=0-79%16 slurm/train_policy.sbatch libero_main
#SBATCH --job-name=svc-train
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=outputs/slurm/%x_%A_%a.log
source slurm/common.sh
python -m svc.train sweep=$1 sweep_index=$SLURM_ARRAY_TASK_ID

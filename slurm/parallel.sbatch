#!/bin/bash
# Run every line of a command file in parallel inside ONE job. The cluster QOS allows one GPU job per user
# (12 h) and only 10-min CPU jobs, so arrays serialise; this packs the work into one job's CPUs instead.
#   python slurm/make_cmds.py collect vx300s probe_vx300s 200 > outputs/cmds/collect_vx300s.txt
#   sbatch -c 48 slurm/parallel.sbatch outputs/cmds/collect_vx300s.txt
#SBATCH --job-name=svc-parallel
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=48
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=outputs/slurm/%x_%j.log
source slurm/common.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
CMDS=$1
mkdir -p outputs/slurm/parallel_${SLURM_JOB_ID}
nl -nln -w1 -s' ' "$CMDS" | xargs -P ${SLURM_CPUS_PER_TASK} -I{} bash -c '
  set -- {}; i=$1; shift; echo "[$(date +%T)] start $i"
  "$@" > outputs/slurm/parallel_'"${SLURM_JOB_ID}"'/$i.log 2>&1 && echo "[$(date +%T)] done $i" || echo "[$(date +%T)] FAIL $i"'
echo "finished $(grep -c . "$CMDS") commands"
# a failed command fails the job (sacct shows FAILED, not COMPLETED); dependency chains use afterany, so they go on
NFAIL=$(grep -c "] FAIL " outputs/slurm/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.log 2>/dev/null || true)
[ "${NFAIL:-0}" -eq 0 ] || { echo "$NFAIL command(s) failed"; exit 1; }

#!/bin/bash
# One 10-minute job on the CPU partition (QOS cpuonly: 10 min, 36 CPUs, one job at a time). Runs whatever a
# generator says is still pending, 36 at a time, each command capped below the wall time. Never touches the
# GPU partitions, so it runs alongside policy training.
#   sbatch slurm/cpu_pack.sbatch slurm/wave_a.py        (normally via slurm/wave_a.sh)
#SBATCH --job-name=svc-wave-a
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=36
#SBATCH --mem=96G
#SBATCH --time=00:10:00
#SBATCH --output=outputs/slurm/%x_%j.log
source slurm/common.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
GEN=$1
LOG=outputs/slurm/cpu_pack_${SLURM_JOB_ID}
mkdir -p $LOG
# rounds: collection finishes in a minute and unlocks estimation, so ask the generator again while time is left.
# A command still running at the wall-time budget is killed; its finished episodes stay and the next job resumes.
START=$SECONDS
for round in 1 2 3 4 5; do
  LEFT=$((540 - (SECONDS - START)))
  [ $LEFT -lt 90 ] && break
  python $GEN pending > $LOG/round$round.txt
  [ -s $LOG/round$round.txt ] || break
  echo "round $round: $(grep -c . $LOG/round$round.txt) pending commands, ${LEFT}s left"
  nl -nln -w1 -s' ' $LOG/round$round.txt | LEFT=$LEFT R=$round xargs -P ${SLURM_CPUS_PER_TASK} -I{} bash -c '
    set -- {}; i=$1; shift
    timeout $LEFT "$@" > '"$LOG"'/r${R}_$i.log 2>&1 && echo "[$(date +%T)] done $i" || echo "[$(date +%T)] stop $i"'
done
python $GEN status

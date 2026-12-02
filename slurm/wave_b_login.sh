#!/bin/bash
# Wave B on the login node (2026-11-27): the cpu partition's 10-minute jobs starve while GPU-partition jobs are queued
# on the same nodes. Same generator (slurm/wave_b.py pending), 6 processes at nice 15, each command capped at 30 min,
# rounds until nothing is pending (or 30 rounds). Run detached:
#   nohup bash slurm/wave_b_login.sh > outputs/slurm/wave_b_login.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export PATH=$HOME/.conda/envs/svc/bin:$PATH OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
LOG=outputs/slurm/wave_b_login; mkdir -p $LOG
for round in $(seq 1 30); do
  python slurm/wave_b.py pending > $LOG/round$round.txt 2>/dev/null
  n=$(grep -c . $LOG/round$round.txt)
  echo "[$(date '+%F %T')] round $round: $n pending"
  [ "$n" -eq 0 ] && break
  nl -nln -w1 -s' ' $LOG/round$round.txt | R=$round xargs -P 6 -I{} bash -c '
    set -- {}; i=$1; shift
    nice -n 15 timeout 1800 "$@" > '"$LOG"'/r${R}_$i.log 2>&1 || echo "[$(date +%T)] fail r${R} $i"'
done
python slurm/wave_b.py status | tail -20

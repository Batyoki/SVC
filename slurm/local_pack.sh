#!/bin/bash
# Run a cpu_pack generator's pending commands on the login node instead of the cpu partition, which queues behind
# pending GPU jobs. Low priority and a small worker count so the shared login node stays responsive.
#   nohup bash slurm/local_pack.sh slurm/reeval_v2.py 8 > outputs/slurm/local_pack_reeval.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
GEN=$1; P=${2:-8}
export PATH=$HOME/.conda/envs/svc/bin:$PATH OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
LOG=outputs/slurm/local_pack_$(basename "$GEN" .py); mkdir -p "$LOG"
for round in $(seq 1 20); do
  python "$GEN" pending | grep . > "$LOG/round$round.txt"   # the generator prints a blank line when done
  [ -s "$LOG/round$round.txt" ] || break
  echo "[$(date '+%F %T')] round $round: $(grep -c . "$LOG/round$round.txt") pending, $P workers"
  nl -nln -w1 -s' ' "$LOG/round$round.txt" | xargs -P "$P" -I{} bash -c '
    set -- {}; i=$1; shift
    nice -n 15 "$@" > '"$LOG"'/r'"$round"'_$i.log 2>&1 && echo "[$(date +%T)] done $i" || echo "[$(date +%T)] fail $i"'
done
python "$GEN" status | tail -3

#!/bin/bash
# Keep one slurm/cpu_pack.sbatch job queued on the cpu partition (QOS cpuonly: one 10-minute, 36-CPU job at a time)
# until the generator reports nothing pending. Run detached on the login node:
#   nohup bash slurm/cpu_pack_loop.sh slurm/reeval_v2.py svc-reeval > outputs/slurm/cpu_pack_loop_reeval.log 2>&1 &
# Stop it with: pkill -f "cpu_pack_loop.sh slurm/reeval_v2.py"   (a queued pack can be left to finish or scancel'ed)
set -u
cd "$(dirname "$0")/.."
GEN=$1; NAME=${2:-svc-cpupack}; PY=${PY:-$HOME/.conda/envs/svc/bin/python}
while true; do
  n=$($PY "$GEN" pending 2>/dev/null | grep -c .)
  if [ "$n" -eq 0 ]; then echo "[$(date '+%F %T')] nothing pending, done"; $PY "$GEN" status | tail -3; exit 0; fi
  if [ -z "$(squeue -h -u "$USER" -n "$NAME" -o %i)" ]; then
    j=$(sbatch --parsable --job-name="$NAME" slurm/cpu_pack.sbatch "$GEN")
    echo "[$(date '+%F %T')] $n pending -> submitted $j"
  fi
  sleep 120
done

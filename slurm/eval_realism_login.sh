#!/bin/bash
# Test-time real-servo effects on finished RL policies (svc/rl/eval_realism.py), login node, nice 15 (2026-11-28).
# Re-run safely: finished conditions are skipped. Covers every finished weight-sort / peg-v2 run that reads current.
#   nohup bash slurm/eval_realism_login.sh > outputs/slurm/eval_realism_login.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export PATH=$HOME/.conda/envs/svc/bin:$PATH OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
CONDS="backlash30 hunt15 bias20 bias20_v3 stack stack_v3 clean_v3"
for run in data/rl_tasks/weight_sort/vx300s/{svc,svc_h10,cat,current}-residualgripperTrue_s? \
           data/rl_tasks/peg_insert_v2/vx300s/{svc,cat}-peg_search_s?; do
  [ -f $run/ppo.zip ] && [ -f $run/vecnorm.pkl ] || { echo "not finished: $run"; continue; }
  for c in $CONDS; do
    [ -f $run/eval_realism/$c.json ] && [ "$(python -c "import json;print(json.load(open('$run/eval_realism/$c.json'))['n'])")" = 150 ] && continue
    nice -n 15 python -m svc.rl.eval_realism $run --cond $c --workers 6 2>&1 | grep -v pynvml | tail -1
  done
done
echo "[$(date '+%F %T')] done"

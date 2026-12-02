#!/bin/bash
# Estimator v3 (current-bias column, svc/estimator/svc_estimator_v3.py) vs v1 / v2 on the bias-affected episode sets
# (2026-11-28), login node, 8 processes at nice 15. One JSON per source in report/review/audit_v3/.
#   nohup bash slurm/audit_v3_login.sh [src_name ...] > outputs/slurm/audit_v3_login.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export PATH=$HOME/.conda/envs/svc/bin:$PATH OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OUT=report/review/audit_v3; mkdir -p $OUT
declare -A SRC=([clean]="" [wa_bias]=data/wave_a/vx_bias/probe [wa_all]=data/wave_a/vx_all/probe
  [wb_bias10]=data/wave_b/vx_bias10/probe [wb_bias20]=data/wave_b/vx_bias20/probe
  [wb_stack_mid]=data/wave_b/vx_stack_mid/probe [wb_stack_high]=data/wave_b/vx_stack_high/probe
  [wc_stack_c]=data/wave_c/vx_stack_c/probe)
names=${@:-clean wa_bias wb_bias10 wb_bias20 wa_all wb_stack_mid wb_stack_high}
for n in $names; do
  [ -f $OUT/$n.json ] && { echo "skip $n"; continue; }
  echo "[$(date '+%F %T')] $n"
  nice -n 15 python -m analysis.audit_estimator_v3 --robots vx300s --episodes 100 140 --variants v1 v2 v3 \
    --src "${SRC[$n]}" --workers 8 --out $OUT/$n.json > $OUT/$n.txt 2>&1 || echo "fail $n"
  tail -6 $OUT/$n.txt
done

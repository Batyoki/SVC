#!/bin/bash
# Re-render one LIBERO suite's demos for each listed condition (images redrawn from the replay logs and
# estimates; failed replays dropped for all conditions alike). CPU-only drawing, but LIBERO needs EGL to import.
#   sbatch slurm/libero_render.sbatch libero_object plain oracle
#   OUT=policy_datasets_v2 ARROW=0.15 sbatch slurm/libero_render.sbatch libero_object markers ...   (main sweep style)
#SBATCH --job-name=svc-render
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=outputs/slurm/%x_%j.log
source slurm/common.sh
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
P=${LIBERO_ENV:-$HOME/.conda/envs/svc-libero}/bin/python
SUITE=$1; shift
OUT=$SVC_DATA/${OUT:-policy_datasets}
STYLE=${ARROW:+--arrow-max-frac $ARROW}
for c in "$@"; do echo $c; done | xargs -P 8 -I{} sh -c "$P -m svc.data.libero_replay render --suite $SUITE --condition {} \
  --logs $SVC_DATA/libero_logs --estimates $SVC_DATA/libero_estimates --out $OUT $STYLE > outputs/slurm/render_${OUT##*/}_${SUITE}_{}.txt 2>&1; echo {} \$?"
du -sh $OUT/$SUITE/*
! grep -l Traceback outputs/slurm/render_${OUT##*/}_${SUITE}_*.txt   # any failed condition fails the job

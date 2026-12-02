# Sourced by every job script. Override SVC_ENV / SVC_DATA in your shell before sbatch if needed.
export SVC_ROOT=${SVC_ROOT:-/export/home/kote/yash/BTP}
export SVC_ENV=${SVC_ENV:-/export/home/kote/.conda/envs/svc}
export SVC_DATA=${SVC_DATA:-$SVC_ROOT/data}
# On 2026-10-27 compute nodes read /export/home at ~3 s per file open, so a Python start from the shared env took
# minutes. It has since recovered; if it recurs, SVC_STAGE_ENV=1 copies one tarball of the env (tar -cf svc.tar -C ~/.conda/envs svc) to node-local
# /tmp once per node and runs from there.
if [ "${SVC_STAGE_ENV:-0}" = "1" ] && [ -f "${SVC_ENV_TAR:-$HOME/envs_packed/svc.tar}" ]; then
  LOCAL=/tmp/$USER/svc_env
  if [ ! -x "$LOCAL/svc/bin/python" ] || [ "${SVC_ENV_TAR:-$HOME/envs_packed/svc.tar}" -nt "$LOCAL/.stamp" ]; then
    mkdir -p $LOCAL && (flock 9; tar -xf "${SVC_ENV_TAR:-$HOME/envs_packed/svc.tar}" -C $LOCAL && touch $LOCAL/.stamp) 9>$LOCAL.lock
  fi
  export SVC_ENV=$LOCAL/svc
fi
export PATH=$SVC_ENV/bin:$PATH
export MUJOCO_GL=${MUJOCO_GL:-egl}
export WANDB_MODE=${WANDB_MODE:-offline}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
cd $SVC_ROOT
mkdir -p outputs/slurm
echo "host=$(hostname) job=${SLURM_JOB_ID} task=${SLURM_ARRAY_TASK_ID} git=$(git -C $SVC_ROOT rev-parse --short HEAD 2>/dev/null)"

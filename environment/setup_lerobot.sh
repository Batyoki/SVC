#!/bin/bash
# "svc-lerobot": LeRobot (ACT, Diffusion Policy) + gym-aloha for the bimanual ViperX/VX300s tasks.
set -euo pipefail
CONDA=${CONDA:-/export/apps/anaconda/anaconda-24.1.1/bin/conda}
ENV=${ENV:-$HOME/.conda/envs/svc-lerobot}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
[ -d "$ENV" ] || $CONDA create -y -p "$ENV" python=3.10
"$ENV/bin/pip" install "lerobot[aloha]" trimesh h5py hydra-core omegaconf pytest
"$ENV/bin/pip" install -e "$ROOT" --no-deps
"$ENV/bin/python" -c "import lerobot, gym_aloha; print('lerobot', lerobot.__version__)"

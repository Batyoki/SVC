#!/bin/bash
# Main env "svc": estimator, simulation, rendering, observability. Cloned from the CamPose env
# (know_your_camera: mujoco 3.10, robosuite 1.5.1, ManiSkill 3, torch cu128) so the two stay independent.
# Already built on this machine; rerun only to rebuild elsewhere.
set -euo pipefail
CONDA=${CONDA:-/export/apps/anaconda/anaconda-24.1.1/bin/conda}
ENV=${ENV:-$HOME/.conda/envs/svc}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
[ -d "$ENV" ] || $CONDA create -y -p "$ENV" --clone "$HOME/.conda/envs/know_your_camera"
"$ENV/bin/pip" install hydra-core omegaconf h5py trimesh scipy pytest
"$ENV/bin/pip" install -e "$ROOT" --no-deps
[ -d "$ROOT/third_party/mujoco_menagerie" ] || \
  git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie "$ROOT/third_party/mujoco_menagerie"
"$ENV/bin/python" -m pytest -q "$ROOT/tests"

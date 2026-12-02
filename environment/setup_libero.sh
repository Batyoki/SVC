#!/bin/bash
# "svc-libero": LIBERO benchmark + BC-Transformer. Separate env because LIBERO pins robosuite 1.4.
# torch cu121 (not LIBERO's cu113) so jobs also run on the H100 node (sm_90).
set -euo pipefail
CONDA=${CONDA:-/export/apps/anaconda/anaconda-24.1.1/bin/conda}
ENV=${ENV:-$HOME/.conda/envs/svc-libero}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
[ -d "$ENV" ] || $CONDA create -y -p "$ENV" python=3.10
P="$ENV/bin/pip"
$P install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
$P install "mujoco==3.2.7" "robosuite==1.4.1" "bddl==1.0.1" "robomimic==0.2.0" "numpy<2" "hydra-core==1.2.0" \
    easydict einops thop "transformers==4.40.2" h5py opencv-python-headless matplotlib cloudpickle "gym==0.25.2" future \
    trimesh scipy omegaconf wandb pytest
[ -d "$ROOT/third_party/LIBERO" ] || git clone https://github.com/Lifelong-Robot-Learning/LIBERO "$ROOT/third_party/LIBERO"
# LIBERO has no top-level __init__.py, so only the path-based (compat) editable mode finds it
$P install -e "$ROOT/third_party/LIBERO" --no-deps --config-settings editable_mode=compat
$P install -e "$ROOT" --no-deps
# LIBERO asks for its config path interactively on first import; write it up front
mkdir -p "$HOME/.libero"
L="$ROOT/third_party/LIBERO/libero/libero"
cat > "$HOME/.libero/config.yaml" <<YAML
benchmark_root: $L
bddl_files: $L/bddl_files
init_states: $L/init_files
datasets: $ROOT/data/libero_datasets
assets: $L/assets
YAML
"$ENV/bin/python" -c "from libero.libero import benchmark; print('LIBERO suites:', list(benchmark.get_benchmark_dict()))"
echo "Datasets: $ENV/bin/python $ROOT/third_party/LIBERO/benchmark_scripts/download_libero_datasets.py --datasets libero_object --use-huggingface"

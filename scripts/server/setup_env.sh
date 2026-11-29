#!/usr/bin/env bash
# One-time setup on the cluster LOGIN node (it has internet; compute nodes may not).
#   bash scripts/server/setup_env.sh
# Optional env vars:
#   TORCH_CUDA=cu121   PyTorch CUDA wheel tag; must be supported by the node's driver (see `nvidia-smi`)
#   PYTHON=python3.11  interpreter used to create .venv
set -euo pipefail
cd "$(dirname "$0")/../.."

TORCH_CUDA="${TORCH_CUDA:-cu121}"
PYTHON="${PYTHON:-python3}"

# Many clusters need modules first. Uncomment / adapt, e.g.:
# module load python/3.11

echo "== Python: $($PYTHON --version)"
if [ ! -d .venv ]; then
  "$PYTHON" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/${TORCH_CUDA}"
# everything else except torch (already installed) and streamlit (demo only, laptop)
grep -v -E '^(torch|torchvision|streamlit)\b' requirements.txt | python -m pip install -r /dev/stdin
python -m pip install pytest

echo "== Tests"
python -m pytest -q

echo "== Config"
if [ ! -f configs/server.yaml ]; then
  echo "configs/server.yaml missing: cp configs/server.example.yaml configs/server.yaml and edit data_root/output_root"
  exit 1
fi

echo "== RETFound weights (needs: huggingface-cli login, done once by you)"
python -m src.age_model.retfound --config configs/server.yaml --download-only

echo "Setup complete. Next: see docs/GPU_SERVER.md (finetune.sbatch, AutoMorph setup)"

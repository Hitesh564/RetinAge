#!/usr/bin/env bash
# One-time AutoMorph setup on the cluster LOGIN node (needs internet). Run from the project root:
#   bash scripts/automorph/setup_automorph.sh
# Creates the conda env `automorph` (Python 3.11, separate from .venv) and clones AutoMorph into
# third_party/AutoMorph. The repo ships its 50 model checkpoints (~1.8 GB), so no other download.
# Optional env vars: TORCH_CUDA=cu121 (PyTorch wheel tag), AUTOMORPH_REF=<commit/tag to pin>.
set -euo pipefail
cd "$(dirname "$0")/../.."

TORCH_CUDA="${TORCH_CUDA:-cu121}"
REPO_DIR="third_party/AutoMorph"

# module load anaconda   # or miniconda; adapt to your cluster
command -v conda >/dev/null || { echo "conda not found: load your cluster's anaconda/miniconda module"; exit 1; }
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

if [ ! -d "$REPO_DIR/.git" ]; then
  mkdir -p third_party
  git clone https://github.com/rmaphoh/AutoMorph.git "$REPO_DIR"
fi
if [ -n "${AUTOMORPH_REF:-}" ]; then git -C "$REPO_DIR" checkout "$AUTOMORPH_REF"; fi
git -C "$REPO_DIR" rev-parse HEAD > third_party/AUTOMORPH_COMMIT
echo "== AutoMorph at commit $(cat third_party/AUTOMORPH_COMMIT)"

if ! conda env list | grep -q "^automorph "; then
  conda create -y -n automorph python=3.11
fi
conda activate automorph

# PyTorch via pip, not conda: the conda build failed before with `undefined symbol: iJIT_NotifyEvent`.
python -m pip install --upgrade pip
cat > /tmp/automorph_constraints.txt <<EOF
torch==2.3.1
torchvision==0.18.1
numpy==1.26.4
pillow==10.3.0
setuptools<81
EOF
python -m pip install torch==2.3.1 torchvision==0.18.1 --index-url "https://download.pytorch.org/whl/${TORCH_CUDA}"
python -m pip install -r "$REPO_DIR/requirement.txt" -c /tmp/automorph_constraints.txt \
  --extra-index-url "https://download.pytorch.org/whl/${TORCH_CUDA}"
python -m pip install efficientnet_pytorch==0.7.1 --no-deps
python -m pip install "setuptools<81" numpy==1.26.4 pillow==10.3.0   # disc step needs pkg_resources

python - <<'EOF'
import torch, numpy, PIL, pkg_resources  # noqa: F401  (pkg_resources must import)
print("torch", torch.__version__, "| numpy", numpy.__version__, "| CUDA build", torch.version.cuda)
EOF
echo "AutoMorph env ready. Pilot: sbatch --array=0 scripts/slurm/automorph.sbatch  (with BATCHES=pilot)"

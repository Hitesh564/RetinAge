#!/usr/bin/env bash
# Stage 3: RETFound embeddings on one GPU.  Submit from the project root:
#   sbatch scripts/slurm/embeddings.sbatch            # smoke test (64 images) then the full run
#   SMOKE_ONLY=1 sbatch scripts/slurm/embeddings.sbatch
# The run is resumable: if the job hits the time limit, submit it again and it continues.
#
# EDIT the partition / account lines for your cluster (`sinfo -s` lists partitions).
#SBATCH --job-name=rag-embeddings
#SBATCH --partition=gpu
##SBATCH --account=CHANGE_ME
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs

# module load python/3.11   # if the login-node setup needed modules, load the same ones here
# shellcheck disable=SC1091
source .venv/bin/activate
export HF_HUB_OFFLINE=1        # weights were cached on the login node by setup_env.sh
export PYTHONUNBUFFERED=1
CONFIG="${CONFIG:-configs/server.yaml}"

echo "== $(date) on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

python -m src.age_model.extract_embeddings --config "$CONFIG" --limit 64
if [ "${SMOKE_ONLY:-0}" = "1" ]; then exit 0; fi

python -m src.age_model.extract_embeddings --config "$CONFIG"
echo "== done $(date)"

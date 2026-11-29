#!/usr/bin/env bash
# Approach C: RETFound with the last 4 blocks unfrozen (linear probe -> fine-tune), one GPU.
# Submit from the project root after setup_env.sh:
#   sbatch scripts/slurm/finetune.sbatch
#   EPOCHS=1 sbatch scripts/slurm/finetune.sbatch     # quick end-to-end check first (recommended)
# Needs: Data/, outputs/tables/master_table.csv, cached RETFound weights (setup_env.sh).
# Writes: outputs/models/retfound_finetuned.pt, outputs/tables/*_finetune.*, figures/finetune_curve.png
#
# EDIT the partition / account lines for your cluster (`sinfo -s` lists partitions).
#SBATCH --job-name=rag-finetune
#SBATCH --partition=gpu
##SBATCH --account=CHANGE_ME
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs

# module load python/3.11   # same modules as in setup_env.sh, if any
# shellcheck disable=SC1091
source .venv/bin/activate
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
CONFIG="${CONFIG:-configs/server.yaml}"

echo "== $(date) on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

EXTRA=()
if [ -n "${EPOCHS:-}" ]; then EXTRA+=(--epochs "$EPOCHS"); fi
python -m src.age_model.finetune_retfound --config "$CONFIG" ${EXTRA[@]+"${EXTRA[@]}"}
echo "== done $(date)"

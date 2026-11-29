#!/usr/bin/env bash
# Stage 7: AutoMorph on GPU, one Slurm array task per batch. Submit from the project root.
#
#   1) pilot (50 varied images; time it and check the masks by eye):
#        BATCHES=pilot sbatch --array=0 scripts/slurm/automorph.sbatch
#   2) all batches, one at a time (safe default):
#        sbatch --array=0-31%1 scripts/slurm/automorph.sbatch
#      After the pilot shows batches don't interfere, raise concurrency, e.g. --array=0-31%3.
#   Re-submitting is safe: finished batches (DONE marker) are skipped.
#
# EDIT the partition / account lines for your cluster.
#SBATCH --job-name=rag-automorph
#SBATCH --partition=gpu
##SBATCH --account=CHANGE_ME
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs
# module load anaconda   # same as in setup_automorph.sh

if [ "${BATCHES:-}" = "pilot" ]; then
  BATCH="pilot"
else
  BATCH="$(printf 'batch_%03d' "${SLURM_ARRAY_TASK_ID:?submit with --array}")"
fi
echo "== $(date) $BATCH on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv
bash scripts/automorph/run_batch.sh "$BATCH"

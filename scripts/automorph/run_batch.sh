#!/usr/bin/env bash
# Run AutoMorph on one batch list, in its own data folder. Run from the project root:
#   bash scripts/automorph/run_batch.sh batch_000      (or: pilot)
#
# Layout (AUTOMORPH_DATA = outputs/automorph/runs/<batch>):
#   images/                      symlinks to the original full-resolution images (no copies)
#   resolution_information.csv   written by AutoMorph's generate_resolution.py (default 0.008)
#   Results/                     AutoMorph's own output (run.sh wipes only THIS batch's Results)
#   DONE                         written at the end; a finished batch is skipped on re-runs
#   timing.txt                   seconds and image count, for planning
set -euo pipefail
cd "$(dirname "$0")/../.."
PROJECT="$(pwd)"
BATCH="${1:?usage: run_batch.sh <batch name, e.g. batch_000 or pilot>}"
CONFIG="${CONFIG:-configs/server.yaml}"

LIST="$PROJECT/outputs/automorph/batches/${BATCH}.txt"
RUN="$PROJECT/outputs/automorph/runs/${BATCH}"
REPO="$PROJECT/third_party/AutoMorph"
[ -f "$LIST" ] || { echo "missing $LIST: run python -m src.vessels.prepare_automorph_batches first"; exit 1; }
[ -d "$REPO" ] || { echo "missing $REPO: run scripts/automorph/setup_automorph.sh first"; exit 1; }
if [ -f "$RUN/DONE" ]; then echo "$BATCH already done, skipping"; exit 0; fi

# data_root from the config (same value the Python pipeline uses)
DATA_ROOT="$("$PROJECT/.venv/bin/python" -c "from src.common import load_config; print(load_config('$CONFIG').data_root)")"

rm -rf "$RUN/images" "$RUN/Results" "$RUN/resolution_information.csv"
mkdir -p "$RUN/images"
n=0
while IFS= read -r rel; do
  [ -n "$rel" ] || continue
  ln -s "$DATA_ROOT/$rel" "$RUN/images/$(basename "$rel")"
  n=$((n + 1))
done < "$LIST"
echo "== $BATCH: $n images linked into $RUN/images"

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate automorph
export AUTOMORPH_DATA="$RUN"

start=$(date +%s)
cd "$REPO"
python generate_resolution.py          # every image MUST be listed, or AutoMorph silently skips it
listed=$(($(wc -l < "$RUN/resolution_information.csv") - 1))
[ "$listed" -eq "$n" ] || { echo "resolution_information.csv lists $listed of $n images"; exit 1; }
bash run.sh
end=$(date +%s)

m0=$(find "$RUN/Results/M0/images" -name '*.png' 2>/dev/null | wc -l)
echo "seconds=$((end - start)) images=$n m0_outputs=$m0" | tee "$RUN/timing.txt"
[ -f "$RUN/Results/M3/Macular_Features.csv" ] || { echo "no Macular_Features.csv: AutoMorph failed"; exit 1; }
rm -rf "$RUN/images"                    # links only; the originals stay in Data/
date > "$RUN/DONE"
echo "== $BATCH done in $((end - start)) s ($m0 of $n images preprocessed)"

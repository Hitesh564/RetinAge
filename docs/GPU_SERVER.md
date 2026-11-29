# University GPU cluster (SSH + Slurm): one visit

What runs on the cluster, and why:

| Job | Why GPU | sbatch file | Output brought back |
|---|---|---|---|
| **Approach C**: RETFound, last 4 blocks unfrozen (LP-FT) | backward passes through ViT-L | `scripts/slurm/finetune.sbatch` | `outputs/tables/*_finetune.*`, `figures/finetune_curve.png` |
| **Stage 7**: AutoMorph (vessels, artery/vein, disc, features) | Linux pipeline with a GPU ensemble | `scripts/slurm/automorph.sbatch` | `outputs/automorph/runs/*/Results/{M0,M1,M3}` CSVs (+ masks for Stage 10) |
| *(optional)* Stage 3 for approach A | only if the laptop run fails | `scripts/slurm/embeddings.sbatch` | `outputs/embeddings/` |

Approach A (frozen RETFound + ridge) runs on the laptop. Commands marked *(laptop)* run in PowerShell
from the project folder; *(server)* run in the SSH session.

## 1. Copy data, table and code *(laptop)*

```powershell
.venv\Scripts\python -m src.data.transfer_list                       # outputs/transfer/data_files.txt
tar -cf rag_data.tar -C Data -T outputs/transfer/data_files.txt      # ~12.6 GB: only images the pipeline uses
scp rag_data.tar <user>@<server>:~/
scp outputs/tables/master_table.csv <user>@<server>:~/
```
Code: push to a **private** GitHub repo and `git clone` it on the server, or `scp -r` the project folder
without `Data/`, `.venv/`, `venv/` and `outputs/`. The master table is git-ignored (BRSET licence), so it is
copied separately above.

## 2. One-time setup *(server, login node, has internet)*

```bash
cd ~/Retinal
mkdir -p Data outputs/tables logs
tar -xf ~/rag_data.tar -C Data && mv ~/master_table.csv outputs/tables/
cp configs/server.example.yaml configs/server.yaml     # set data_root: Data and output_root: outputs
sinfo -s                                               # find the GPU partition name -> edit #SBATCH --partition in scripts/slurm/*.sbatch
nvidia-smi                                             # (on a GPU node) CUDA version -> TORCH_CUDA below

huggingface-cli login                                  # you type the token yourself
TORCH_CUDA=cu121 bash scripts/server/setup_env.sh      # .venv + CUDA torch + tests + RETFound weights into the HF cache
TORCH_CUDA=cu121 bash scripts/automorph/setup_automorph.sh   # conda env `automorph` + AutoMorph clone (~1.8 GB of models)
.venv/bin/python -m src.vessels.prepare_automorph_batches --config configs/server.yaml   # 32 batches + pilot
```
If the cluster uses modules (`module avail`), load python/anaconda before these scripts and uncomment the
matching `module load` lines in the sbatch files.

## 3. Submit *(server)*. Approach C and the AutoMorph pilot can run at the same time

```bash
EPOCHS=1 sbatch scripts/slurm/finetune.sbatch                 # quick end-to-end check of approach C
BATCHES=pilot sbatch --array=0 scripts/slurm/automorph.sbatch  # 50 varied images: timing + mask QC
squeue -u $USER ; tail -f logs/<job>.out
```
When both look right:
```bash
sbatch scripts/slurm/finetune.sbatch                           # full fine-tune (15 epochs max, early stopping)
sbatch --array=0-31%1 scripts/slurm/automorph.sbatch           # all batches, one at a time
```
- Read `outputs/automorph/runs/pilot/timing.txt` to plan: seconds per batch × 32. If batches don't
  interfere (the pilot finishes cleanly), raise concurrency with `%2` or `%3`.
- Batches are ordered **healthy_train → healthy_test → disease pool** (disease pool shuffled), so a partial
  run is still usable: report it as "AutoMorph on N images".
- Anything can be re-submitted: finished AutoMorph batches are skipped (`DONE` marker).

## 4. Bring results back *(laptop)*

```powershell
scp <user>@<server>:~/Retinal/outputs/tables/*finetune* outputs/tables/
scp <user>@<server>:~/Retinal/outputs/figures/finetune_curve.png outputs/figures/
scp -r <user>@<server>:~/Retinal/outputs/automorph/runs outputs/automorph/     # CSVs + masks; large, or copy Results/M3 + M1 + M0/crop_info.csv only
```
Then on the laptop: `python -m src.gap.bias_correction --model finetune`, then the same for
`src.analysis.disease_groups` and `src.analysis.fairness`.

## Appendix: Stage 3 on the cluster (only if needed)

`sbatch scripts/slurm/embeddings.sbatch` (64-image smoke test, then the full run, resumable), then copy
`outputs/embeddings/` back (~36 MB).

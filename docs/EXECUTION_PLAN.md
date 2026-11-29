# Retinal Age Gap — Execution Plan

Source of truth for *what* to build: `docs/RETINAL_AGE_GAP_IMPLEMENTATION_SPEC.md`.
This file is *how and in what order* we execute it, plus everything the survey found
that the spec gets wrong or does not know.

---

## A. What the survey found (2026-11-28)

### A1. Old code — two places, not one
| Location | What it is | Spec's "old implementation"? |
|---|---|---|
| `Desktop/Retinal/src/*.py`, `Notebooks/DataPreprocessing.ipynb`, `model.pth` (16 MB) | Early EfficientNet-B0 prototype, ODIR only, 200-sample smoke run, CLAHE, 80/20 split | No: an earlier prototype |
| `Desktop/Retinal Final/` (own git repo) | `training/` has train_retfound_final.py, gradcam.py, evaluate_ensemble.py, shap_analysis.py, vessel_segmentation_12.py, extract_vascular_feature.py (Frangi); plus FastAPI `backend/`, Next.js `frontend/`, tests | **Yes**: the version the spec criticises (val MAE 6.99, R² 0.64) |

No trained RETFound weights are on disk (`Retinal Final/backend/models/` is empty). `Desktop/Retinal DL` also exists; not inspected.

### A2. Data — present and correct, paths differ from spec §4
```
Data/ODIR-5K/data.xlsx                                         3,500 patients
Data/ODIR-5K/Training Images/*.jpg                             7,000 (all xlsx images present)
Data/ODIR-5K/Testing Images/*.jpg                              1,000 (no labels → unused)
Data/BRSET/brazilian-ophthalmological-1.0.2/label_brset.csv   16,266 rows / 8,524 patients
Data/BRSET/brazilian-ophthalmological-1.0.2/fundus_photos/    16,261 jpg (5 unaged rows lack a file: harmless)
```
Folder is `Data/` (capital D), the CSV is `label_brset.csv` (not `labels_brset.csv`), and there's a version subfolder.

### A3. Sanity numbers vs spec §4 (computed on the real files)
| Check | Spec | Actual | Note |
|---|---|---|---|
| BRSET aged images / patients | 10,821 / 5,650 | **10,820 / 5,649** | off by one |
| quality Adequate (aged) | 9,858 | **9,857** | off by one |
| diabetes = yes | 2,579 | **2,579** | ✔ |
| hypertension | 3,317 | **0 with the spec rule**, 3,320 with the fixed rule | **spec rule broken, see A4** |
| BRSET healthy (patient rule) | ≈2,318 | **2,318 images / 1,281 patients** | ✔ after fixes |
| BRSET healthy > 70 y | ≈282 | **218** | update limitation text |
| ODIR bad-quality eyes (keyword list) | — | 435 / 7,000 | |
| ODIR N==1 patients | — | 1,140 (→ ≤2,280 images) | |

### A4. Spec corrections (data-level fixes, not a redesign)
1. **Hypertension:** in v1.0.2 comorbidities are in English (`hypertension`, `diabetes, hypertension`, ...).
   Rule becomes `comorbidities.lower() contains "hypertension" OR "sah"`.
2. **`diabetes` values are `yes` / `No`**: compare lower-cased.
3. Column names: `insulin` (not `insuline`), `drusen` (not `drusens`), `illumination` (not `iluminaton`).
4. The 13 finding columns are confirmed: diabetic_retinopathy, macular_edema, scar, nevus, amd,
   vascular_occlusion, hypertensive_retinopathy, drusen, hemorrhage, retinal_detachment,
   myopic_fundus, increased_cup_disc, other (all 0/1).
5. `diabetes_time_y`: 43 values have comma decimals, as the spec says.

### A5. Environment
- **No NVIDIA GPU.** Intel integrated graphics, Core Ultra 5 125U, 16 GB RAM. `torch 2.11.0+cpu`.
- Python 3.12.6 (system and existing `venv/`). Spec says 3.10/3.11, but every listed library supports 3.12.
- Disk: 80 GB free on C:.
- RETFound weights not downloaded yet; HF cache has no RETFound entry.
- WSL has only `docker-desktop`, so AutoMorph goes to **Colab** (as the spec recommends).

---

## B. Compute strategy (decided 2026-11-28)

Two machines, one codebase, one config per machine (`configs/config.yaml` on the laptop,
`configs/server.yaml` with `inherit: config.yaml` on the university GPU server). No Colab.

| Stage | Where | Why |
|---|---|---|
| 0, 1, 2 | Laptop | Tables only; seconds to minutes |
| **3 RETFound embeddings** | **Laptop CPU** (decided 2026-11-28) | Measured 0.89 s per ViT-L forward + 0.13 s preprocessing → ~10 h for 17,820 images × 2 (flip TTA), resumable in 36 parts of 500. Cheaper than transferring 12.6 GB + cluster setup. The GPU path stays documented in `docs/GPU_SERVER.md` |
| 4, 5, 6 | Laptop | Ridge/OLS on 1024-d features; minutes |
| **7 AutoMorph** | **University GPU (Linux)** | AutoMorph is a Linux pipeline (bash `run.sh`, conda env); its M2 ensemble needs a GPU |
| 8, 9 | Laptop | Tabular stats + XGBoost/SHAP |
| **10 Occlusion + deletion test** | **University GPU** | ≈35K ViT-L forwards |
| 11 DINOv2/ImageNet comparison (optional) | University GPU | More embeddings |
| 12 Report + Streamlit | Laptop | Uses precomputed artefacts |

**What crosses between machines:**
- Laptop → server: the repo (git), `Data/` (once, ~17.6 GB via `rsync`/`scp`), `outputs/tables/master_table.csv`.
- Server → laptop: `outputs/embeddings/*.npz` (~35 MB in float16), `outputs/automorph/` (M3 CSVs + masks),
  Stage 10 tables/figures.

### Age models compared (decided 2026-11-28; 2-3 day budget)
| | Approach | Where | Code |
|---|---|---|---|
| A | RETFound fully frozen + ridge head (linear probe) | laptop (Stage 3 ~9 h, ridge ~2 min) | `fit_ridge.py` |
| C | RETFound, last 4 blocks unfrozen, LP-FT (ridge-initialised head, early stopping on healthy_val) | GPU cluster | `finetune_retfound.py`, `scripts/slurm/finetune.sbatch` |
| ref | Old EfficientNet / old fine-tuned RETFound | not retrained | quoted from earlier results (validation scores, all-eye training) |

Both A and C feed the same Stages 5-6 (`--model ridge|finetune`) and are scored on the same healthy_test.

### Why "training" is not fine-tuning here
In the new architecture **RETFound is frozen**. "Training" is two cheap steps:
1. **Stage 3:** run the pretrained encoder once over every image and save a 1024-d embedding (GPU).
2. **Stage 4:** fit a ridge regression from embeddings to age on healthy_train only (CPU, minutes).

We only need the **weights file** (`RETFound_mae_natureCFP.pth` on Hugging Face). The architecture comes
from `timm` (`vit_large_patch16_224`), so the RETFound GitHub repo is not needed as code.

### AutoMorph inside the project (no Colab)
- Clone `github.com/rmaphoh/AutoMorph` into `third_party/AutoMorph` (git-ignored; pin the commit hash in
  `scripts/setup_automorph.sh`). It keeps its own conda env, `automorph` (Python 3.11), separate from `.venv`.
- Our code drives it: `src/vessels/prepare_automorph_batches.py` writes priority-ordered batch lists, and
  `scripts/run_automorph.sh <batch>` copies a batch into `AutoMorph/images/`, runs
  `generate_resolution.py` and then `run.sh`, and **copies `Results/` out to `outputs/automorph/<batch>/`
  before the next batch** (because `run.sh` begins with `rm -rf ./Results/*`).
- Apply the known setup fixes from spec §7 (PyTorch reinstall for `iJIT_NotifyEvent`, `setuptools<81`).
- Native Windows is not supported by AutoMorph; on the laptop the only option would be WSL2 (CPU only, slow).
  The server is the right place.

---

## C. Step-by-step execution

Each step ends with a **checkpoint**: real outputs are shown before moving on.

### Step 0: Restructure ✅ done
- `legacy/prototype_effnet/` ← moved this repo's EfficientNet prototype (git history kept).
- `legacy/retinal_final/` ← copied `Retinal Final/training/` + READMEs (original folder untouched).
- Spec in `docs/`; §3 layout; `configs/config.yaml` (+ `server.example.yaml`); `src/common.py`;
  `pyproject.toml` (ruff + pytest); `requirements*.txt`; `.venv` (Python 3.12, CPU torch); `tests/`.

### Step 1: Master table (Stage 1, laptop) ✅ done
- `build_master_table.py` with the A4 fixes, `--check-images`; unit tests for the parsing rules.
- **Checkpoint 1:** per-dataset summary reproducing A3 (BRSET healthy 2,318, htn 3,320, dm 2,579).

### Step 2: Splits (Stage 2, laptop) ✅ done
- Patient-level 70/15/15 stratified by dataset × age band, seed 42; leakage assert + test.
- **Checkpoint 2:** images / patients / mean age per split × dataset.

### Step 3: RETFound embeddings (Stage 3). **First GPU session.**
- ✅ Code: `src/age_model/{preprocess,retfound,embeddings_io,extract_embeddings}.py`, unit-tested with a tiny
  random ViT (preprocessing geometry, checkpoint rules, pre-norm feature, flip TTA, resume, manifest lock).
- ✅ Cluster: `scripts/server/setup_env.sh`, `scripts/slurm/embeddings.sbatch`, `src/data/transfer_list.py`
  (12.6 GB, 17,822 files), step-by-step guide in `docs/GPU_SERVER.md`.
- ✅ RETFound access granted; weights downloaded (3.95 GB). Real-weights smoke test on 16 images passed
  (294 tensors loaded, no missing encoder keys; 1024-d, no NaN, mean feature SD 0.171).
- ⏳ Full run on the laptop CPU started 2026-11-28 22:53.
- **Checkpoint 3:** "RETFound loaded", no NaNs, std > 0, n embeddings = n usable images.

### Step 4: Age model → bias correction → gap validation (Stages 4–6, laptop). **Main finding.**
- Ridge + GroupKFold alpha search, OOF train predictions, `torch_age_model.py` equivalence (1e-3).
- Bias correction on healthy_val; |r after| < 0.05 on healthy_test.
- Disease groups (BH + clustered-SE OLS), diabetes-years dose-response, fairness.
- **Checkpoint 4:** metrics JSON, bias plot, group table, reported as they come out.

### Step 5: AutoMorph (Stage 7, GPU server). Can start right after Step 2, in parallel with 3–4.
- Setup script, batch lists, **time a 50-image batch first**, then decide n (state it as a pilot if partial).
- Visual QC on ~50 varied images; rejection and disc-failure rates.
- **Checkpoint 5:** timing, QC rates, chosen n.

### Step 6: Biomarkers + explanation (Stages 8–9, laptop)
- Import M3, clean, winsorise, normative OLS z (healthy_train only); linear (main) + XGBoost/SHAP.
- **Checkpoint 6:** coefficients, CV R² (expect a modest 5–20%), figures.

### Step 7: WHERE (Stage 10, GPU server)
- Occlusion on AutoMorph M0 images with aligned M2 masks; region enrichment; deletion vs random.
- **Checkpoint 7:** examples, enrichment table, deletion AUCs.

### Step 8: Report card + Streamlit demo (Stage 12, laptop)

### Step 9: Extras (Stage 11). Only on your go.
Conformal → nearest neighbours → cross-population → concept bottleneck → DINOv2/ImageNet.

---

## D. When the GPU is needed

| GPU session | Needs before it starts | Rough length |
|---|---|---|
| ~~#1 Embeddings~~ | Not needed: running on the laptop CPU instead | — |
| #2 AutoMorph | Step 2 done (batch lists), AutoMorph env built | hours; measured on the 50-image batch |
| #3 Occlusion/deletion | Steps 4 + 5 done (ridge model, M0 images + masks) | ~1 h |

Sessions #1 and #2 can be the same visit.

## E. Open items for you
1. Request RETFound access on Hugging Face **now** (approval is manual and can take days).
2. Tell me how the university GPU is accessed (SSH + Slurm / JupyterHub / a remote desktop), which GPU,
   the storage quota, and whether it has internet (pip, Hugging Face, GitHub). This decides the server scripts.

## F. Known limitations to carry into the README
As in spec §9, with "≈282 over 70" corrected to **218 BRSET healthy images over 70** (patient rule, aged > 70).

## G. Decision 2026-11-29 (00:15): laptop only, frozen RETFound only, 2 nights to the presentation

* **No cluster.** Everything runs on the laptop CPU, one heavy job at a time, chained overnight
  (`python -m src.run_pipeline`). The cluster scripts stay in `scripts/` for later.
* **Age model = approach A only** (frozen RETFound + ridge). Approach C (fine-tuning) code stays in
  `src/age_model/finetune_retfound.py` as future work for the portfolio version.
* **AutoMorph on the laptop** (`src/vessels/run_automorph_local.py`): M1 quality model skipped (dataset
  labels give quality), macula-centred features only (2 of 6 M3 scripts), CPU. Batches in priority order
  healthy_train -> healthy_test -> shuffled disease pool, so whatever finishes before the deadline is a
  usable, honestly reported subset ("AutoMorph on N images").
* **Evidence:** every stage writes `outputs/logs/<timestamp>_<stage>.log` (command, config, git commit,
  results); AutoMorph keeps per-step logs and `timing.json` per batch; weights/models in `outputs/models/`.

## H. Deviations from the spec (all deliberate, all recorded in code/config)

| # | Spec | What we do | Why |
|---|---|---|---|
| 1 | Hypertension = comorbidities contains `sah` | `hypertension` **or** `sah` | BRSET v1.0.2 writes English; `sah` matches 0 rows |
| 2 | `diabetes == no` | case-insensitive (`No`) | v1.0.2 spelling |
| 3 | GPU / Colab for embeddings, AutoMorph, occlusion | laptop CPU, chained (`src.run_pipeline`) | user decision; no GPU on the laptop |
| 4 | (optional) fine-tuned comparison | approach C code kept, not run | 2-day budget; frozen RETFound only |
| 5 | Embedding chunk 2000 | 500 | less work lost on interruption |
| 6 | AutoMorph M1 quality model | skipped | dataset labels give quality; saves CPU |
| 7 | AutoMorph full M3 (disc + macular, zones B and C) | macular whole-image + zone B only | spec uses `Macular_Features.csv` only |
| 8 | AutoMorph ensembles (10 vessel, 8x3 A/V) | first network of each (disc/cup keeps all 8) | ~3 min/image on CPU otherwise; smoke test: whole-image features agree within ~1-5%, tortuosity noisier |
| 9 | AutoMorph as-is | run-time launcher fixes Windows paths (all M3 values were -1) | AutoMorph assumes `/` paths |
| 10 | Zone features as reported | CRAE/CRVE must be > 0 and AVR in 0.2-1.6, else missing | AutoMorph divides by its -1 failure code (AVR = -134) |
| 11 | Core set = features 1-7, 11, 12 | 1-7, 11 (CDR moved to extended) | CDR needs the optic disc, often not found |
| 12 | AutoMorph on all images | priority order (800 healthy_train, healthy_test, disease pool, rest) until a deadline | CPU time; reported as "AutoMorph on N images" |
| 13 | Occlusion on ~150 images | requested 45 (5 per group × gap kind); 40 ran: 15 healthy, 15 hypertension, 10 diabetes (too few diabetes-only images with biomarkers in the subset) | ~2 min/image on CPU |
| 14 | AutoMorph steps in sequence | the single-core parts (disc/macula cropping, M3 measurements) of batch N run while batch N+1's networks run; the disc script is split at its `optic_disc_centre` call (output checked pixel-identical, 101/101 maps) | ~4.3 h → ~2.2 h per 500 images on the laptop |
| 15 | Deadline for #12 | `automorph.stop_at = 2026-11-29 21:45`; batches 000-002 complete + the first 250 images of batch_003 (a random prefix of the shuffled disease pool) → 1,796 images with features (actual): all 800 priority healthy_train, all 648 healthy_test, ~300 disease. The rest can continue later with `stop_at: null` (re-read before each batch) | viva next day; explainability must finish overnight |

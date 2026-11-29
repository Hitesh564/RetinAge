# Retinal Age Gap: Implementation Spec (hand-off for a new Claude Code session)

> **To the Claude session reading this:** this is the final, agreed architecture. All design
> decisions below are already made. **Do not redesign. Implement it stage by stage**, show the
> user the results of each stage before starting the next, and stop to ask only where this spec
> says "ASK". The project folder already contains the datasets and the **old** implementation;
> migrate it to this architecture.

---

## 0. Ground rules

1. **Never fabricate results.** Every number, table and figure must come from running code on
   the real data. If a stage can't run (missing data, no GPU, blocked download), say so and stop.
2. **Do not delete the old code.** Move it into `legacy/` untouched (it documents the old
   version and its results). New code goes in `src/`.
3. **Do not push to GitHub** unless the user asks.
4. All paths in **one config file** (`configs/config.yaml`). No hard-coded `C:\...` paths in code.
5. Every stage is a runnable module (`python -m src.<pkg>.<module> --config configs/config.yaml`)
   that **reads** the previous stage's files and **writes** new ones under `outputs/`. Stages
   must be re-runnable, and long ones resumable.
6. Split by **patient**, never by image. Never use healthy val/test or disease-pool images to
   fit the age model.
7. Windows laptop: guard entry points with `if __name__ == "__main__":` (DataLoader workers);
   paths contain spaces (`Training Images`), so always use `os.path.join` / `pathlib`.
8. Wording in outputs and reports: biomarkers are "**associated with**" the gap, never "cause" it.
   The tool is a research prototype, **not a diagnosis**.

---

## 1. The project in brief (so you understand the why)

- **Retinal age** = age predicted from a fundus photo by a model trained on **healthy** eyes only
  (like a growth chart: learn what *normal* aging looks like).
- **Retinal Age Gap (RAG)** = retinal age − chronological age. After **bias correction** it is
  a proxy for biological aging; it must be **validated** (higher in hypertension/diabetes).
- **Two independent branches on the same images:**
  - **A (deep):** frozen RETFound embeddings → ridge → retinal age → corrected gap.
  - **B (measurement):** AutoMorph → vessel/artery-vein/disc segmentation → 12 vascular
    biomarkers → normative z-scores.
  - They are kept independent on purpose, so the explanation is not circular. They are joined
    in the **explainability** stage (and optionally in a concept bottleneck model).
- **Explainability answers:** WHERE (occlusion maps + overlap with vessel masks + deletion
  test), WHAT (biomarker z-scores), WHY (linear regression [main] + XGBoost/SHAP: biomarkers →
  corrected gap, i.e. years per biomarker).

### What was wrong with the old version (context only; don't repeat these mistakes)

| Old | Problem | New |
|---|---|---|
| 80/20 train/val, MAE reported on val | No test set (val used for epoch selection) | Healthy train/val/test 70/15/15 + disease pool |
| Trained on all eyes (incl. diseased) | "Normal aging" learned from sick eyes | Healthy-only training |
| Raw gap | Regression-to-the-mean bias | Bias correction fitted on healthy val |
| No gap validation | "Biological age" never shown | Gap vs hypertension, diabetes, diabetes years, DR grade |
| Frangi + top-15% threshold vessels | Detects image edge (~10% of "vessels") and noise; density ≈ constant; tortuosity formula wrong; no artery/vein | AutoMorph |
| XGBoost: biomarkers → **real age** + SHAP | Explained a different model | Biomarkers → **RETFound's corrected gap** |
| `gradcam.py` (really attention rollout from CLS, no preprocessing) | Wrong token, wrong inputs, wrong name | Occlusion (Captum) + region enrichment + deletion test |
| `train_retfound_final.py` unfroze blocks 10–11 of 24 | Not the "last blocks" | Frozen RETFound + ridge |
| `evaluate_ensemble.py` clamps EfficientNet output | Invalid ensemble | Dropped |

**Old result to quote (honestly):** "Validation MAE 6.99 years, R² 0.64 on 3,626 held-out
images (RETFound fine-tuned, BRSET + ODIR)". It is a **validation**, not a test, score.

---

## 2. Environment and libraries

- **Python 3.10/3.11**, a fresh venv/conda env for the main pipeline (`rag`).
- **GPU:** use the laptop's NVIDIA GPU if present (check `torch.cuda.is_available()`).
  If there is no GPU, run Stage 3 (embeddings) on Google Colab (T4) and copy the output files back.
- **AutoMorph runs separately** (its own env, Linux): **Google Colab** (recommended) or WSL2.
  It does not run cleanly on native Windows.

`requirements.txt` for the main pipeline:
```
torch            # CUDA build matching the GPU (pip index from pytorch.org)
torchvision
timm>=1.0
huggingface_hub
opencv-python
numpy
pandas
openpyxl         # read ODIR data.xlsx
scikit-learn
scipy
statsmodels
xgboost
shap
captum
matplotlib
joblib
pyyaml
tqdm
streamlit        # demo only
```

**RETFound weights:** Hugging Face `YukunZhou/RETFound_mae_natureCFP`, file
`RETFound_mae_natureCFP.pth` (gated). The **user** requests access on the model page, creates
a read token, and runs `huggingface-cli login` **themselves**. Never ask for the token in chat.
Download with `huggingface_hub.hf_hub_download(repo_id, filename)`.

---

## 3. Folder layout to create

```
<project>/
├── configs/config.yaml
├── data/                         # already present (see §4); never modified
├── legacy/                       # old code moved here untouched
├── src/
│   ├── common.py                 # load_config, path helpers, standard artefact names
│   ├── data/        build_master_table.py · make_splits.py
│   ├── age_model/   extract_embeddings.py · fit_ridge.py · torch_age_model.py
│   ├── gap/         bias_correction.py
│   ├── analysis/    disease_groups.py · fairness.py
│   ├── vessels/     prepare_automorph_batches.py · import_automorph.py · normative_z.py
│   ├── explain/     gap_linear.py · gap_xgb_shap.py · occlusion.py · region_enrichment.py · deletion_test.py
│   ├── extras/      concept_bottleneck.py · nearest_neighbours.py · conformal.py   (optional)
│   └── report/      report_card.py
├── app/streamlit_app.py
├── notebooks/automorph_colab.ipynb
└── outputs/{tables,figures,models,embeddings,automorph}/
```

---

## 4. Data facts (use for parsing and sanity checks)

The old code used this layout. **ASK the user to confirm the real paths** before Stage 1:
```
data/ODIR-5K/data.xlsx
data/ODIR-5K/Training Images/0_left.jpg, 0_right.jpg, ...
data/BRSET/labels_brset.csv          (BRSET's labels.csv)
data/BRSET/fundus_photos/img00001.jpg, ...
```

**ODIR-5K** (China, mixed cameras): 3,500 patients, 7,000 images.
- Columns: `ID, Patient Age, Patient Sex, Left-Fundus, Right-Fundus, Left-Diagnostic Keywords,
  Right-Diagnostic Keywords, N, D, G, C, A, H, M, O`.
- Labels are **per patient**: N = normal, D = diabetes, G = glaucoma, C = cataract, A = AMD,
  H = hypertension, M = myopia, O = other.
- Keywords are per eye and separated by `，` (Chinese comma) or `,`.
- **Bad-quality eye** if its keywords contain any of: `low image quality`, `lens dust`,
  `image offset`, `no fundus image`, `optic disk photographically invisible`,
  `anterior segment image`.

**BRSET** (Brazil): 16,266 images / 8,524 patients. **Only 10,821 images (5,650 patients) have
an age**; drop the rest.
- Columns: `image_id, patient_id, camera, patient_age, comorbidities, diabetes_time_y, insuline,
  patient_sex, exam_eye, diabetes, nationality, optic_disc, vessels, macula, DR_SDRG, DR_ICDR,
  focus, iluminaton, image_field, artifacts, diabetic_retinopathy, macular_edema, scar, nevus,
  amd, vascular_occlusion, hypertensive_retinopathy, drusens, hemorrhage, retinal_detachment,
  myopic_fundus, increased_cup_disc, other, quality`.
- `patient_sex`: **1 = male, 2 = female**.
- `diabetes`: `yes` / `no`.
- `diabetes_time_y`: strings with **comma decimals** (`"0,5"`), so replace `,` with `.` and cast.
- `insuline`: `yes` / `no` / NaN.
- `DR_ICDR`: grade 0–4.
- `quality`: `Adequate` / `Inadequate`.
- `camera`: `Canon CR` / `NIKON NF5050`.
- **Hypertension** = `comorbidities` (lower-cased) **contains `sah`** (systemic arterial
  hypertension).
- Image path = `fundus_photos/{image_id}.jpg`.

**Expected sanity numbers** (from the public labels file):
- BRSET aged images: 10,821; quality OK 9,858; hypertension 3,317; diabetes 2,579.
- BRSET healthy with the patient-level rule below: ≈ 2,318 images.
- Combined usable ≈ 17.8K images.

---

## 5. Configuration (`configs/config.yaml`)

```yaml
data_root: <absolute path to data/>
output_root: <absolute path to outputs/>
odir:  {enabled: true, annotations: ODIR-5K/data.xlsx, image_dir: "ODIR-5K/Training Images"}
brset: {enabled: true, labels: BRSET/labels_brset.csv, image_dir: BRSET/fundus_photos, image_ext: .jpg}
age: {min: 1, max: 99}
splits: {seed: 42, train: 0.70, val: 0.15, test: 0.15, age_bins: [0, 30, 50, 70, 120]}
retfound: {hf_repo_id: YukunZhou/RETFound_mae_natureCFP, hf_filename: RETFound_mae_natureCFP.pth, weights_path: null}
embeddings: {image_size: 224, batch_size: 64, num_workers: 2, flip_tta: true, chunk_size: 2000}
ridge: {alphas: [0.1, 1, 10, 100, 1000, 3000, 10000, 30000, 100000], cv_folds: 5}
occlusion: {window: 32, stride: 16, blur_kernel: 31, n_images: 150}
```

---

## 6. Pipeline: stage by stage (inputs → processing → outputs → checks)

### Stage 1: Master table (`src/data/build_master_table.py`)
- **In:** ODIR `data.xlsx`, BRSET labels CSV, image folders.
- **Do:** one row per image with these columns:
  - `image_id` (file stem, e.g. `0_left`, `img00001`)
  - `image_path`
  - `patient_uid` (**prefix** `odir_` / `brset_`; raw IDs collide across datasets)
  - `dataset`, `camera` (ODIR: `odir_mixed`), `eye`
  - `age` (numeric, keep 1–99), `sex` (`M` / `F`)
  - `quality_ok`
  - `htn`, `dm`, `dm_years`, `insulin`, `dr_grade`, `amd`, `glaucoma_suspect`
    (ODIR `G`; BRSET `increased_cup_disc`)
  - `any_eye_finding`, `comorbidity_recorded`, `healthy_image`
  - `odir_keywords` (ODIR only)

  Health definitions:
  - **ODIR:** `healthy_image = (N == 1)`.
  - **BRSET:** `healthy_image` = no finding in the 13 finding columns, `diabetes == no`, no
    hypertension, and `comorbidities` empty / `0`.
  - **Patient rule:** `healthy = quality_ok AND all usable images of that patient are
    healthy_image`.
  - Flag `--check-images` drops rows whose file is missing (print how many, plus 3 examples).
- **Out:** `outputs/tables/master_table.csv`, and a printed summary per dataset (images,
  patients, quality_ok, healthy, htn, dm).
- **Check:** the BRSET numbers match §4.

### Stage 2: Splits (`src/data/make_splits.py`)
- **Do:**
  - Default `split = disease_pool` if `quality_ok`, else `excluded_quality`.
  - Healthy patients (patient-level table: mean age, dataset): `train_test_split` 70 / 30,
    then 30 → 15 / 15, **stratified by `dataset + age band`** (merge strata with fewer than 10
    patients), seed 42.
  - Assign `healthy_train` / `healthy_val` / `healthy_test` to all of a patient's images.
- **Out:** `split` column written back into the master table, plus a summary
  (images / patients / mean age per split × dataset).
- **Check:** assert that among usable images, no patient appears in more than one split.

### Stage 3: RETFound embeddings (`src/age_model/extract_embeddings.py`), GPU
- **Preprocess (each image):** `cv2.imread` → RGB → **crop black border** (rows/cols with
  gray > 10) → **letterbox**: resize the longer side to 224 keeping aspect ratio, pad with black
  to 224×224 → `/255` → ImageNet mean/std `[0.485, 0.456, 0.406] / [0.229, 0.224, 0.225]`.
  No CLAHE.
- **Model:** `timm.create_model("vit_large_patch16_224", pretrained=False, num_classes=0)`.
  - Load `ckpt["model"]` with `strict=False` after dropping keys starting with `decoder`,
    `mask_token`, `head`, `fc_norm`.
  - **Raise an error if any encoder key** (`blocks.`, `patch_embed`, `pos_embed`, `cls_token`)
    is missing.
- **Feature = RETFound's official `global_pool=True` feature:** mean of patch tokens **before**
  the final norm, then LayerNorm without affine:
  ```python
  model.norm = torch.nn.Identity()                 # do NOT apply the encoder's final norm
  tok = model.forward_features(x)                  # [B, 197, 1024]
  feat = torch.nn.functional.layer_norm(tok[:, 1:, :].mean(1), (1024,), eps=1e-6)
  # flip TTA: average with the same feature of torch.flip(x, dims=[3])
  ```
- **Runtime details:** fp16 autocast on CUDA; batch 64 (reduce if out of memory).
  Unreadable images: zero tensor + `ok=False`.
- **Out:** `outputs/embeddings/part_XXXX.npz`, each holding `image_id`, `dataset`,
  `emb` (float16, N×1024) and `ok`.
  - Resumable: skip existing parts.
  - A `--limit N` smoke test writes to `embeddings_smoketest/` (never mixed with real parts).
- **Check:** the smoke test prints "RETFound loaded"; embeddings have no NaNs; std is non-zero.

### Stage 4: Ridge age model (`src/age_model/fit_ridge.py`)
- **Do:**
  - Merge embeddings (ok rows) with the master table on `(image_id, dataset)`.
  - Fit on **healthy_train only**: `Pipeline(StandardScaler, Ridge)`, with `alpha` chosen by
    `GridSearchCV(GroupKFold(5), groups=patient_uid, scoring=neg_MAE)`. Warn if the best alpha
    is at the edge of the grid.
  - **Out-of-fold** predictions for healthy_train (`cross_val_predict`, same groups); the final
    model is refit on all of healthy_train and predicts everything else.
- **Out:**
  - `outputs/models/ridge_age_model.joblib`
  - `outputs/tables/age_predictions.csv` (+ `pred_age`, `pred_source`)
  - `outputs/tables/age_model_metrics.json` (MAE, R², mean error for train-OOF / val / test /
    disease_pool)
  - `outputs/tables/test_metrics_by_subgroup.csv` (healthy_test by dataset, sex, camera,
    age band; groups with n ≥ 10)
- **Also** `src/age_model/torch_age_model.py`: a `torch.nn.Module` that maps **image →
  predicted age** end-to-end (RETFound feature + scaler + ridge folded into one linear layer),
  needed for occlusion:
  ```python
  scaler, ridge = pipe.named_steps["standardscaler"], pipe.named_steps["ridge"]
  w = ridge.coef_ / scaler.scale_
  b = ridge.intercept_ - (scaler.mean_ / scaler.scale_) @ ridge.coef_
  # forward(x) = feat(x) @ w + b   (feat as in Stage 3; no flip TTA inside occlusion)
  ```
  **Check:** its output equals `pipe.predict(feat)` within 1e-3 on 10 images.

### Stage 5: Bias correction (`src/gap/bias_correction.py`)
- **Do:**
  - `raw_gap = pred_age − age`.
  - `a, b = np.polyfit(healthy_val.age, healthy_val.raw_gap, 1)`.
  - `expected_gap = a·age + b`; `corrected_gap = raw_gap − expected_gap`.
- **Out:**
  - `outputs/tables/gaps.csv`
  - `outputs/tables/bias_correction.json`: a, b; healthy_test Pearson r (gap vs age) before and
    after; healthy_test SD of corrected_gap; normal range ±1.96·SD
  - `outputs/figures/gap_bias_correction.png`: two panels (before / after), scatter + fitted line
- **Check:** |r after| < 0.05.

### Stage 6: Validate the gap (`src/analysis/disease_groups.py`, `fairness.py`)
- **Reference group** = healthy_test.
- **Groups** (disease_pool): hypertension, diabetes, hypertension + diabetes, hypertension only,
  diabetes only, DR grade 0–4 (BRSET). Skip any group with n < 20.
- **Per group:**
  - n images / patients, mean / median corrected gap, difference vs healthy
  - Mann–Whitney p, **Benjamini–Hochberg** corrected
  - **OLS** `corrected_gap ~ grp + age + C(sex) + C(dataset)` with **patient-clustered SE**
    (statsmodels `cov_type="cluster"`): adjusted difference, 95% CI, p
- **Dose-response:**
  - Mean gap (95% CI) by diabetes-year band (0–5, 5–10, 10–15, 15–20, 20+).
  - OLS `corrected_gap ~ dm_years + age` with clustered SE; report the effect per 10 years.
- **Fairness:** MAE and mean corrected gap on healthy_test by sex, dataset/country, camera,
  age band.
- **Out:** `tables/gap_by_group.csv`, `figures/gap_by_group.png` (box plot),
  `figures/gap_vs_diabetes_years.png`, `tables/fairness.csv`.

### Stage 7: AutoMorph (Colab notebook `notebooks/automorph_colab.ipynb`)

**What AutoMorph is:** a published, pretrained pipeline (Zhou et al., TVST 2022;
github.com/rmaphoh/AutoMorph). No training needed.
- **M0:** crop and standardise (retina diameter 912 px).
- **M1:** quality (8 EfficientNet-B4 models: Good / Usable / Reject).
- **M2:** vessels (10-model ensemble trained on 6 datasets), artery/vein, optic disc + cup (lwnet).
- **M3:** features (retipy).

**Setup on Colab (all of these fixes were needed before):**
1. Clone the repo; create the conda env per `LOCAL.md` (Python 3.11).
2. **PyTorch fix** (`undefined symbol: iJIT_NotifyEvent`):
   ```
   conda remove -n automorph -y --force pytorch torchvision
   /usr/local/envs/automorph/bin/pip install torch==2.3.1 torchvision==0.18.1 numpy==1.26.4 pillow==10.3.0 --index-url https://download.pytorch.org/whl/cu121 --extra-index-url https://pypi.org/simple
   ```
3. `pip install "setuptools<81"` in that env (disc step needs `pkg_resources`).
4. Put images in `AutoMorph/images/` and **then run `generate_resolution.py`**. Images missing
   from `resolution_information.csv` are **silently skipped** (bare try/except).
   - Avoid extra dots in file names. JPG is fine.
   - Use **original full-resolution** images.
5. `run.sh` starts with `rm -rf ./Results/*`, so **after each batch copy `Results/M3/*.csv`
   (and the masks needed for Stage 10) to Google Drive**.

**Batching** (`src/vessels/prepare_automorph_batches.py`):
- Write lists of image paths in batches of ~500, ordered by priority:
  1. healthy_train (z-score reference)
  2. healthy_test
  3. disease_pool (stratified sample by htn/dm/DR if time is short)
- Feature measurement is slow (≈67 s for 3 images, including overhead), so **time a 50-image
  batch first**, then parallelise across 2–3 Colab/Kaggle notebooks if needed.

**Outputs used:**
- `Results/M3/Macular_Features.csv` (BRSET is macula-centred; use the same file for ODIR, and
  spot-check a few ODIR images).
- `Results/M1/results_ensemble.csv` (quality).
- `Results/M0/crop_info.csv` (crop centre / radius).
- `Results/M0/images/*.png` (preprocessed images).
- M2 masks: **glob** under `Results/M2/` for vessel, artery, vein and disc masks; confirm the
  folder names on the first run.

**Join key:** AutoMorph `Name` = image stem + `.png` → matches `image_id`.

**Visual QC:** inspect ~50 varied images (healthy, DR with bleeds, ODIR cameras, low quality);
report rejection rate and disc-detection failure rate.

### Stage 8: Biomarkers + normative z-scores (`src/vessels/import_automorph.py`, `normative_z.py`)

**The 12 core biomarkers:**

| # | Column | Expected with aging / HTN |
|---|---|---|
| 1 | `Fractal_dimension` | ↓ |
| 2 | `Vessel_density` | ↓ |
| 3 | `Artery_Average_width` | ↓ |
| 4 | `Vein_Average_width` | ↑ / stable |
| 5 | `Artery_Distance_tortuosity` | ↑ |
| 6 | `Vein_Distance_tortuosity` | ↑ |
| 7 | `Artery_Tortuosity_density` | ↑ |
| 8 | `CRAE_Knudtson_zone_b` | ↓ |
| 9 | `CRVE_Knudtson_zone_b` | ↑ |
| 10 | `AVR_Knudtson_zone_b` | ↓ |
| 11 | `Artery_Fractal_dimension` | ↓ |
| 12 | `CDR_vertical` | ↑ (glaucoma control) |

**Cleaning:**
- Empty strings → NaN.
- **log-transform** tortuosity features (`log1p`).
- Winsorise every biomarker at the 1st/99th percentile (thresholds from healthy_train).
- Keep `automorph_quality` (drop **Reject**).
- Flag `disc_found` (zone features present).

**Units caveat:** resolution was the default 0.008, so widths / CRAE / CRVE are **not true
microns**. Rely on ratios (AVR, CDR) and z-scores. Never write "µm".

**Normative z-scores** (the growth chart per biomarker):
- On **healthy_train** images with biomarkers, fit OLS `biomarker ~ age + I(age**2) + C(sex) + C(camera)`.
- `z = (value − predicted) / residual_SD`; flag |z| > 2.
- Save the model parameters (to reuse for new patients).
- **Out:** biomarker and `z_*` columns merged into `outputs/tables/gaps_biomarkers.csv`;
  `models/normative_models.joblib`.

### Stage 9: Explain the gap with biomarkers (`src/explain/gap_linear.py`, `gap_xgb_shap.py`)
- **Data:** healthy_test + disease_pool rows with biomarkers (the age model never trained on them).
- **Two feature sets:**
  - **core** = 9 whole-image features (1–7, 11, 12), all rows;
  - **extended** = all 12, rows with `disc_found` only.
  - Report the missing rate.

**Linear regression (MAIN):**
- statsmodels OLS `corrected_gap ~ z_* + C(sex) + C(dataset)`, patient-clustered SE.
- Report coefficient (years per 1 SD), 95% CI, p, BH-adjusted p.
- **Per-patient contribution of a biomarker = coef × z** (this equals SHAP for a linear model).

**XGBoost + SHAP (support):**
- `XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8)`.
- Same inputs; **GroupKFold(5) by patient**; report cross-validated R² and MAE.
- `shap.TreeExplainer` → beeswarm, bar (mean |SHAP|), dependence plots for the top 3,
  waterfall for example patients.

**Agreement:** Spearman correlation between the linear |t| ranking and the mean |SHAP| ranking.

**Baseline** (old idea, kept): XGBoost biomarkers → **chronological age** CV MAE, compared with
RETFound ridge MAE. This shows how much more the deep model captures.

**Decision rule for the final per-patient pipeline:** use **linear** unless XGBoost's CV R² is
clearly higher (> 0.03 absolute).

**Expectation:** a modest R² (≈ 5–20%) is normal; report it honestly.

**Out:** `tables/gap_linear_coefficients.csv`, `tables/gap_xgb_cv.csv`,
`figures/shap_beeswarm.png`, `figures/shap_bar.png`, `figures/linear_coefficients.png`,
`figures/biomarker_z_by_group.png` (heatmap of mean z per clinical group).

### Stage 10: WHERE: occlusion, region enrichment, deletion test (`src/explain/`)

**Image set:** ~150 images:
- healthy_test, plus hypertension / diabetes;
- in each, high-gap, low-gap and typical;
- **only images processed by AutoMorph.**

**Alignment rule:** for these images, use **AutoMorph's preprocessed image**
(`Results/M0/images/<id>.png`) as the RETFound input. Apply the same crop / letterbox → 224, and
apply the **identical** transform to its M2 masks (nearest-neighbour resize). That way the
heatmap and the masks line up pixel for pixel.

**Occlusion** (Captum):
```python
from captum.attr import Occlusion
blurred = gaussian_blur(x, kernel=31)                # blurred copy as baseline, not black
attr = Occlusion(torch_age_model).attribute(
    x, baselines=blurred, sliding_window_shapes=(3, 32, 32), strides=(3, 16, 16))
heat = attr.sum(1)   # years; positive = region makes the eye look OLDER
```

**Region enrichment:** for region R ∈ {vessels, arteries, veins, optic disc, background retina}:
- `enrichment = (sum of positive attribution in R / total positive attribution) ÷ (area of R / retina area)`.
- Compare high-gap vs low-gap eyes (Mann–Whitney).

**Deletion test (faithfulness):**
- Rank 32×32 patches by attribution.
- Blur the top 0, 5, 10, …, 50% of patches; record |Δ predicted age|.
- Compare against random patch order (mean of 5 seeds).
- Report both curves and their area under the curve; important-first should be clearly larger.

**Out:** `figures/occlusion_examples.png` (original | heatmap | overlay with vessel mask, for
6 examples), `tables/region_enrichment.csv`, `figures/region_enrichment.png`,
`figures/deletion_curve.png`.

**Do NOT use Grad-CAM** (needs CNN feature maps; RETFound is a ViT). Corrected attention rollout
(average over patch tokens, proper preprocessing) is optional as a second view.

### Stage 11: Optional extras / USPs (only after Stages 1–10 work; ASK before starting)
1. **Concept bottleneck model** (`extras/concept_bottleneck.py`):
   - embeddings → multi-output ridge → 12 biomarker z-scores ("concepts", AutoMorph = teacher);
   - concepts → ridge → age;
   - plus a residual ridge from the embeddings.
   - Compare MAE: black box vs concepts-only vs concepts + residual, and report the residual
     share ("aging signal beyond classic vessel biomarkers").
2. **Example-based explanation** (`extras/nearest_neighbours.py`): the 5 nearest healthy_train
   images (cosine distance on embeddings), with their ages.
3. **Uncertainty** (`extras/conformal.py`): split-conformal 90% interval for retinal age, using
   healthy_val residuals → "gap ± X years".
4. **Foundation-model comparison:** the same ridge on DINOv2 (`timm`
   `vit_large_patch14_dinov2.lvd142m`) and ImageNet ViT-L embeddings vs RETFound.
5. **Cross-population:** fit on BRSET healthy → test on ODIR healthy, and the reverse.

### Stage 12: Report card + demo (`src/report/report_card.py`, `app/streamlit_app.py`)

`make_report(image_id or image_path)` returns a dict plus a one-page figure with:
- quality status;
- retinal age, real age, corrected gap with normal range (and conformal interval if built);
- a flag if the gap is beyond the normal range;
- biomarkers with |z| > 2;
- the top 3 contributors (coef × z, in years);
- the occlusion heatmap over the vessel mask;
- the line "Research prototype, not a diagnosis".

**Streamlit:** choose one of 10–20 **precomputed** showcase images (AutoMorph is too slow
live) → show the report card. An optional upload path computes age/gap live; biomarkers only
if precomputed.

---

## 7. Order of execution

1. Move the old code to `legacy/`; create the structure, config and requirements.
   **ASK** the user to confirm the data paths.
2. Stage 1 → Stage 2. Show the summaries.
3. Stage 3: smoke test (`--limit 64`), then the full run. Show the check.
4. Stages 4 → 5 → 6. Show metrics, the bias plot and the group table. **This is the main
   finding.**
5. Stage 7: AutoMorph on Colab in batches. It can run **in parallel** with steps 2–4.
6. Stages 8 → 9 → 10.
7. Stage 12 (report + demo), then Stage 11 extras if time allows.

---

## 8. Results checklist (for the presentation)

| # | Result | File |
|---|---|---|
| 1 | Healthy-test MAE / R², with subgroups | `age_model_metrics.json`, `test_metrics_by_subgroup.csv` |
| 2 | Gap vs age, before and after correction | `gap_bias_correction.png` |
| 3 | Gap: healthy vs hypertension vs diabetes vs DR grade | `gap_by_group.csv/.png` |
| 4 | Gap vs years with diabetes | `gap_vs_diabetes_years.png` |
| 5 | Old Frangi vs AutoMorph masks | manual figure |
| 6 | Biomarker z by group | `biomarker_z_by_group.png` |
| 7 | Linear coefficients + SHAP | `linear_coefficients.png`, `shap_beeswarm.png` |
| 8 | Occlusion examples + region enrichment | `occlusion_examples.png`, `region_enrichment.png` |
| 9 | Deletion test | `deletion_curve.png` |
| 10 | Report cards + demo | `report_card.py`, Streamlit |
| 11 | Old result for comparison | "val MAE 6.99, R² 0.64 (old fine-tuned RETFound)" |

If only part of the data is processed (for example, AutoMorph on a subset), **state n
explicitly** ("pilot on N images"). Never extrapolate or invent.

---

## 9. Known limitations (keep in the README / report)

- Very old healthy people are few (≈ 282 BRSET healthy images over 70), so precision is lower
  above 70.
- About half of BRSET images have no comorbidity record, so the "healthy" group may contain
  undiagnosed people.
- AutoMorph units are approximate; zone features are missing when the disc isn't found; A/V
  labelling is the least accurate module.
- Explanations show associations, not causes; SHAP explains the surrogate model.
- Two datasets, two populations, several cameras (camera / dataset are covariates).
- Research prototype, not a medical device.

## 10. References

RETFound (Zhou et al., Nature 2023) · AutoMorph (Zhou et al., TVST 2022) · BRSET (Nakayama et
al., 2024) · ODIR-2019 challenge · Retinal age gap & mortality (Zhu et al., BJO 2023) ·
Brain-age bias correction (Smith et al., NeuroImage 2019) · Concept Bottleneck Models (Koh et
al., ICML 2020) · SHAP (Lundberg & Lee, NeurIPS 2017) · Occlusion (Zeiler & Fergus, ECCV 2014) ·
Knudtson revised vessel formulas (Curr Eye Res 2003).

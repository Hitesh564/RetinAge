# Viva guide: Retinal Age Gap

A walk-through for the team: what the project does, how each part works, where the code is, what
came out, and the questions to expect. Every number below was produced by the code in this repo on
the real data. The log of each run is in `outputs/logs/`.

---

## 1. The idea in one minute

- A retinal photo shows blood vessels directly, without surgery. Vessels change with age and with
  hypertension and diabetes.
- We train a model on **healthy eyes only** to predict age from the photo. That model learns what
  *normal* aging looks like.
- For any eye, **retinal age − real age = the Retinal Age Gap**. A positive gap means "this retina
  looks older than the person is".
- We **correct a known statistical bias** in the gap, then check that the gap is larger in people
  with hypertension, diabetes and diabetic retinopathy. If it is, the gap carries health information.
- Then we **explain the gap**. We measure the vessels with a separate tool (AutoMorph) and ask which
  vessel changes go with a larger gap. We also check which parts of the image the model uses.

Two branches that never share information:

```
photo ─┬─ Branch A: frozen RETFound → 1,024 features → ridge regression → retinal age → corrected gap
       └─ Branch B: AutoMorph → vessels, arteries/veins, optic disc → 12 biomarkers → z-scores
                                                     ↓
                    explain the gap with the biomarkers (linear + XGBoost/SHAP)
                    + occlusion maps compared with AutoMorph's vessel masks
```

Because Branch B never sees the age model, a link between them is evidence. It is not circular.

---

## 2. Stage by stage

| # | What | Code | Result |
|---|---|---|---|
| 1 | **Master table**: merge BRSET (Brazil) + ODIR-5K (China), clean ages, define healthy / hypertension / diabetes / DR, drop bad-quality images | `src/data/build_master_table.py` | 17,820 photos, 9,149 patients |
| 2 | **Splits by patient** (never by image, so no patient is in two splits): healthy train / val / test 70/15/15, everything else → disease pool | `src/data/make_splits.py` | healthy 1,635 / 351 / 351 patients (3,075 / 653 / 648 images); disease pool 12,046 images |
| 3 | **RETFound embeddings**: a foundation model pre-trained on ~900k retinal photos (Nature 2023), kept **frozen**. Each photo → 1,024 numbers (with flip averaging) | `src/age_model/extract_embeddings.py`, `retfound.py`, `preprocess.py` | 17,820 × 1,024; ~10 h on the laptop CPU |
| 4 | **Age model**: ridge regression on the 1,024 numbers, trained on healthy-train only; regularisation chosen by 5-fold patient-grouped cross-validation | `src/age_model/fit_ridge.py`, `torch_age_model.py` | **MAE 6.83 years, R² 0.64, r 0.80** on 648 unseen healthy test images |
| 5 | **Bias correction**: every age model over-predicts the young and under-predicts the old (regression to the mean). We fit that trend on healthy-val and subtract it | `src/gap/bias_correction.py` | correlation of gap with age: **−0.60 → 0.001**; healthy normal range ±14.7 years |
| 6 | **Does the gap mean something?** Compare each disease group with healthy test eyes, adjusted for age, sex and dataset, with patient-clustered CIs and multiple-testing correction | `src/analysis/disease_groups.py`, `fairness.py` | see §3 |
| 7 | **AutoMorph** (TVST 2022): segments vessels, separates arteries/veins, finds the optic disc, measures the vessels | `src/vessels/run_automorph_local.py`, `automorph_posix_launcher.py` | run on a priority subset of ~2,000 images (CPU time; see §5) |
| 8 | **Biomarkers + normal ranges**: 12 biomarkers; a "growth chart" per biomarker fitted on healthy-train (age, age², sex, camera) → z-score = how unusual this eye's vessel is for someone like this | `src/vessels/import_automorph.py`, `normative_z.py` | see §4 |
| 9 | **Explain the gap**: linear regression *gap ~ biomarker z-scores* (years per 1 SD), then XGBoost + SHAP as a non-linear check | `src/explain/gap_linear.py`, `gap_xgb_shap.py` | see §4 |
| 10 | **Where does the model look?** Occlusion: blur one patch at a time and see how the predicted age changes. Compare the heatmap with AutoMorph's vessel/disc masks (region enrichment). Deletion test: removing the "important" patches first must change the prediction more than removing random ones | `src/explain/occlusion.py`, `region_enrichment.py`, `deletion_test.py` | see §4 |
| 12 | **Report card** per eye, **website**, **prediction API** | `src/report/report_card.py`, `web/`, `api/` | website shows the aggregate results; API gives exactly the pipeline's answer for one photo |

One command runs everything after Stage 3: `python -m src.run_pipeline --steps age_model automorph explain`.

---

## 3. Results: Branch A (age model and gap)

**Age prediction on unseen healthy eyes (648 images, 351 patients):** MAE 6.83 years, R² 0.64,
Pearson r 0.80. For comparison, the earlier fine-tuned version reported MAE 6.99 / R² 0.64, but only
on a validation set that was also used to pick the model. Ours is a proper held-out test.

**Bias correction:** the raw gap correlates −0.60 with age. After correction it is 0.001 (check
passed: |r| < 0.05). Figure: `outputs/figures/gap_bias_correction.png`.

**Gap by group** (difference from healthy eyes, adjusted for age, sex and dataset; 95% CI;
all significant after Benjamini–Hochberg correction). Figure: `outputs/figures/gap_by_group.png`.

| Group | Extra retinal age |
|---|---|
| Hypertension | **+3.1 y** [2.2, 4.0] |
| Diabetes | **+2.7 y** [1.8, 3.5] |
| Hypertension + diabetes | **+4.5 y** [3.5, 5.5] |
| Diabetic retinopathy grade 0 → 1 → 2 → 3 → 4 | **+2.2 → +6.8 → +7.1 → +6.9 → +8.5 y** |

**Dose-response:** each 10 years with diabetes adds +0.9 years of gap [0.4, 1.3], p = 0.0002.
Figure: `outputs/figures/gap_vs_diabetes_years.png`.

**Fairness** (`outputs/tables/fairness.csv`):
- Similar for women and men.
- Larger error over 70 (MAE 12.5 y), because there are few healthy old people.
- Error is larger on ODIR (mixed cameras) than on BRSET.

---

## 4. Results: Branch B (vessels and explainability)

*Filled in from the overnight run (`outputs/tables/gap_linear_coefficients.csv`,
`gap_xgb_summary.json`, `region_enrichment.csv`, `deletion_summary.json`; figures in
`outputs/figures/`).*

---

## 5. Honest limitations (say these before they are asked)

- **AutoMorph ran on a subset.** On a laptop CPU it takes ~16 s per photo. For the viva it ran on a
  priority subset of about 2,000 images:
  - 800 healthy-train images for the normal ranges;
  - all 648 healthy-test images;
  - about 550 disease images.

  The code runs the rest unchanged; only time is missing.
- **Single-network AutoMorph** for vessels and artery/vein (the first member of each ensemble) to
  save CPU time. We checked it against the full ensemble on sample images: within ~1–5% on
  whole-image features.
- **AutoMorph finds the optic disc in only ~40% of these macula-centred photos.** So the zone-based
  measures are missing for many images: CRAE (artery width), CRVE (vein width) and AVR (their ratio).
  The other 8 biomarkers are complete.
- **Widths are in relative units, not microns** (camera resolution is unknown).
- **The healthy group may include undiagnosed people:** about half of BRSET has no comorbidity record.
- **Associations, not causes.** SHAP explains the XGBoost surrogate, not RETFound itself.
- **Research prototype**, not a diagnosis or a medical device.

All deliberate changes from the original plan are listed with reasons in `docs/EXECUTION_PLAN.md` §H.

---

## 6. Questions to expect

**Why train on healthy eyes only?** To learn *normal* aging. If sick eyes were in training, the model
would learn to call disease "normal for that age", and the gap would shrink exactly where it matters.

**Why a frozen model + ridge, not fine-tuning?** We have ~3,000 healthy training images and no GPU.
A frozen foundation model with a linear head is the standard, stable choice at this size: few
parameters, no overfitting, and reproducible on a CPU. Fine-tuning the last blocks is coded
(`src/age_model/finetune_retfound.py`) as future work.

**Why does the bias correction matter?** Without it, the gap is mostly "young people look older,
old people look younger". Any group with a different age mix would then show a fake gap. We fit the
correction on healthy-val and apply it to everyone. It is never fitted on test data.

**Why split by patient?** Both eyes of a person look alike. Splitting by image would leak one eye
into training and the other into test, and the score would be too optimistic.

**How do you know the gap means something?** It is higher in hypertension and diabetes and rises
with retinopathy grade and diabetes duration. These groups were never used to train or correct the
model.

**Isn't explaining the gap with vessels circular?** No. The vessel measurements come from a
separate tool (AutoMorph) that never sees the age model or its features.

**Why occlusion and not Grad-CAM?** Grad-CAM is designed for CNNs. RETFound is a vision
transformer, and its attention is not an explanation. Occlusion directly measures how the predicted
age changes when a region is hidden. The deletion test then checks that the map is faithful.

**What is a z-score here?** How far a biomarker is from what is normal for a healthy person of the
same age, sex and camera, in standard deviations. It stops the explanation from simply
rediscovering age.

**What would you do with more time?** Run AutoMorph on all images, use the full ensemble on a GPU,
fine-tune the last RETFound blocks (approach C), validate externally (e.g. UK Biobank), and check
links to future health outcomes.

---

## 7. Where things are

| Need | Location |
|---|---|
| Run everything | `README.md` → "Running everything" |
| Settings and paths | `configs/config.yaml` |
| Aggregate tables | `outputs/tables/` |
| Figures for slides | `outputs/figures/` |
| Run logs (evidence) | `outputs/logs/` |
| Original spec | `docs/RETINAL_AGE_GAP_IMPLEMENTATION_SPEC.md` |
| Plan + deviations | `docs/EXECUTION_PLAN.md` |
| Website | `web/` (`npm run dev`) |
| Prediction API | `api/` |
| Old versions | `legacy/` |

Not in the repo (licence or size): the images, per-image tables, RETFound weights, embeddings,
AutoMorph outputs and report cards. BRSET's licence forbids sharing them.

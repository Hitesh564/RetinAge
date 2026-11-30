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
| 7 | **AutoMorph** (TVST 2022): segments vessels, separates arteries/veins, finds the optic disc, measures the vessels | `src/vessels/run_automorph_local.py`, `automorph_posix_launcher.py` | run on a priority subset of 1,796 images (CPU time; see §5) |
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

**What ran.** AutoMorph measured **1,796 photos** (5 batches, ~23–31 s per photo on the laptop CPU).
- The normal ranges ("growth charts") were fitted on **818 healthy-train photos**.
- The explanation models use only photos that played no part in that fit: healthy-test + disease
  pool, **953 photos / 656 patients** with all 8 core biomarkers.
- The optic disc was found in **41.6%** of photos, so the zone measures (CRAE, CRVE, AVR) exist for
  only 403 photos. They are analysed separately as the "extended" set.

### 4.1 Which vessel changes go with an older-looking retina?

Linear model: *gap ~ biomarker z-scores + age, sex, dataset*. Coefficients are in years of gap per
1 SD of the biomarker; 95% CI clustered by patient; p corrected with Benjamini–Hochberg.
Figure: `outputs/figures/linear_coefficients.png`. Table: `outputs/tables/gap_linear_coefficients.csv`.

| Biomarker (z-score) | Years of gap per +1 SD | 95% CI | p (BH) |
|---|---|---|---|
| **Vessel density** | **−3.05** | [−4.59, −1.52] | **0.0008** |
| **Vein tortuosity** | **+0.70** | [+0.24, +1.16] | **0.012** |
| Fractal dimension | +1.95 | [+0.13, +3.77] | 0.076 |
| Artery fractal dimension | −1.16 | [−2.26, −0.06] | 0.076 |
| Artery tortuosity | +0.47 | [+0.01, +0.93] | 0.076 |
| Artery width | −0.85 | [−1.95, +0.25] | 0.17 |
| Vein width | +0.38 | [−0.70, +1.46] | 0.49 |
| Artery tortuosity density | +0.24 | [−0.23, +0.70] | 0.36 |

How to say it:
- **Sparser vessels than normal for your age → the retina looks older.** One SD less vessel density
  goes with about 3 extra years of gap. This matches vessel rarefaction with aging and hypertension.
- **More twisted veins → older-looking.** +0.7 years per SD. Tortuosity rises with blood pressure and
  diabetes.
- The fractal-dimension terms are not significant after correction. They are also strongly
  correlated with vessel density (both measure branching), so their signs should not be interpreted
  on their own.
- The zone measures (CRAE, CRVE, AVR, cup/disc ratio; 403 photos) show **nothing significant**.
  Too few photos, because the disc is often not found.

**How much do the biomarkers explain?** Cross-validated R² = **0.12** (MAE 5.2 y). The 8 vessel
biomarkers explain about an eighth of the gap.

**Does the deep model see more than the measurements?** On the same healthy photos:
- biomarkers alone predict age with MAE **10.8 y**;
- RETFound + ridge predicts it with **6.5 y**.

RETFound captures much more than these hand-made measurements. That is expected and is a finding in
itself.

### 4.2 Non-linear check: XGBoost + SHAP

Figures: `outputs/figures/shap_bar.png`, `shap_beeswarm.png`, `shap_dependence_top3.png`.
- XGBoost did **not** beat the linear model: CV R² **0.06** vs **0.12**. There is no evidence of strong
  non-linear effects, so the linear model is the main result.
- SHAP's top features are dataset (ODIR vs BRSET, a covariate), **vessel density** and
  **artery fractal dimension**. Vessel density is top-ranked by both methods.
- Overall rank agreement between linear t-values and SHAP is weak (Spearman ρ = 0.24, p = 0.57,
  8 features). Say this openly: the two methods agree on the strongest signal, not on the order of
  the weak ones.

### 4.3 Where does RETFound look? Occlusion maps

Occlusion was run on **40 photos**: 15 healthy, 15 hypertension and 10 diabetes, each split into
high-gap, typical-gap and low-gap eyes.
- A 32-pixel window was slid over the 224 × 224 input in steps of 16 pixels (13 × 13 positions).
  At each position the window was blurred and the change in predicted age was recorded.
- Figure (local only; it contains patient photos): `outputs/figures/occlusion_examples.png`.

**Region enrichment** (`outputs/tables/region_enrichment.csv`, `region_enrichment.png`): enrichment
is the share of "looks older" attribution in a region divided by that region's share of the retina.
×1 means no preference.

| Region | Median enrichment | High-gap eyes | Low-gap eyes |
|---|---|---|---|
| Vessels (all) | 0.96 | 0.96 | 0.93 |
| Arteries | 0.88 | 0.88 | 0.89 |
| Veins | 0.97 | 1.07 | 0.94 |
| Optic disc | 0.68 | 0.84 | 0.41 |
| Background retina | 1.01 | 0.99 | 1.02 |

How to say it:
- **The attribution is spread over the whole retina, not concentrated on vessel pixels** (all ≈ ×1).
  RETFound uses global appearance (vessels *and* the tissue around them: texture, pigment, reflex),
  not just the vessel outlines.
- The optic disc gets more attribution in high-gap eyes than low-gap eyes (0.84 vs 0.41), but this
  is not significant (p = 0.11).
- 32-pixel patches are much wider than a vessel, so vessel-level precision is limited.
  That is a limitation of occlusion at this resolution.

**Deletion test (is the map faithful?)** Figure: `outputs/figures/deletion_curve.png`.
- Hide the most important patches first and track how far the prediction moves; compare with hiding
  random patches.
- Result on 40 photos:
  - area under the curve **2.52 (important first) vs 1.21 (random)**, about **2.1×**;
  - important-first wins in **87.5%** of photos (35/40);
  - Wilcoxon p = 9 × 10⁻⁹.
- Hiding just the top 5% of patches moves the prediction by **2.9 years**; hiding 5% at random
  moves it by 1.1 years.
- **The maps are faithful:** they point at the regions the model actually uses.

---

**One-sentence summary for Branch B:** eyes whose vessels are sparser and more twisted than normal
for their age have an older-looking retina. The vessel measurements explain part of the gap, and
RETFound uses more than the vessels alone.

---

## 5. Honest limitations (say these before they are asked)

- **AutoMorph ran on a subset.** On a laptop CPU it takes ~20-35 s per photo. For the viva it ran on a
  priority subset of 1,796 images:
  - 800 healthy-train images for the normal ranges;
  - all 648 healthy-test images;
  - about 300 disease images (a random sample of the disease pool).

  The code runs the rest unchanged; only time is missing.
- **Single-network AutoMorph** for vessels and artery/vein (the first member of each ensemble) to
  save CPU time. We checked it against the full ensemble on sample images: within ~1–5% on
  whole-image features.
- **AutoMorph finds the optic disc in only 41.6% of these macula-centred photos.** So the zone-based
  measures are missing for many images: CRAE (artery width), CRVE (vein width) and AVR (their ratio).
  The other 8 biomarkers are complete.
- **Widths are in relative units, not microns** (camera resolution is unknown).
- **The healthy group may include undiagnosed people:** about half of BRSET has no comorbidity record.
- **Occlusion explained only 40 photos** (~2 min each on the CPU), so the region results are a pilot.
- **Biomarkers explain ~12% of the gap**: the explanation is partial by design, since RETFound sees more than 8 numbers.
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

## 7. The live demo (show it, it is the strongest moment)

Before the viva, in two terminals from the repository root:

1. `.venv/Scripts/python.exe -m uvicorn api.app:app --port 8000` (wait for "Application startup complete", ~35 s)
2. `cd web` then `npm run dev`, open http://localhost:3000, scroll to **Live demo**

Drop in a photo, set age / sex / camera, press **Run the full pipeline**. The left rail lists the 13
steps; each fills in as it finishes, and any finished step can be clicked:

* seconds: quality check → 224 px input with its 196 patches → the 1,024 RETFound numbers →
  ridge weight × feature → bias correction (the dot slides from the raw gap to the corrected gap);
* minutes (AutoMorph on the CPU): crop → occlusion map → vessel mask → arteries vs veins →
  optic disc → 12 biomarkers as z-scores → years of gap per biomarker + where the model looks → report.

Whole run ≈ 4 minutes. Talk through Branch A while Branch B runs. The demo uses the pipeline's own
code: on a healthy test eye it gave exactly the stored gap (−4.4 y). The occlusion grid is 7 × 7
for speed (study: 13 × 13); say so if asked. Backup if anything fails: the contact sheet from
`scripts/pipeline_walkthrough.py` (local only, it shows a patient photo).

## 8. Where things are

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
| Live demo API | `api/` (`.venv/Scripts/python.exe -m uvicorn api.app:app --port 8000`) |
| Segmentation images | `outputs/automorph/runs/<batch>/Results/M2/` (vessels `binary_vessel/raw_binary`, artery/vein `artery_vein/raw`, disc `optic_disc_cup/raw`); crops in `Results/M0/images` |
| One eye, every step as images | `scripts/pipeline_walkthrough.py --image-id <id>` → `outputs/walkthrough/<id>/contact_sheet.png` |
| Old versions | `legacy/` |

Not in the repo (licence or size): the images, per-image tables, RETFound weights, embeddings,
AutoMorph outputs and report cards. BRSET's licence forbids sharing them.

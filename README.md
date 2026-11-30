# Retinal Age Gap

Estimating **biological aging from a fundus photograph**. The model learns what *normal* retinal aging
looks like from **healthy eyes only**, predicts a "retinal age", and the bias-corrected difference from
chronological age (the **Retinal Age Gap**, RAG) is tested against hypertension, diabetes and diabetic
retinopathy. The gap is then explained with measurable vascular biomarkers and occlusion maps.

> Research prototype, **not a diagnosis** and not a medical device. Biomarkers are *associated with*
> the gap; nothing here shows causation.

**New to the project? Read [docs/VIVA_GUIDE.md](docs/VIVA_GUIDE.md) first**: the whole pipeline in
plain language, every result with its figure, the limitations and the likely viva questions.

## Pipeline

```
                     ┌─ A (deep) ──────────────────────────────────────────────┐
fundus photo ──┬────►│ frozen RETFound ViT-L → embedding → ridge → retinal age │──► corrected gap ──► validation
               │     └─────────────────────────────────────────────────────────┘          │           (HTN / DM / DR)
               │     ┌─ B (measurement) ───────────────────────────────────────┐          ▼
               └────►│ AutoMorph → vessels, artery/vein, disc → 12 biomarkers  │──► normative z ──► explainability
                     └─────────────────────────────────────────────────────────┘     (linear + SHAP, occlusion,
                                                                                       region enrichment, deletion)
```
The two branches stay independent, so the explanation is not circular.

## Status

| Stage | Module | Status |
|---|---|---|
| 1-2 | `src.data.build_master_table`, `make_splits` | ✅ 17,820 images / 9,149 patients; healthy train/val/test = 1,635 / 351 / 351 patients |
| 3 | `src.age_model.extract_embeddings` (frozen RETFound) | ✅ 17,820 images × 1,024 features (~10 h on the laptop CPU) |
| 4-6 | `fit_ridge`, `torch_age_model`, `bias_correction`, `disease_groups`, `fairness` | ✅ healthy-test MAE 6.83 y (R² 0.64, r 0.80); age bias r −0.60 → 0.001; adjusted gap vs healthy: HTN +3.1 y, DM +2.7 y, both +4.5 y, DR grade 4 +8.5 y |
| 7 | AutoMorph (`src.vessels.run_automorph_local`) | ✅ 1,796 images measured on the laptop CPU (~23-31 s per image): 818 healthy-train for normal ranges, all healthy-test, ~300 disease; the rest can continue later, resumable per step |
| 8-9 | `import_automorph`, `normative_z`, `gap_linear`, `gap_xgb_shap` | ✅ 953 images / 656 patients: lower vessel density −3.05 y per SD (p_BH 0.0008), higher vein tortuosity +0.70 y per SD (p_BH 0.012); biomarkers explain CV R² 0.12 of the gap; XGBoost no better (0.06), linear kept |
| 10 | `occlusion`, `region_enrichment`, `deletion_test` | ✅ 40 images: attribution spread over the whole retina (vessel enrichment ×0.96, disc ×0.68); deletion test faithful: important patches change the prediction 2.1× more than random (87.5% of images, p = 9e-9) |
| 12 | `src.report.report_card`, website (`web/`), API (`api/`) | ✅ report cards (local only); scroll-driven 3-D website with the real results; live demo runs the whole pipeline on an uploaded photo, step by step (segmentation, biomarkers, occlusion, report); API checked equal to the pipeline |
| C | `finetune_retfound` (last blocks unfrozen) | future work (code + tests ready) |

Results are added here only after they are produced by the code on the real data.
Deviations from the original spec are listed in [docs/EXECUTION_PLAN.md](docs/EXECUTION_PLAN.md#h-deviations-from-the-spec-all-deliberate-all-recorded-in-codeconfig).

## Running everything

```bash
python -m src.data.build_master_table --check-images
python -m src.data.make_splits
python -m src.age_model.extract_embeddings            # ~10 h on a laptop CPU, resumable
python -m src.run_pipeline --steps age_model automorph explain
uvicorn api.app:app --port 8000                         # model server for the live demo (see api/README.md)
cd web && npm run dev                                   # website at http://localhost:3000 (see web/README.md)
```
Every stage writes a log with the command, config and git commit to `outputs/logs/`.

## Data

Not included (licences). Expected layout under `Data/` (configurable in `configs/config.yaml`):

```
Data/ODIR-5K/data.xlsx
Data/ODIR-5K/Training Images/*.jpg
Data/BRSET/brazilian-ophthalmological-1.0.2/label_brset.csv
Data/BRSET/brazilian-ophthalmological-1.0.2/fundus_photos/*.jpg
```
- **ODIR-5K** (ODIR-2019 challenge): 3,500 patients, 7,000 images, mixed cameras (China).
- **BRSET v1.0.2** (PhysioNet): 16,266 images / 8,524 patients (Brazil); 10,820 images have an age.
  BRSET is under the PhysioNet Credentialed Health Data License, so no images, labels or per-image
  derived tables are committed here; only aggregate results.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate                     # Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build on the GPU machine
pip install -r requirements-dev.txt
pytest
```
RETFound weights (`YukunZhou/RETFound_mae_natureCFP`) are gated on Hugging Face: request access on the
model page and run `huggingface-cli login` once on each machine that extracts embeddings.

## Running a stage

Every stage reads the previous stage's files and writes new ones under `outputs/`:
```bash
python -m src.<package>.<module> --config configs/config.yaml
```
On another machine, copy `configs/server.example.yaml` to `configs/server.yaml`, override the paths,
and pass `--config configs/server.yaml`.

## Repository layout

```
configs/     single YAML config (+ per-machine overrides)
src/         pipeline packages: data, age_model, gap, analysis, vessels, explain, extras, report
tests/       pytest suite
web/         product website (Next.js + React Three Fiber scroll film, deploys on Vercel)
api/         API for the website's live demo: the whole pipeline step by step on an uploaded photo (FastAPI; see api/README.md)
scripts/     shell helpers (GPU server, AutoMorph)
notebooks/   exploration only; no pipeline logic
outputs/     tables/ and figures/ are tracked; embeddings, models and AutoMorph results are not
docs/        implementation spec and execution plan
legacy/      previous versions, kept untouched (see legacy/README.md)
```

## Known limitations

- Very old healthy people are few (218 BRSET healthy images over 70), so precision is lower above 70.
- About half of BRSET images have no comorbidity record, so the healthy group may contain undiagnosed people.
- AutoMorph units are approximate (default resolution), so widths are relative, not microns. Zone
  features are missing when the disc isn't found, and A/V labelling is its least accurate module.
- Explanations show associations, not causes; SHAP explains the surrogate model.
- Two datasets, two populations, several cameras: camera and dataset are covariates.

## References

RETFound (Zhou et al., Nature 2023) · AutoMorph (Zhou et al., TVST 2022) · BRSET (Nakayama et al., 2024) ·
ODIR-2019 · Retinal age gap and mortality (Zhu et al., BJO 2023) · Brain-age bias correction (Smith et al.,
NeuroImage 2019) · SHAP (Lundberg & Lee, NeurIPS 2017) · Occlusion (Zeiler & Fergus, ECCV 2014) ·
Knudtson revised formulas (Curr Eye Res 2003).

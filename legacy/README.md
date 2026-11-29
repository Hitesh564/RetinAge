# Legacy code (kept for reference, not used by the pipeline)

Both folders are kept **untouched**. They document how the project got here and why it was rebuilt.

| Folder | Origin | What it was |
|---|---|---|
| `prototype_effnet/` | this repo, commits `9f1dd99`, `5f1aee5` | First prototype: EfficientNet-B0 on ODIR only, CLAHE, 80/20 patient split, 200-image smoke run |
| `retinal_final/` | copied from the separate `Retinal Final` repo (`training/`, README, outputs readme) | Second version: RETFound fine-tuned on BRSET + ODIR, attention "Grad-CAM", Frangi vessels, XGBoost/SHAP on real age |

**Reported result of `retinal_final` (quote it only like this):** validation MAE 6.99 years, R² 0.64 on
3,626 held-out images (RETFound fine-tuned, BRSET + ODIR). It is a **validation** score: the same split
also chose the epoch, and there was no test set.

## Why it was replaced

| Old | Problem | New (see `docs/RETINAL_AGE_GAP_IMPLEMENTATION_SPEC.md`) |
|---|---|---|
| 80/20 train/val, MAE on val | No test set | Healthy train/val/test 70/15/15 + disease pool |
| Trained on all eyes | "Normal aging" learned from sick eyes | Healthy-only training |
| Raw gap | Regression-to-the-mean bias | Bias correction fitted on healthy val |
| No gap validation | "Biological age" never shown | Gap vs hypertension, diabetes, diabetes years, DR grade |
| Frangi + top-15% threshold | Detects the image edge and noise; no artery/vein | AutoMorph |
| XGBoost biomarkers → real age | Explained a different model | Biomarkers → RETFound's corrected gap |
| `gradcam.py` (attention rollout from CLS) | Wrong token, no preprocessing, wrong name | Occlusion + region enrichment + deletion test |
| Unfroze blocks 10–11 of 24 | Not the "last blocks" | Frozen RETFound + ridge |
| Ensemble clamped EfficientNet output | Invalid ensemble | Dropped |

The `retinal_final` scripts hard-code paths like `C:\RAG 1\...` and import `src.*` modules from the old
layout, so they will not run from here. That is expected.

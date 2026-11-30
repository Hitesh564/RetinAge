# RetinAge API

Backend of the website's live demo. Two ways to use it:

* **`POST /analyze` — the whole pipeline, step by step** (what the website shows). One photo + age,
  sex and camera → 13 steps, each with its own images and numbers, returned as they finish:

  | # | step | what it shows | time on the laptop CPU |
  |---|------|---------------|------------------------|
  | 1 | input | quality checks (resolution, retina in frame, exposure, focus) | <1 s |
  | 2 | preprocess | the 224 px model input and its 14 × 14 patches | <1 s |
  | 3 | encode | the 1,024 RETFound features as a 32 × 32 tile | ~3 s |
  | 4 | estimate | ridge weight × feature per dimension → raw age | <1 s |
  | 5 | correct | bias correction → corrected gap, retinal age, healthy range | <1 s |
  | 6 | automorph | AutoMorph M0 crop | ~15 s |
  | 7 | occlusion | occlusion map (7 × 7 grid for speed; the study used 13 × 13) | ~40 s |
  | 8 | vessels | vessel mask + overlay | ~55 s |
  | 9 | artery_vein | artery / vein map | ~50 s |
  | 10 | disc | optic disc and cup outlines | ~40 s |
  | 11 | biomarkers | 12 measurements → normative z-scores (age, sex, camera) | ~40 s |
  | 12 | explain | coefficient × z per biomarker (years) + region enrichment of the occlusion map | ~1 s |
  | 13 | report | summary | – |

  About 4 minutes in total (plus ~35 s to load RETFound when the server starts). Checked on a
  healthy test eye: the demo's raw age (65.9), gap (−4.4) and retinal age (76.6) equal the
  pipeline's stored values for that eye. If AutoMorph is not installed, steps 6–12 are skipped and
  Branch A still runs.

* **`POST /predict` — age only**: one fundus photo + chronological age → retinal age,
  bias-corrected gap and whether it is outside the healthy range. It reuses the pipeline's own
code (Stage 3 preprocessing, frozen RETFound + flip averaging, the ridge head folded into torch,
the Stage 5 bias correction), so a prediction equals the pipeline's for the same image
(checked: 67.37 vs 67.367 years on a healthy test image).

## Run locally

```bash
pip install -r requirements-api.txt
uvicorn api.app:app --port 8000          # from the repository root (Windows: .venv/Scripts/python.exe -m uvicorn ...)
curl -F file=@eye.jpg -F age=55 http://127.0.0.1:8000/predict
curl -F file=@eye.jpg -F age=55 -F sex=F -F camera=canon http://127.0.0.1:8000/analyze   # -> {"id": ...}
curl http://127.0.0.1:8000/analyze/<id>                                                   # poll
```

When the website runs on the same machine (`npm run dev` in `web/`), it finds the API at
`http://127.0.0.1:8000` by itself; elsewhere set `NEXT_PUBLIC_API_URL`.

Offline copy of the walkthrough for one eye (images + contact sheet, git-ignored because these are
patient photos): `python scripts/pipeline_walkthrough.py --image-id <id>`.

Response:

```json
{"retinal_age": 61.2, "raw_predicted_age": 59.8, "corrected_gap": 6.2, "normal_range": [-14.67, 14.67],
 "outside_normal_range": false, "chronological_age": 55.0, "seconds": 1.9,
 "disclaimer": "Research prototype, not a diagnosis or a medical device."}
```


## Deploy (Hugging Face Docker Space, free CPU)

RETFound (ViT-L, ~1.2 GB in memory) is too large for Vercel functions, so the API runs separately.

1. Run Stages 1–5 so `outputs/models/ridge_age_model.joblib` and `outputs/tables/bias_correction.json` exist.
2. Create a Docker Space; push this repository plus those two files (they are git-ignored here).
3. Add the secret `HF_TOKEN` (an account that has accepted RETFound's terms) and
   `RETINAGE_ALLOWED_ORIGINS=https://<your-site>.vercel.app`.
4. Set `NEXT_PUBLIC_API_URL` in Vercel to the Space URL.

**Before publishing the ridge model:** it was fitted on BRSET (PhysioNet credentialed licence). The
file holds 1,024 regression weights, no images or patient rows; check that sharing a derived model
is acceptable under the licence before making it public.

`/predict` works in memory only. `/analyze` needs files for AutoMorph: the photo goes to a temporary
folder that is deleted when the job ends, and results stay in memory for 30 minutes. Nothing is
logged. The hosted Space can run `/analyze` only if AutoMorph and its virtual environment are
installed there; otherwise the site shows Branch A and marks the AutoMorph steps as skipped. Inputs are validated (image type, size,
not black, age 18–90). Research prototype, not a diagnosis.

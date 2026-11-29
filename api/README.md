# RetinAge API

Backend of the website's live demo: one fundus photo + chronological age → retinal age,
bias-corrected gap and whether it is outside the healthy range. It reuses the pipeline's own
code (Stage 3 preprocessing, frozen RETFound + flip averaging, the ridge head folded into torch,
the Stage 5 bias correction), so a prediction equals the pipeline's for the same image
(checked: 67.37 vs 67.367 years on a healthy test image).

## Run locally

```bash
pip install -r requirements-api.txt
uvicorn api.app:app --port 8000
curl -F file=@eye.jpg -F age=55 http://localhost:8000/predict
```

Response:

```json
{"retinal_age": 61.2, "raw_predicted_age": 59.8, "corrected_gap": 6.2, "normal_range": [-14.67, 14.67],
 "outside_normal_range": false, "chronological_age": 55.0, "seconds": 1.9,
 "disclaimer": "Research prototype, not a diagnosis or a medical device."}
```

Then set `NEXT_PUBLIC_API_URL=http://localhost:8000` for the website (`web/`).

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

Uploads are decoded in memory and never stored or logged. Inputs are validated (image type, size,
not black, age 18–90). Research prototype, not a diagnosis.

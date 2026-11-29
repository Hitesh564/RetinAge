"""Stage 8b: normative ("growth chart") z-scores for each biomarker.

For each of the 12 biomarkers, on **healthy_train** images only:

1. winsorise at the 1st / 99th percentile (thresholds from healthy_train, applied to everyone);
2. fit OLS ``biomarker ~ age + I(age**2) + C(sex) + C(camera)``;
3. ``z = (value - predicted) / residual_SD``; flag ``|z| > 2``.

The fitted models (params, residual SD, winsor limits, camera levels) are saved so a new patient
can be scored the same way. The z-scores are merged with the corrected gap of the chosen age model.

Outputs: ``tables/gaps_biomarkers[ _<model>].csv`` (per image, git-ignored),
``models/normative_models.joblib``, ``tables/normative_summary.csv`` (aggregate).

Usage::

    python -m src.vessels.normative_z --config configs/config.yaml [--model ridge]
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from src.common import (
    DEFAULT_MODEL,
    HEALTHY_TRAIN,
    MODELS,
    get_logger,
    load_config,
    stage_parser,
    start_run_log,
)
from src.vessels.import_automorph import BIOMARKERS

log = get_logger("stage8.normative_z")

FORMULA_RHS = "age + I(age**2) + C(sex) + C(camera)"
MIN_FIT_N = 30


def fit_normative(train: pd.DataFrame, biomarker: str) -> dict | None:
    d = train[["age", "sex", "camera", biomarker]].dropna()
    if len(d) < MIN_FIT_N:
        log.warning("%s: only %d healthy_train values, no normative model", biomarker, len(d))
        return None
    lo, hi = np.percentile(d[biomarker], [1, 99])
    d = d.assign(**{biomarker: d[biomarker].clip(lo, hi)})
    fit = smf.ols(f"Q('{biomarker}') ~ {FORMULA_RHS}", data=d).fit()
    resid_sd = float(np.sqrt(fit.scale))
    r2 = float(fit.rsquared)
    fit.remove_data()  # keep params + formula only (small, reusable for new patients)
    return {
        "biomarker": biomarker,
        "winsor": (float(lo), float(hi)),
        "params": fit.params.to_dict(),
        "resid_sd": resid_sd,
        "n": int(len(d)),
        "r2": r2,
        "age_coef": float(fit.params["age"]),
        "cameras": sorted(d["camera"].unique()),
        "sexes": sorted(d["sex"].unique()),
        "fit": fit,
    }


def score(df: pd.DataFrame, model: dict) -> pd.Series:
    """z-score for every row with a value; unseen camera/sex levels fall back to the reference level."""
    b = model["biomarker"]
    lo, hi = model["winsor"]
    d = df[["age", "sex", "camera"]].copy()
    d.loc[~d["camera"].isin(model["cameras"]), "camera"] = model["cameras"][0]
    d.loc[~d["sex"].isin(model["sexes"]), "sex"] = model["sexes"][0]
    pred = np.asarray(model["fit"].predict(d))
    value = df[b].clip(lo, hi)
    return (value - pred) / model["resid_sd"]


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = stage_parser(__doc__)
    parser.add_argument(
        "--model", choices=MODELS, default=DEFAULT_MODEL, help="age model whose gap to attach"
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    start_run_log(cfg, __file__)

    bio = pd.read_csv(cfg.artefact("biomarkers", mkdir=False), dtype={"image_id": str})
    gaps = pd.read_csv(cfg.artefact("gaps", mkdir=False, tag=args.model), dtype={"image_id": str})
    df = gaps.merge(bio.drop(columns=["dataset", "split"]), on="image_id", how="inner")
    df = df.dropna(subset=["sex"])
    train = df[df["split"] == HEALTHY_TRAIN]
    log.info("Normative fit on %d healthy_train images with biomarkers", len(train))

    models, rows = {}, []
    for b in BIOMARKERS:
        m = fit_normative(train, b)
        if m is None:
            continue
        models[b] = m
        df[f"{b}_w"] = df[b].clip(*m["winsor"])
        df[f"z_{b}"] = score(df, m)
        df[f"flag_{b}"] = df[f"z_{b}"].abs() > 2
        rows.append({k: m[k] for k in ("biomarker", "n", "r2", "age_coef", "resid_sd")}
                    | {"winsor_low": m["winsor"][0], "winsor_high": m["winsor"][1],
                       "pct_flagged_all": round(100 * float(df[f"flag_{b}"].mean()), 2)})  # fmt: skip

    joblib.dump({"formula_rhs": FORMULA_RHS, "models": models}, cfg.artefact("normative_models"))
    df.to_csv(cfg.artefact("gaps_biomarkers", tag=args.model), index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(cfg.artefact("normative_summary"), index=False)
    with pd.option_context("display.width", 140, "display.float_format", "{:.4g}".format):
        print("\n" + summary.to_string(index=False))
    return df


if __name__ == "__main__":
    main()

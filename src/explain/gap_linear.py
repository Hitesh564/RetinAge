"""Stage 9a (main explanation): which vascular biomarkers are associated with the corrected gap?

OLS ``corrected_gap ~ z_* + C(sex) + C(dataset)`` with patient-clustered SEs, on images the age model
never trained on (healthy_test + disease_pool). Two feature sets: **core** (9 whole-image biomarkers,
all rows) and **extended** (all 12, rows where the optic disc was found).

* coefficient = years of corrected gap per +1 SD of the biomarker's normative z-score (95% CI, p, BH p);
* per-patient contribution of a biomarker = coef x z (for a linear model this equals its SHAP value);
* grouped 5-fold CV R² by patient (for the linear-vs-XGBoost decision in gap_xgb_shap).

Also draws the mean-z heatmap per clinical group. Associations only, never causes.

Usage::

    python -m src.explain.gap_linear --config configs/config.yaml [--model ridge]
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict

from src import plotting as P
from src.analysis.disease_groups import group_masks
from src.analysis.stats_utils import bh, ols_clustered
from src.common import (
    DEFAULT_MODEL,
    DISEASE_POOL,
    HEALTHY_TEST,
    MODELS,
    get_logger,
    load_config,
    stage_parser,
    start_run_log,
)
from src.explain.common_features import (
    FEATURE_SETS,
    design_matrix,
    explain_rows,
    label,
    missing_report,
)

log = get_logger("stage9.gap_linear")


def fit_linear(d: pd.DataFrame, zcols: list[str]) -> tuple[pd.DataFrame, dict]:
    covars = " + C(sex)" + (" + C(dataset)" if d["dataset"].nunique() > 1 else "")
    fit = ols_clustered("corrected_gap ~ " + " + ".join(zcols) + covars, d)
    ci = fit.conf_int()
    coefs = pd.DataFrame({
        "biomarker": zcols,
        "label": [label(z) for z in zcols],
        "coef_years_per_sd": [fit.params[z] for z in zcols],
        "ci_low": [ci.loc[z, 0] for z in zcols],
        "ci_high": [ci.loc[z, 1] for z in zcols],
        "t": [fit.tvalues[z] for z in zcols],
        "p": [fit.pvalues[z] for z in zcols],
    })  # fmt: skip
    coefs["p_bh"] = bh(coefs["p"])
    X, y, groups = (
        design_matrix(d, zcols),
        d["corrected_gap"].to_numpy(),
        d["patient_uid"].to_numpy(),
    )
    oof = cross_val_predict(LinearRegression(), X, y, groups=groups, cv=GroupKFold(5))
    info = {
        "n_images": int(len(d)),
        "n_patients": int(d["patient_uid"].nunique()),
        "r2_in_sample": float(fit.rsquared),
        "cv_r2": float(r2_score(y, oof)),
        "cv_mae": float(mean_absolute_error(y, oof)),
    }
    return coefs, info


def plot_coefficients(results: dict[str, pd.DataFrame], infos: dict, path) -> None:
    P.apply_style()
    sets = [s for s in FEATURE_SETS if s in results]
    fig, axes = plt.subplots(1, len(sets), figsize=(6.2 * len(sets), 4.8), squeeze=False)
    for ax, s in zip(axes[0], sets, strict=True):
        c = results[s].sort_values("coef_years_per_sd")
        y = np.arange(len(c))
        sig = c["p_bh"] < 0.05
        ax.axvline(0, color=P.AXIS, lw=1)
        ax.errorbar(c["coef_years_per_sd"], y, xerr=[c["coef_years_per_sd"] - c["ci_low"], c["ci_high"] - c["coef_years_per_sd"]],
                    fmt="none", ecolor=P.MUTED, elinewidth=1.5, capsize=2)  # fmt: skip
        ax.scatter(
            c["coef_years_per_sd"][~sig],
            y[~sig],
            s=36,
            facecolor=P.SURFACE,
            edgecolor=P.BLUE,
            lw=1.5,
            zorder=3,
            label="BH p ≥ 0.05",
        )
        ax.scatter(
            c["coef_years_per_sd"][sig], y[sig], s=36, color=P.BLUE, zorder=3, label="BH p < 0.05"
        )
        ax.set_yticks(y, c["label"])
        ax.set_xlabel("Years of corrected gap per +1 SD (95% CI)")
        i = infos[s]
        ax.set_title(f"{s.capitalize()} set: n={i['n_images']}, CV R²={i['cv_r2']:.3f}", loc="left")
        ax.grid(axis="y", visible=False)
    axes[0][0].legend(loc="lower right")
    P.footnote(fig, "OLS gap ~ biomarker z-scores + sex + dataset, patient-clustered SEs; healthy test + disease pool. "
                    "Associations, not causes.")  # fmt: skip
    fig.tight_layout()
    P.save(fig, path)


def plot_z_by_group(df: pd.DataFrame, zcols: list[str], path) -> pd.DataFrame:
    ref = df[df["split"] == HEALTHY_TEST]
    pool = df[df["split"] == DISEASE_POOL].dropna(subset=["sex"])
    groups = {"Healthy test": ref, **{k: pool[m] for k, m in group_masks(pool).items()}}
    groups = {k: v for k, v in groups.items() if len(v) >= 20}
    mat = pd.DataFrame({k: v[zcols].mean() for k, v in groups.items()}).T
    mat.columns = [label(z) for z in zcols]
    P.apply_style()
    fig, ax = plt.subplots(figsize=(1.0 * len(zcols) + 3, 0.45 * len(mat) + 2))
    lim = max(0.25, float(np.nanmax(np.abs(mat.to_numpy()))))
    im = ax.imshow(mat.to_numpy(), cmap=P.DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(mat.columns)), mat.columns, rotation=40, ha="right")
    ax.set_yticks(range(len(mat)), [f"{k} (n={len(groups[k])})" for k in mat.index])
    ax.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7, color=P.INK)
    fig.colorbar(im, ax=ax, label="mean z (SD from healthy norm)", shrink=0.8)
    ax.set_title("Biomarker z-scores by clinical group", loc="left")
    fig.tight_layout()
    P.save(fig, path)
    return mat


def main(argv: list[str] | None = None) -> dict:
    parser = stage_parser(__doc__)
    parser.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    start_run_log(cfg, __file__)
    df = pd.read_csv(
        cfg.artefact("gaps_biomarkers", mkdir=False, tag=args.model), dtype={"image_id": str}
    )

    results, infos = {}, {}
    for s in FEATURE_SETS:
        d, zcols = explain_rows(df, s)
        if len(d) < 50:
            log.warning("%s set: only %d rows, skipped", s, len(d))
            continue
        results[s], infos[s] = fit_linear(d, zcols)
        log.info("%-8s set: n=%d images, in-sample R² %.3f, grouped CV R² %.3f",
                 s, infos[s]["n_images"], infos[s]["r2_in_sample"], infos[s]["cv_r2"])  # fmt: skip
    if not results:
        raise RuntimeError("No feature set had enough rows with biomarkers")

    table = pd.concat([r.assign(feature_set=s) for s, r in results.items()], ignore_index=True)
    table.to_csv(cfg.artefact("gap_linear_coefficients", tag=args.model), index=False)
    summary = {"missing": missing_report(df), "fits": infos, "model": args.model}
    cfg.artefact("gap_linear_summary", tag=args.model).write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    plot_coefficients(results, infos, cfg.artefact("fig_linear_coefficients", tag=args.model))
    core_z = [f"z_{b}" for b in FEATURE_SETS["extended"] if f"z_{b}" in df]
    plot_z_by_group(df, core_z, cfg.artefact("fig_biomarker_z_by_group", tag=args.model))

    with pd.option_context("display.width", 160, "display.float_format", "{:.3g}".format):
        print(
            "\n"
            + table[
                ["feature_set", "label", "coef_years_per_sd", "ci_low", "ci_high", "p_bh"]
            ].to_string(index=False)
        )
    return summary


if __name__ == "__main__":
    main()

"""Stage 9b (support): XGBoost + SHAP on the same inputs as the linear model, plus two comparisons.

* XGBoost biomarker z-scores (+ sex, dataset) -> corrected gap; grouped 5-fold CV by patient (R², MAE).
* SHAP (TreeExplainer): beeswarm, mean |SHAP| bar, dependence plots for the top 3, waterfalls for
  example eyes (high / typical / low gap).
* Agreement: Spearman correlation of the linear |t| ranking vs the mean |SHAP| ranking.
* Decision rule: the final per-patient explanation uses **linear** unless XGBoost's CV R² is higher
  by more than 0.03.
* Baseline (the old project's idea): XGBoost on raw biomarkers (+ sex, camera) -> **chronological age**,
  grouped CV on healthy_train; compared with RETFound ridge's out-of-fold MAE on the same split. Shows
  how much more aging signal the deep model captures than classic vessel measurements.

SHAP explains the surrogate (XGBoost) model, not RETFound itself.

Usage::

    python -m src.explain.gap_xgb_shap --config configs/config.yaml [--model ridge]
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy import stats
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

from src import plotting as P
from src.common import (
    DEFAULT_MODEL,
    HEALTHY_TRAIN,
    MODELS,
    get_logger,
    load_config,
    stage_parser,
    start_run_log,
)
from src.explain.common_features import FEATURE_SETS, design_matrix, explain_rows, label
from src.vessels.import_automorph import BIOMARKERS

log = get_logger("stage9.gap_xgb_shap")
XGB_PARAMS = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                  random_state=42, n_jobs=4)  # fmt: skip
DECISION_MARGIN = 0.03


def grouped_cv(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    oof = np.zeros(len(y))
    folds = []
    for k, (tr, te) in enumerate(GroupKFold(5).split(X, y, groups)):
        m = XGBRegressor(**XGB_PARAMS).fit(X.iloc[tr], y[tr])
        oof[te] = m.predict(X.iloc[te])
        folds.append(
            {
                "fold": k,
                "n": len(te),
                "r2": r2_score(y[te], oof[te]),
                "mae": mean_absolute_error(y[te], oof[te]),
            }
        )
    return oof, folds


def shap_figures(model, X: pd.DataFrame, d: pd.DataFrame, cfg, tag) -> pd.Series:
    names = [label(c) if c.startswith("z_") else c for c in X.columns]
    Xn = X.set_axis(names, axis=1)
    sv = shap.TreeExplainer(model)(Xn)
    mean_abs = pd.Series(np.abs(sv.values).mean(0), index=X.columns).sort_values(ascending=False)

    P.apply_style()
    shap.plots.beeswarm(sv, max_display=len(names), show=False)
    plt.title("SHAP: biomarker effects on the corrected gap (XGBoost)", loc="left", fontsize=11)
    P.save(plt.gcf(), cfg.artefact("fig_shap_beeswarm", tag=tag))
    shap.plots.bar(sv, max_display=len(names), show=False)
    plt.title("Mean |SHAP| (years)", loc="left", fontsize=11)
    P.save(plt.gcf(), cfg.artefact("fig_shap_bar", tag=tag))

    top3 = [c for c in mean_abs.index if c.startswith("z_")][:3]
    fig, axes = plt.subplots(1, len(top3), figsize=(4.6 * len(top3), 3.8), squeeze=False)
    for ax, c in zip(axes[0], top3, strict=True):
        j = list(X.columns).index(c)
        ax.scatter(X[c], sv.values[:, j], s=6, alpha=0.4, color=P.BLUE, edgecolor="none")
        ax.axhline(0, color=P.AXIS, lw=1)
        ax.set_xlabel(f"{label(c)} (z)")
        ax.set_ylabel("SHAP (years)")
    fig.suptitle(
        "SHAP dependence: top 3 biomarkers", x=0.01, ha="left", fontsize=11, fontweight="semibold"
    )
    fig.tight_layout()
    P.save(fig, cfg.artefact("fig_shap_dependence", tag=tag))

    gap = d["corrected_gap"].to_numpy()
    examples = {
        "high gap": int(np.argmax(gap)),
        "typical": int(np.argmin(np.abs(gap - np.median(gap)))),
        "low gap": int(np.argmin(gap)),
    }
    # SHAP's waterfall draws at full-figure size, so render each example on its own, then join them.
    combined = cfg.artefact("fig_shap_waterfalls", tag=tag)
    parts = []
    for name, i in examples.items():
        shap.plots.waterfall(sv[i], max_display=8, show=False)
        fig = plt.gcf()
        fig.set_size_inches(7.5, 4.8)
        plt.title(
            f"{name}: {d.loc[i, 'image_id']} (corrected gap {gap[i]:+.1f} y)",
            fontsize=10,
            loc="left",
        )
        parts.append(
            P.save(fig, combined.with_name(f"{combined.stem}_{name.replace(' ', '_')}.png"))
        )
    imgs = [plt.imread(p) for p in parts]
    h = max(im.shape[0] for im in imgs)
    padded = [
        np.pad(im, ((0, h - im.shape[0]), (0, 0), (0, 0)), constant_values=1.0) for im in imgs
    ]
    plt.imsave(combined, np.concatenate(padded, axis=1))
    return mean_abs


def age_baseline(df: pd.DataFrame, cfg) -> dict:
    """Raw (winsorised) biomarkers -> chronological age on healthy_train, grouped CV."""
    cols = [f"{b}_w" for b in BIOMARKERS if f"{b}_w" in df]
    d = df[df["split"] == HEALTHY_TRAIN].dropna(
        subset=[*[f"{b}_w" for b in FEATURE_SETS["core"]], "sex"]
    )
    if len(d) < 50:
        return {"note": f"only {len(d)} healthy_train rows with biomarkers"}
    X = d[cols].copy()
    X["sex_F"] = (d["sex"] == "F").astype(float)
    for cam in sorted(d["camera"].unique())[1:]:
        X[f"camera_{cam}"] = (d["camera"] == cam).astype(float)
    y, groups = d["age"].to_numpy(float), d["patient_uid"].to_numpy()
    oof, _ = grouped_cv(X, y, groups)
    ridge = json.loads(cfg.artefact("age_metrics", mkdir=False).read_text(encoding="utf-8"))
    ridge_oof = ridge["splits"].get("healthy_train_oof", {})
    same_rows = d["pred_age"].notna()
    return {
        "n_images": int(len(d)),
        "xgb_biomarkers_to_age_cv_mae": float(mean_absolute_error(y, oof)),
        "xgb_biomarkers_to_age_cv_r2": float(r2_score(y, oof)),
        "retfound_ridge_oof_mae_same_images": float(
            np.mean(np.abs(d.loc[same_rows, "pred_age"] - d.loc[same_rows, "age"]))
        ),
        "retfound_ridge_oof_mae_all_healthy_train": ridge_oof.get("mae"),
    }


def main(argv: list[str] | None = None) -> dict:
    parser = stage_parser(__doc__)
    parser.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    start_run_log(cfg, __file__)
    df = pd.read_csv(
        cfg.artefact("gaps_biomarkers", mkdir=False, tag=args.model), dtype={"image_id": str}
    )
    linear = json.loads(
        cfg.artefact("gap_linear_summary", mkdir=False, tag=args.model).read_text(encoding="utf-8")
    )
    coefs = pd.read_csv(cfg.artefact("gap_linear_coefficients", mkdir=False, tag=args.model))

    rows, out = [], {"model": args.model}
    for s in FEATURE_SETS:
        d, zcols = explain_rows(df, s)
        if s not in linear["fits"] or len(d) < 50:
            continue
        X, y, groups = (
            design_matrix(d, zcols),
            d["corrected_gap"].to_numpy(),
            d["patient_uid"].to_numpy(),
        )
        oof, folds = grouped_cv(X, y, groups)
        xgb_r2, lin_r2 = float(r2_score(y, oof)), linear["fits"][s]["cv_r2"]
        rows += [{"feature_set": s, **f} for f in folds]
        out[s] = {"n_images": len(d), "xgb_cv_r2": xgb_r2, "xgb_cv_mae": float(mean_absolute_error(y, oof)),
                  "linear_cv_r2": lin_r2, "chosen": "xgboost" if xgb_r2 > lin_r2 + DECISION_MARGIN else "linear"}  # fmt: skip
        log.info(
            "%-8s set: XGBoost CV R² %.3f vs linear %.3f -> use %s",
            s,
            xgb_r2,
            lin_r2,
            out[s]["chosen"],
        )
        if s == "core":
            model = XGBRegressor(**XGB_PARAMS).fit(X, y)
            mean_abs = shap_figures(model, X, d, cfg, args.model)
            out[s]["shap_mean_abs_years"] = {
                (label(c) if c.startswith("z_") else c): round(float(v), 4)
                for c, v in mean_abs.items()
            }
            lin_t = coefs[coefs.feature_set == s].set_index("biomarker")["t"].abs()
            common = [c for c in lin_t.index if c in mean_abs.index]
            rho = stats.spearmanr(lin_t[common], mean_abs[common])
            out["agreement_spearman_linear_t_vs_shap"] = {
                "rho": float(rho.statistic),
                "p": float(rho.pvalue),
                "n_features": len(common),
            }

    pd.DataFrame(rows).to_csv(cfg.artefact("gap_xgb_cv", tag=args.model), index=False)
    out["age_baseline"] = age_baseline(df, cfg)
    cfg.artefact("gap_xgb_summary", tag=args.model).write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    log.info("Summary: %s", json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()

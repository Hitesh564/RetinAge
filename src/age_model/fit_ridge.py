"""Stage 4: ridge age model on frozen RETFound embeddings, fitted on healthy_train only.

* ``Pipeline(StandardScaler, Ridge)``; alpha by ``GridSearchCV(GroupKFold, groups=patient_uid, neg MAE)``.
* healthy_train predictions are **out-of-fold** (same grouped folds); the final model, refit on all of
  healthy_train, predicts every other image.
* Metrics per split (MAE, R², mean error) and healthy_test subgroup metrics (n >= 10).

Outputs: ``models/ridge_age_model.joblib``, ``tables/age_predictions.csv`` (per image, git-ignored),
``tables/age_model_metrics.json``, ``tables/test_metrics_by_subgroup.csv``.

Usage::

    python -m src.age_model.fit_ridge --config configs/config.yaml
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src.age_model.embeddings_io import load_embeddings
from src.common import (
    DISEASE_POOL,
    HEALTHY_TEST,
    HEALTHY_TRAIN,
    HEALTHY_VAL,
    Config,
    get_logger,
    load_config,
    stage_parser,
    start_run_log,
)

log = get_logger("stage4.ridge")

MIN_SUBGROUP_N = 10


def load_design(cfg: Config, emb_dir=None) -> tuple[pd.DataFrame, np.ndarray]:
    """Master table rows that have an ok embedding, aligned with the embedding matrix."""
    table = pd.read_csv(cfg.artefact("master_table", mkdir=False), dtype={"image_id": str})
    if "split" not in table:
        raise ValueError("master table has no split column; run src.data.make_splits")
    meta, emb = load_embeddings(emb_dir or cfg.artefact("embeddings_dir", mkdir=False))
    meta = meta.assign(_row=np.arange(len(meta)))
    df = table.merge(meta[["image_id", "dataset", "_row"]], on=["image_id", "dataset"], how="inner")
    n_missing = len(table) - len(df)
    if n_missing:
        log.warning("%d master-table rows have no usable embedding and are skipped", n_missing)
    X = emb[df.pop("_row").to_numpy()]
    return df.reset_index(drop=True), X


def fit_alpha(X: np.ndarray, y: np.ndarray, groups: np.ndarray, alphas, folds: int) -> GridSearchCV:
    search = GridSearchCV(
        make_pipeline(StandardScaler(), Ridge()),
        param_grid={"ridge__alpha": list(alphas)},
        cv=GroupKFold(n_splits=folds),
        scoring="neg_mean_absolute_error",
        refit=True,
        n_jobs=1,
    )
    search.fit(X, y, groups=groups)
    best = search.best_params_["ridge__alpha"]
    if best in (min(alphas), max(alphas)):
        log.warning(
            "Best alpha %g is at the edge of the grid %s; consider widening it", best, alphas
        )
    log.info("Best alpha %g (CV MAE %.2f y)", best, -search.best_score_)
    return search


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - y
    return {
        "n": int(len(y)),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(r2_score(y, pred)) if len(y) > 1 else float("nan"),
        "mean_error": float(np.mean(err)),
        "pearson_r": float(np.corrcoef(y, pred)[0, 1]) if len(y) > 1 else float("nan"),
    }


def split_metrics(df: pd.DataFrame) -> dict:
    out = {}
    for name, key in (
        ("healthy_train_oof", HEALTHY_TRAIN),
        ("healthy_val", HEALTHY_VAL),
        ("healthy_test", HEALTHY_TEST),
        ("disease_pool", DISEASE_POOL),
    ):
        d = df[df["split"] == key]
        if len(d):
            out[name] = {**metrics(d["age"].to_numpy(), d["pred_age"].to_numpy()),
                         "patients": int(d["patient_uid"].nunique())}  # fmt: skip
    return out


def subgroup_metrics(test: pd.DataFrame, age_bins) -> pd.DataFrame:
    test = test.assign(age_band=pd.cut(test["age"], bins=age_bins, right=False).astype(str))
    rows = []
    for col in ("dataset", "sex", "camera", "age_band"):
        for level, d in test.groupby(col):
            if len(d) < MIN_SUBGROUP_N:
                continue
            m = metrics(d["age"].to_numpy(), d["pred_age"].to_numpy())
            rows.append(
                {"variable": col, "level": level, "patients": d["patient_uid"].nunique(), **m}
            )
    return pd.DataFrame(rows)


def fit_and_predict(
    df: pd.DataFrame, X: np.ndarray, rcfg: dict
) -> tuple[Pipeline, pd.DataFrame, dict]:
    train = (df["split"] == HEALTHY_TRAIN).to_numpy()
    y, groups = df.loc[train, "age"].to_numpy(float), df.loc[train, "patient_uid"].to_numpy()
    log.info("Fitting on healthy_train: %d images / %d patients", train.sum(), len(set(groups)))

    search = fit_alpha(X[train], y, groups, rcfg["alphas"], rcfg["cv_folds"])
    model: Pipeline = search.best_estimator_
    oof = cross_val_predict(
        clone(model),  # same hyper-parameters, refit per fold
        X[train], y, groups=groups, cv=GroupKFold(n_splits=rcfg["cv_folds"]),
    )  # fmt: skip

    df = df.copy()
    df["pred_age"] = np.nan
    df.loc[train, "pred_age"] = oof
    df.loc[~train, "pred_age"] = model.predict(X[~train])
    df["pred_source"] = np.where(train, "oof", "model")

    cv = pd.DataFrame(search.cv_results_)[
        ["param_ridge__alpha", "mean_test_score", "std_test_score"]
    ]
    info = {
        "best_alpha": float(search.best_params_["ridge__alpha"]),
        "alpha_grid_cv_mae": {
            str(a): round(-float(s), 4)
            for a, s in zip(cv.param_ridge__alpha, cv.mean_test_score, strict=True)
        },
        "cv_folds": int(rcfg["cv_folds"]),
    }
    return model, df, info


def main(argv: list[str] | None = None) -> dict:
    args = stage_parser(__doc__).parse_args(argv)
    cfg = load_config(args.config)
    start_run_log(cfg, __file__)
    df, X = load_design(cfg)
    model, df, info = fit_and_predict(df, X, cfg["ridge"])

    joblib.dump(model, cfg.artefact("ridge_model"))
    df.to_csv(cfg.artefact("age_predictions"), index=False)
    result = {**info, "n_features": int(X.shape[1]), "splits": split_metrics(df)}
    cfg.artefact("age_metrics").write_text(json.dumps(result, indent=2), encoding="utf-8")
    sub = subgroup_metrics(df[df["split"] == HEALTHY_TEST], cfg["splits"]["age_bins"])
    sub.to_csv(cfg.artefact("test_subgroup_metrics"), index=False)

    for name, m in result["splits"].items():
        log.info(
            "%-18s n=%5d  MAE %.2f  R² %.3f  mean error %+.2f",
            name,
            m["n"],
            m["mae"],
            m["r2"],
            m["mean_error"],
        )
    return result


if __name__ == "__main__":
    main()

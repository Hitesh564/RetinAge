"""Stage 5: retinal age gap and its bias correction.

Age models regress towards the mean: young eyes are over-estimated, old eyes under-estimated, so the
raw gap correlates with age. The correction (Smith et al., NeuroImage 2019 style) is fitted on
**healthy_val** only and applied to everyone::

    raw_gap       = pred_age - age
    a, b          = polyfit(healthy_val.age, healthy_val.raw_gap, 1)
    expected_gap  = a * age + b
    corrected_gap = raw_gap - expected_gap

Check: on healthy_test, |Pearson r(corrected_gap, age)| < 0.05.

Outputs: ``tables/gaps.csv`` (per image, git-ignored), ``tables/bias_correction.json``,
``figures/gap_bias_correction.png``.

Usage::

    python -m src.gap.bias_correction --config configs/config.yaml
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src import plotting as P
from src.common import (
    DEFAULT_MODEL,
    HEALTHY_TEST,
    HEALTHY_VAL,
    MODELS,
    get_logger,
    load_config,
    stage_parser,
    start_run_log,
)

log = get_logger("stage5.bias_correction")

R_AFTER_MAX = 0.05


def fit_correction(val: pd.DataFrame) -> tuple[float, float]:
    a, b = np.polyfit(val["age"].to_numpy(float), (val["pred_age"] - val["age"]).to_numpy(float), 1)
    return float(a), float(b)


def apply_correction(df: pd.DataFrame, a: float, b: float) -> pd.DataFrame:
    df = df.copy()
    df["raw_gap"] = df["pred_age"] - df["age"]
    df["expected_gap"] = a * df["age"] + b
    df["corrected_gap"] = df["raw_gap"] - df["expected_gap"]
    df["corrected_pred_age"] = df["age"] + df["corrected_gap"]
    return df


def summarise(df: pd.DataFrame, a: float, b: float) -> dict:
    test = df[df["split"] == HEALTHY_TEST]
    r_before = stats.pearsonr(test["age"], test["raw_gap"])
    r_after = stats.pearsonr(test["age"], test["corrected_gap"])
    sd = float(test["corrected_gap"].std(ddof=1))
    return {
        "fitted_on": HEALTHY_VAL,
        "n_fit": int((df["split"] == HEALTHY_VAL).sum()),
        "slope_a": a,
        "intercept_b": b,
        "healthy_test": {
            "n": int(len(test)),
            "pearson_r_gap_age_before": float(r_before.statistic),
            "p_before": float(r_before.pvalue),
            "pearson_r_gap_age_after": float(r_after.statistic),
            "p_after": float(r_after.pvalue),
            "corrected_gap_mean": float(test["corrected_gap"].mean()),
            "corrected_gap_sd": sd,
            "normal_range": [-1.96 * sd, 1.96 * sd],
            "corrected_mae": float(np.abs(test["corrected_gap"]).mean()),
        },
        "check_abs_r_after_lt": R_AFTER_MAX,
        "check_passed": bool(abs(r_after.statistic) < R_AFTER_MAX),
    }


def plot(df: pd.DataFrame, a: float, b: float, summary: dict, path) -> None:
    P.apply_style()
    test = df[df["split"] == HEALTHY_TEST]
    t = summary["healthy_test"]
    ages = np.linspace(test["age"].min(), test["age"].max(), 50)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    panels = (
        ("raw_gap", "Before correction", t["pearson_r_gap_age_before"], a * ages + b),
        ("corrected_gap", "After correction", t["pearson_r_gap_age_after"], 0 * ages),
    )
    for ax, (col, title, r, line) in zip(axes, panels, strict=True):
        for i, (ds, d) in enumerate(test.groupby("dataset")):
            ax.scatter(d["age"], d[col], s=10, alpha=0.45, color=P.SERIES[i], edgecolor="none",
                       label=f"{ds.upper()} (n={len(d)})")  # fmt: skip
        ax.plot(ages, line, color=P.INK_2, lw=2,
                label="bias fit on healthy val" if col == "raw_gap" else "zero gap")  # fmt: skip
        ax.axhline(0, color=P.AXIS, lw=1, zorder=0)
        ax.set_title(f"{title}   r = {r:+.3f}", loc="left")
        ax.set_xlabel("Chronological age (years)")
    axes[0].set_ylabel("Retinal age gap (years)")
    lo, hi = t["normal_range"]
    axes[1].axhspan(lo, hi, color=P.GRID, alpha=0.5, zorder=0, lw=0)
    axes[1].text(
        ages[-1], hi, f"±1.96 SD = ±{hi:.1f} y", ha="right", va="bottom", fontsize=8, color=P.INK_2
    )
    axes[0].legend(loc="upper right")
    P.footnote(fig, f"Healthy test set (n={t['n']} images). Correction fitted on healthy val only: "
                    f"gap = {a:+.3f}·age {b:+.2f}.")  # fmt: skip
    fig.tight_layout()
    P.save(fig, path)


def main(argv: list[str] | None = None) -> dict:
    parser = stage_parser(__doc__)
    parser.add_argument(
        "--model",
        choices=MODELS,
        default=DEFAULT_MODEL,
        help="which age model's predictions to use (ridge = A, finetune = C)",
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    start_run_log(cfg, __file__)
    df = pd.read_csv(
        cfg.artefact("age_predictions", mkdir=False, tag=args.model), dtype={"image_id": str}
    )

    a, b = fit_correction(df[df["split"] == HEALTHY_VAL])
    df = apply_correction(df, a, b)
    summary = summarise(df, a, b)

    df.to_csv(cfg.artefact("gaps", tag=args.model), index=False)
    cfg.artefact("bias_correction", tag=args.model).write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    plot(df, a, b, summary, cfg.artefact("fig_bias_correction", tag=args.model))

    t = summary["healthy_test"]
    log.info(
        "Correction: expected_gap = %.3f*age %+.2f (fit on %d healthy val images)",
        a,
        b,
        summary["n_fit"],
    )
    log.info(
        "healthy_test r(gap, age): before %+.3f -> after %+.3f",
        t["pearson_r_gap_age_before"],
        t["pearson_r_gap_age_after"],
    )
    log.info(
        "healthy_test corrected gap SD %.2f y -> normal range ±%.2f y",
        t["corrected_gap_sd"],
        t["normal_range"][1],
    )
    if not summary["check_passed"]:
        log.error(
            "CHECK FAILED: |r after| = %.3f >= %.2f", abs(t["pearson_r_gap_age_after"]), R_AFTER_MAX
        )
    return summary


if __name__ == "__main__":
    main()

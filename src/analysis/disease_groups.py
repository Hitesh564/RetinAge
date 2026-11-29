"""Stage 6a: does the corrected retinal age gap behave like a marker of biological aging?

Reference = healthy_test. Groups come from the disease_pool: hypertension, diabetes, both, either
alone, and BRSET DR grades 0-4 (groups with n < 20 images are skipped). Per group:

* n images / patients, mean and median corrected gap, difference vs healthy;
* Mann-Whitney U vs healthy, Benjamini-Hochberg corrected across groups;
* OLS ``corrected_gap ~ grp + age + C(sex) + C(dataset)`` with patient-clustered SEs
  (adjusted difference, 95% CI, p, and BH-adjusted p).

Dose-response (BRSET diabetics): mean gap by diabetes-duration band, and
OLS ``corrected_gap ~ dm_years + age`` (clustered SE), reported per 10 years.

These are associations, not causal effects.

Usage::

    python -m src.analysis.disease_groups --config configs/config.yaml
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src import plotting as P
from src.analysis.stats_utils import bh, coef_row, ols_clustered, patient_mean_ci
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

log = get_logger("stage6.disease_groups")

MIN_GROUP_N = 20
DM_YEAR_BANDS = [0, 5, 10, 15, 20, np.inf]
DM_YEAR_LABELS = ["0-5", "5-10", "10-15", "15-20", "20+"]


def group_masks(pool: pd.DataFrame) -> dict[str, pd.Series]:
    htn, dm = pool["htn"] == 1, pool["dm"] == 1
    masks = {
        "Hypertension": htn,
        "Diabetes": dm,
        "Hypertension + diabetes": htn & dm,
        "Hypertension only": htn & ~dm,
        "Diabetes only": dm & ~htn,
    }
    for g in range(5):
        masks[f"DR grade {g}"] = (pool["dataset"] == "brset") & (pool["dr_grade"] == g)
    return masks


def compare_groups(df: pd.DataFrame) -> pd.DataFrame:
    ref = df[df["split"] == HEALTHY_TEST].dropna(subset=["sex"])
    pool = df[df["split"] == DISEASE_POOL].dropna(subset=["sex"])
    ref_mean = float(ref["corrected_gap"].mean())
    rows = []
    for name, mask in group_masks(pool).items():
        grp = pool[mask]
        if len(grp) < MIN_GROUP_N:
            log.info("Skipping %-24s n=%d < %d", name, len(grp), MIN_GROUP_N)
            continue
        both = pd.concat([ref.assign(grp=0), grp.assign(grp=1)], ignore_index=True)
        covars = "age + C(sex)" + (" + C(dataset)" if both["dataset"].nunique() > 1 else "")
        fit = ols_clustered(f"corrected_gap ~ grp + {covars}", both)
        adj = coef_row(fit, "grp")
        mw = stats.mannwhitneyu(grp["corrected_gap"], ref["corrected_gap"], alternative="two-sided")
        ci = patient_mean_ci(grp, "corrected_gap")
        rows.append(
            {
                "group": name,
                "n_images": len(grp),
                "n_patients": grp["patient_uid"].nunique(),
                "age_mean": grp["age"].mean(),
                "mean_gap": grp["corrected_gap"].mean(),
                "mean_gap_ci_low": ci["ci_low"],
                "mean_gap_ci_high": ci["ci_high"],
                "median_gap": grp["corrected_gap"].median(),
                "diff_vs_healthy": grp["corrected_gap"].mean() - ref_mean,
                "mw_p": mw.pvalue,
                "adj_diff": adj["coef"],
                "adj_ci_low": adj["ci_low"],
                "adj_ci_high": adj["ci_high"],
                "adj_p": adj["p"],
            }
        )
    out = pd.DataFrame(rows)
    out["mw_p_bh"] = bh(out["mw_p"])
    out["adj_p_bh"] = bh(out["adj_p"])
    ref_ci = patient_mean_ci(ref, "corrected_gap")
    head = {
        "group": "Healthy test (reference)",
        "n_images": len(ref),
        "n_patients": ref["patient_uid"].nunique(),
        "age_mean": ref["age"].mean(),
        "mean_gap": ref_mean,
        "mean_gap_ci_low": ref_ci["ci_low"],
        "mean_gap_ci_high": ref_ci["ci_high"],
        "median_gap": ref["corrected_gap"].median(),
        "diff_vs_healthy": 0.0,
    }
    return pd.concat([pd.DataFrame([head]), out], ignore_index=True)


def dm_years_dose_response(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    dm = df[(df["split"] == DISEASE_POOL) & (df["dm"] == 1) & df["dm_years"].notna()].copy()
    dm["band"] = pd.cut(dm["dm_years"], DM_YEAR_BANDS, right=False, labels=DM_YEAR_LABELS)
    rows = []
    for band, d in dm.groupby("band", observed=True):
        ci = patient_mean_ci(d, "corrected_gap")
        rows.append({"dm_years_band": str(band), "n_images": len(d), **ci})
    bands = pd.DataFrame(rows)
    fit = ols_clustered("corrected_gap ~ dm_years + age", dm)
    per10 = coef_row(fit, "dm_years", scale=10.0)
    trend = {
        "model": "corrected_gap ~ dm_years + age (patient-clustered SE)",
        "n_images": int(len(dm)),
        "n_patients": int(dm["patient_uid"].nunique()),
        "effect_per_10_years": per10["coef"],
        "ci_low": per10["ci_low"],
        "ci_high": per10["ci_high"],
        "p": per10["p"],
    }
    return bands, trend


def plot_groups(df: pd.DataFrame, table: pd.DataFrame, normal_sd: float, path) -> None:
    P.apply_style()
    ref = df[df["split"] == HEALTHY_TEST]
    pool = df[df["split"] == DISEASE_POOL].dropna(subset=["sex"])
    masks = group_masks(pool)
    names = table["group"].tolist()
    data = [ref["corrected_gap"].to_numpy()] + [
        pool.loc[masks[n], "corrected_gap"].to_numpy() for n in names[1:]
    ]
    fig, ax = plt.subplots(figsize=(max(7, 0.85 * len(names) + 2), 4.6))
    ax.axhspan(-1.96 * normal_sd, 1.96 * normal_sd, color=P.GRID, alpha=0.5, lw=0, zorder=0)
    ax.axhline(0, color=P.AXIS, lw=1, zorder=0)
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                    medianprops={"color": P.INK, "lw": 1.5},
                    whiskerprops={"color": P.MUTED}, capprops={"color": P.MUTED})  # fmt: skip
    for i, box in enumerate(bp["boxes"]):
        box.set(
            facecolor=P.GRID if i == 0 else P.BLUE, alpha=0.9 if i == 0 else 0.55, edgecolor=P.MUTED
        )
    ax.scatter(
        range(1, len(data) + 1),
        [np.mean(d) for d in data],
        marker="D",
        s=24,
        color=P.INK,
        zorder=3,
        label="mean",
    )
    labels = [n.replace(" (reference)", "").replace("Hypertension", "HTN").replace("Diabetes", "DM").replace("diabetes", "DM")
              + f"\nn={len(d)}" for n, d in zip(names, data, strict=True)]  # fmt: skip
    ax.set_xticks(range(1, len(data) + 1), labels, fontsize=8)
    ax.set_ylabel("Corrected retinal age gap (years)")
    ax.set_title("Corrected retinal age gap by clinical group", loc="left")
    ax.legend(loc="upper left")
    P.footnote(fig, "Boxes: IQR, whiskers 1.5·IQR, outliers hidden. Grey band: healthy-test normal range (±1.96 SD). "
                    "Disease groups from the disease pool; DR grades are BRSET only.")  # fmt: skip
    fig.tight_layout()
    P.save(fig, path)


def plot_dm_years(bands: pd.DataFrame, trend: dict, ref_ci: dict, path) -> None:
    P.apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    x = np.arange(len(bands))
    ax.axhspan(ref_ci["ci_low"], ref_ci["ci_high"], color=P.GRID, alpha=0.7, lw=0, zorder=0)
    ax.text(
        x[-1] + 0.3,
        ref_ci["ci_high"],
        "healthy test mean (95% CI)",
        ha="right",
        va="bottom",
        fontsize=8,
        color=P.INK_2,
    )
    ax.errorbar(x, bands["mean"], yerr=[bands["mean"] - bands["ci_low"], bands["ci_high"] - bands["mean"]],
                color=P.BLUE, lw=2, marker="o", ms=7, capsize=3, mec=P.SURFACE, mew=1.5)  # fmt: skip
    ax.set_xticks(
        x, [f"{b}\nn={n}" for b, n in zip(bands["dm_years_band"], bands["n_images"], strict=True)]
    )
    ax.set_xlabel("Years since diabetes diagnosis (BRSET)")
    ax.set_ylabel("Corrected retinal age gap (years)")
    ax.set_title("Gap vs diabetes duration", loc="left")
    P.footnote(fig, f"OLS gap ~ diabetes years + age (patient-clustered SE): {trend['effect_per_10_years']:+.2f} y per 10 years "
                    f"[{trend['ci_low']:+.2f}, {trend['ci_high']:+.2f}], p = {trend['p']:.2g}.")  # fmt: skip
    fig.tight_layout()
    P.save(fig, path)


def main(argv: list[str] | None = None) -> pd.DataFrame:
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
    df = pd.read_csv(cfg.artefact("gaps", mkdir=False, tag=args.model), dtype={"image_id": str})
    bias = json.loads(
        cfg.artefact("bias_correction", mkdir=False, tag=args.model).read_text(encoding="utf-8")
    )

    table = compare_groups(df)
    table.to_csv(cfg.artefact("gap_by_group", tag=args.model), index=False)
    plot_groups(
        df,
        table,
        bias["healthy_test"]["corrected_gap_sd"],
        cfg.artefact("fig_gap_by_group", tag=args.model),
    )

    bands, trend = dm_years_dose_response(df)
    bands.to_csv(cfg.artefact("gap_vs_dm_years", tag=args.model), index=False)
    cfg.artefact("gap_vs_dm_years_trend", tag=args.model).write_text(
        json.dumps(trend, indent=2), encoding="utf-8"
    )
    ref_ci = patient_mean_ci(df[df["split"] == HEALTHY_TEST], "corrected_gap")
    plot_dm_years(bands, trend, ref_ci, cfg.artefact("fig_gap_vs_dm_years", tag=args.model))

    with pd.option_context("display.width", 160, "display.float_format", "{:.3g}".format):
        print("\n" + table[["group", "n_images", "n_patients", "mean_gap", "diff_vs_healthy",
                            "adj_diff", "adj_ci_low", "adj_ci_high", "adj_p_bh", "mw_p_bh"]].to_string(index=False))  # fmt: skip
    log.info("Diabetes duration: %+.2f y per 10 years [%+.2f, %+.2f], p=%.2g (n=%d images)",
             trend["effect_per_10_years"], trend["ci_low"], trend["ci_high"], trend["p"], trend["n_images"])  # fmt: skip
    return table


if __name__ == "__main__":
    main()

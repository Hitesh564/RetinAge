"""Export the pipeline's real, aggregate results for the website (web/data/results.json).

Only aggregate numbers are exported (no per-patient rows, no images: BRSET's licence forbids
sharing them). Anything a stage has not produced yet is written as ``null`` and the website shows it
as "computing", so the site can never display a number the pipeline did not compute.

Usage::

    python -m src.report.export_web_data --config configs/config.yaml
"""

from __future__ import annotations

import json
import time

import pandas as pd

from src.common import PROJECT_ROOT, Config, get_logger, load_config, stage_parser, start_run_log

log = get_logger("export_web_data")
OUT = PROJECT_ROOT / "web" / "data" / "results.json"


def _json(cfg: Config, key: str):
    p = cfg.artefact(key, mkdir=False)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _csv(cfg: Config, key: str):
    p = cfg.artefact(key, mkdir=False)
    return pd.read_csv(p) if p.exists() else None


def _r(x, nd=2):
    return None if x is None or pd.isna(x) else round(float(x), nd)


def build(cfg: Config) -> dict:
    out: dict = {"generated": time.strftime("%Y-%m-%d %H:%M"), "dataset": None, "splits": None,
                 "age_model": None, "bias": None, "groups": None, "dm_years": None,
                 "automorph": None, "explain": None, "regions": None, "deletion": None}  # fmt: skip

    ms = _csv(cfg, "master_summary")
    if ms is not None:
        ms = ms.set_index(ms.columns[0])
        out["dataset"] = {
            name: {
                k: int(ms.loc[name, k])
                for k in ("images", "patients", "quality_ok", "healthy_images", "healthy_patients")
            }
            for name in ms.index
        }
    ss = _csv(cfg, "split_summary")
    if ss is not None:
        g = ss.groupby("split").agg(images=("images", "sum"), patients=("patients", "sum"))
        out["splits"] = {
            s: {"images": int(r.images), "patients": int(r.patients)} for s, r in g.iterrows()
        }

    m = _json(cfg, "age_metrics")
    if m:
        t = m["splits"].get("healthy_test", {})
        out["age_model"] = {
            "test_mae": _r(t.get("mae")), "test_r2": _r(t.get("r2"), 3), "test_n": t.get("n"),
            "test_pearson_r": _r(t.get("pearson_r"), 3), "train_oof_mae": _r(m["splits"].get("healthy_train_oof", {}).get("mae")),
            "best_alpha": m.get("best_alpha"), "features": m.get("n_features"),
        }  # fmt: skip
    b = _json(cfg, "bias_correction")
    if b:
        t = b["healthy_test"]
        out["bias"] = {"r_before": _r(t["pearson_r_gap_age_before"], 3), "r_after": _r(t["pearson_r_gap_age_after"], 3),
                       "gap_sd": _r(t["corrected_gap_sd"]), "normal_range": [_r(v) for v in t["normal_range"]]}  # fmt: skip
    gg = _csv(cfg, "gap_by_group")
    if gg is not None:
        out["groups"] = [
            {"group": r.group, "n_images": int(r.n_images), "n_patients": int(r.n_patients), "mean_gap": _r(r.mean_gap),
             "ci": [_r(r.mean_gap_ci_low), _r(r.mean_gap_ci_high)],
             "adj_diff": _r(getattr(r, "adj_diff", None)), "adj_ci": [_r(getattr(r, "adj_ci_low", None)), _r(getattr(r, "adj_ci_high", None))],
             "adj_p_bh": None if pd.isna(getattr(r, "adj_p_bh", float("nan"))) else float(r.adj_p_bh)}
            for r in gg.itertuples()
        ]  # fmt: skip
    dm = _json(cfg, "gap_vs_dm_years_trend")
    if dm:
        out["dm_years"] = {
            k: _r(dm[k], 3) if isinstance(dm[k], float) else dm[k]
            for k in ("effect_per_10_years", "ci_low", "ci_high", "n_images")
        }
        out["dm_years"]["p"] = float(f"{dm['p']:.2g}")  # p-values keep significant figures

    runs = cfg.artefact("automorph_dir", mkdir=False) / "runs"
    timings = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(runs.glob("*/timing.json"))
               if p.parent.name.startswith("batch_") or p.parent.name == "pilot"] if runs.exists() else []  # fmt: skip
    if timings:
        out["automorph"] = {"batches_done": len(timings), "images_with_features": sum(t.get("feature_rows", 0) for t in timings),
                            "failed": sum(t.get("failed", 0) for t in timings)}  # fmt: skip
    lin = _csv(cfg, "gap_linear_coefficients")
    if lin is not None:
        core = lin[lin.feature_set == "core"]
        out["explain"] = {"linear": [{"biomarker": r.label, "coef": _r(r.coef_years_per_sd, 3),
                                      "ci": [_r(r.ci_low, 3), _r(r.ci_high, 3)], "p_bh": float(r.p_bh)}
                                     for r in core.itertuples()]}  # fmt: skip
        summ = _json(cfg, "gap_linear_summary")
        if summ:
            out["explain"]["cv_r2"] = _r(summ["fits"].get("core", {}).get("cv_r2"), 3)
    xgb = _json(cfg, "gap_xgb_summary")
    if xgb and out.get("explain") is not None and "core" in xgb:
        c = xgb["core"]
        shap_rank = sorted(c.get("shap_mean_abs_years", {}).items(), key=lambda kv: -kv[1])
        out["explain"]["xgb"] = {
            "cv_r2": _r(c["xgb_cv_r2"], 3), "linear_cv_r2": _r(c["linear_cv_r2"], 3), "chosen": c["chosen"],
            "agreement_rho": _r(xgb.get("agreement_spearman_linear_t_vs_shap", {}).get("rho"), 2),
            "shap": [{"feature": k, "mean_abs": _r(v, 3)} for k, v in shap_rank[:8]],
        }  # fmt: skip
    reg = _csv(cfg, "region_enrichment")
    if reg is not None:
        out["regions"] = [{"region": r.region, "n_images": int(r.n_images), "enrichment": _r(r.median_enrichment, 2),
                           "high_gap": _r(r.median_high_gap, 2), "low_gap": _r(r.median_low_gap, 2)}
                          for r in reg.itertuples()]  # fmt: skip
    d = _json(cfg, "deletion_summary")
    if d:
        out["deletion"] = {
            k: d[k]
            for k in (
                "n_images",
                "auc_important_mean",
                "auc_random_mean",
                "pct_images_important_gt_random",
            )
        }
    return out


def main(argv: list[str] | None = None) -> dict:
    args = stage_parser(__doc__).parse_args(argv)
    cfg = load_config(args.config)
    start_run_log(cfg, __file__)
    data = build(cfg)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=2), encoding="utf-8")
    ready = [k for k, v in data.items() if v is not None and k != "generated"]
    log.info("Wrote %s (sections with real data: %s)", OUT, ready)
    return data


if __name__ == "__main__":
    main()

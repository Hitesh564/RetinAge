"""Stage 6b: is the age model equally good across sex, dataset/country, camera and age band?

On healthy_test: MAE of retinal age and mean corrected gap (95% CI over patients) per subgroup
(n >= 10 images). A subgroup whose mean corrected gap is far from 0 is systematically aged up or
down by the model, which would bias any comparison involving that subgroup.

Usage::

    python -m src.analysis.fairness --config configs/config.yaml
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.stats_utils import patient_mean_ci
from src.common import (
    DEFAULT_MODEL,
    HEALTHY_TEST,
    MODELS,
    get_logger,
    load_config,
    stage_parser,
    start_run_log,
)

log = get_logger("stage6.fairness")

MIN_N = 10
COUNTRY = {"brset": "Brazil (BRSET)", "odir": "China (ODIR)"}


def fairness_table(df: pd.DataFrame, age_bins) -> pd.DataFrame:
    test = df[df["split"] == HEALTHY_TEST].copy()
    test["age_band"] = pd.cut(test["age"], bins=age_bins, right=False).astype(str)
    test["country"] = test["dataset"].map(COUNTRY)
    rows = []
    for var in ("sex", "country", "camera", "age_band"):
        for level, d in test.groupby(var):
            if len(d) < MIN_N:
                continue
            ci = patient_mean_ci(d, "corrected_gap")
            rows.append(
                {
                    "variable": var,
                    "level": level,
                    "n_images": len(d),
                    "n_patients": ci["n_patients"],
                    "mae": float(np.abs(d["pred_age"] - d["age"]).mean()),
                    "mean_corrected_gap": ci["mean"],
                    "gap_ci_low": ci["ci_low"],
                    "gap_ci_high": ci["ci_high"],
                }
            )
    return pd.DataFrame(rows)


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
    table = fairness_table(df, cfg["splits"]["age_bins"])
    table.to_csv(cfg.artefact("fairness", tag=args.model), index=False)
    with pd.option_context("display.width", 140, "display.float_format", "{:.2f}".format):
        print("\n" + table.to_string(index=False))
    return table


if __name__ == "__main__":
    main()

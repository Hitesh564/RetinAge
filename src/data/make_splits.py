"""Stage 2: patient-level splits.

* Every usable (quality_ok) image starts in ``disease_pool``; unusable images are ``excluded_quality``.
* Healthy patients are split 70 / 15 / 15 into ``healthy_train`` / ``healthy_val`` / ``healthy_test``,
  stratified by dataset x age band (strata with too few patients are merged into a neighbouring age
  band of the same dataset). The split is done on patients, never on images.
* The ``split`` column is written back into ``outputs/tables/master_table.csv``, and an aggregate
  summary (images / patients / mean age per split x dataset) to ``outputs/tables/split_summary.csv``.

Usage::

    python -m src.data.make_splits --config configs/config.yaml
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.common import (
    DISEASE_POOL,
    EXCLUDED_QUALITY,
    HEALTHY_TEST,
    HEALTHY_TRAIN,
    HEALTHY_VAL,
    SPLITS,
    Config,
    get_logger,
    load_config,
    stage_parser,
    start_run_log,
)

log = get_logger("stage2.splits")


def healthy_patient_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per healthy patient: mean age and dataset."""
    healthy = df[df["healthy"]]
    pt = healthy.groupby("patient_uid").agg(age=("age", "mean"), dataset=("dataset", "first"))
    if healthy.groupby("patient_uid")["dataset"].nunique().gt(1).any():
        raise ValueError("A patient_uid spans two datasets; patient_uid must be dataset-prefixed")
    return pt


def make_strata(pt: pd.DataFrame, age_bins: list[float], min_patients: int) -> pd.Series:
    """Stratum label 'dataset|band' per patient, merging small strata into an adjacent age band.

    Within each dataset, the smallest stratum below ``min_patients`` is merged into its smaller
    neighbouring band, repeatedly, until every stratum is large enough (or one band is left).
    """
    band = pd.cut(pt["age"], bins=age_bins, right=False, labels=False)
    if band.isna().any():
        raise ValueError(f"Ages outside the age_bins {age_bins}: {pt.loc[band.isna(), 'age'].tolist()}")
    band = band.astype(int)
    labels = pd.Series(index=pt.index, dtype=object)

    for dataset, idx in pt.groupby("dataset").groups.items():
        # groups: ordered list of lists of band ids, merged left to right
        groups = [[b] for b in sorted(band.loc[idx].unique())]

        def size(g: list[int], idx=idx) -> int:
            return int(band.loc[idx].isin(g).sum())

        while len(groups) > 1:
            small = [i for i, g in enumerate(groups) if size(g) < min_patients]
            if not small:
                break
            i = min(small, key=lambda k: size(groups[k]))
            neighbours = [j for j in (i - 1, i + 1) if 0 <= j < len(groups)]
            j = min(neighbours, key=lambda k: size(groups[k]))
            lo, hi = sorted((i, j))
            groups[lo : hi + 1] = [groups[lo] + groups[hi]]
            log.info("Merged small age-band stratum in %s -> bands %s", dataset, groups[lo])

        for g in groups:
            members = band.loc[idx][band.loc[idx].isin(g)].index
            labels.loc[members] = f"{dataset}|{'+'.join(map(str, g))}"
    return labels


def split_patients(
    pt: pd.DataFrame, strata: pd.Series, train: float, val: float, test: float, seed: int
) -> pd.Series:
    """Map patient_uid -> healthy_train / healthy_val / healthy_test."""
    if abs(train + val + test - 1.0) > 1e-9:
        raise ValueError(f"train + val + test must be 1, got {train + val + test}")
    ids = pt.index.to_numpy()
    tr, rest = train_test_split(
        ids, test_size=val + test, stratify=strata.loc[ids], random_state=seed
    )
    va, te = train_test_split(
        rest, test_size=test / (val + test), stratify=strata.loc[rest], random_state=seed
    )
    out = pd.Series(HEALTHY_TRAIN, index=pt.index, name="split")
    out.loc[va] = HEALTHY_VAL
    out.loc[te] = HEALTHY_TEST
    return out


def assign_splits(df: pd.DataFrame, cfg_splits: dict) -> pd.DataFrame:
    df = df.drop(columns=["split"], errors="ignore").copy()
    df["split"] = DISEASE_POOL
    df.loc[~df["quality_ok"], "split"] = EXCLUDED_QUALITY

    pt = healthy_patient_table(df)
    strata = make_strata(pt, cfg_splits["age_bins"], cfg_splits.get("min_stratum_patients", 10))
    patient_split = split_patients(
        pt, strata, cfg_splits["train"], cfg_splits["val"], cfg_splits["test"], cfg_splits["seed"]
    )
    # Healthy images are quality_ok by definition; a healthy patient's unusable images stay excluded.
    mask = df["healthy"]
    df.loc[mask, "split"] = df.loc[mask, "patient_uid"].map(patient_split)
    return df


def check_no_leakage(df: pd.DataFrame) -> None:
    """Among usable images, each patient must be in exactly one split."""
    usable = df[df["split"] != EXCLUDED_QUALITY]
    n_splits = usable.groupby("patient_uid")["split"].nunique()
    leaked = n_splits[n_splits > 1]
    if len(leaked):
        raise AssertionError(f"{len(leaked)} patients appear in more than one split, e.g. {leaked.index[:3].tolist()}")
    unknown = set(df["split"]) - set(SPLITS)
    if unknown:
        raise AssertionError(f"Unknown split labels: {unknown}")


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (split, dataset), d in df.groupby(["split", "dataset"]):
        rows.append(
            {
                "split": split,
                "dataset": dataset,
                "images": len(d),
                "patients": d["patient_uid"].nunique(),
                "age_mean": round(float(d["age"].mean()), 1),
                "age_sd": round(float(d["age"].std()), 1),
                "pct_female": round(100 * float((d["sex"] == "F").mean()), 1),
            }
        )
    out = pd.DataFrame(rows)
    out["split"] = pd.Categorical(out["split"], categories=SPLITS, ordered=True)
    return out.sort_values(["split", "dataset"]).reset_index(drop=True)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    args = stage_parser(__doc__).parse_args(argv)
    cfg: Config = load_config(args.config)
    start_run_log(cfg, __file__)

    path = cfg.artefact("master_table")
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run src.data.build_master_table first")
    df = pd.read_csv(path, keep_default_na=True)

    df = assign_splits(df, cfg["splits"])
    check_no_leakage(df)
    df.to_csv(path, index=False)

    summary = summarise(df)
    summary.to_csv(cfg.artefact("split_summary"), index=False)
    log.info("Wrote split column to %s; leakage check passed", path)
    print("\n" + summary.to_string(index=False))
    return df


if __name__ == "__main__":
    main()

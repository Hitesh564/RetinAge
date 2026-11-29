import numpy as np
import pandas as pd
import pytest

from src.common import (
    DISEASE_POOL,
    EXCLUDED_QUALITY,
    HEALTHY_TEST,
    HEALTHY_TRAIN,
    HEALTHY_VAL,
    load_config,
)
from src.data import make_splits as s

CFG_SPLITS = {"seed": 42, "train": 0.7, "val": 0.15, "test": 0.15, "age_bins": [0, 30, 50, 70, 120]}


def _synthetic(n_patients: int = 400, seed: int = 0) -> pd.DataFrame:
    """Two images per patient; ~half healthy; a few unusable images."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_patients):
        ds = "odir" if p % 2 else "brset"
        age = float(rng.integers(20, 90))
        healthy_patient = p % 3 != 0
        for eye in ("left", "right"):
            q = rng.random() > 0.05
            rows.append(
                {
                    "image_id": f"{p}_{eye}",
                    "patient_uid": f"{ds}_{p}",
                    "dataset": ds,
                    "age": age,
                    "sex": "F" if p % 4 else "M",
                    "quality_ok": q,
                    "healthy": q and healthy_patient,
                }
            )
    return pd.DataFrame(rows)


def test_split_proportions_and_no_leakage():
    df = s.assign_splits(_synthetic(), CFG_SPLITS)
    s.check_no_leakage(df)
    pt = df[df.healthy].groupby("patient_uid")["split"].first().value_counts(normalize=True)
    assert pt[HEALTHY_TRAIN] == pytest.approx(0.70, abs=0.02)
    assert pt[HEALTHY_VAL] == pytest.approx(0.15, abs=0.02)
    assert pt[HEALTHY_TEST] == pytest.approx(0.15, abs=0.02)
    # unusable images are never in a healthy split; non-healthy usable images are disease_pool
    assert (df.loc[~df.quality_ok, "split"] == EXCLUDED_QUALITY).all()
    assert (df.loc[df.quality_ok & ~df.healthy, "split"] == DISEASE_POOL).all()


def test_split_is_deterministic_and_rerunnable():
    a = s.assign_splits(_synthetic(), CFG_SPLITS)
    b = s.assign_splits(a, CFG_SPLITS)  # re-run on a table that already has a split column
    pd.testing.assert_series_equal(a["split"], b["split"])


def test_leakage_check_catches_a_split_patient():
    df = s.assign_splits(_synthetic(), CFG_SPLITS)
    train = df[df.split == HEALTHY_TRAIN]
    uid = train.patient_uid.value_counts().loc[lambda c: c >= 2].index[0]  # two usable images
    df.loc[df.index[df.patient_uid == uid][0], "split"] = HEALTHY_TEST
    with pytest.raises(AssertionError):
        s.check_no_leakage(df)


def test_small_strata_are_merged_into_neighbour():
    pt = pd.DataFrame(
        {
            "age": [25] * 3 + [40] * 20 + [60] * 20 + [75] * 4,
            "dataset": ["brset"] * 47,
        },
        index=[f"p{i}" for i in range(47)],
    )
    strata = s.make_strata(pt, CFG_SPLITS["age_bins"], min_patients=10)
    assert strata.value_counts().min() >= 10
    assert strata.loc["p0"] == strata.loc["p3"]  # <30 merged with 30-50
    assert strata.loc["p46"] == strata.loc["p43"]  # 70+ merged with 50-70


def test_real_master_table_splits():
    cfg = load_config()
    path = cfg.artefact("master_table", mkdir=False)
    if not path.exists():
        pytest.skip("master table not built on this machine")
    df = pd.read_csv(path)
    if "split" not in df:
        pytest.skip("run src.data.make_splits first")
    s.check_no_leakage(df)
    healthy = df[df.split.str.startswith("healthy_")]
    assert healthy.healthy.all() and healthy.quality_ok.all()
    assert set(healthy.dataset) == {"odir", "brset"}
    for split in (HEALTHY_VAL, HEALTHY_TEST):
        assert set(df.loc[df.split == split, "dataset"]) == {"odir", "brset"}

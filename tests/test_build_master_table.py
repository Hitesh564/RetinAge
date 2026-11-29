import numpy as np
import pandas as pd
import pytest

from src.common import load_config
from src.data import build_master_table as m

# --------------------------------------------------------------------------- parsing rules


def test_odir_keywords_split_on_both_commas():
    assert m.split_odir_keywords("lens dust，normal fundus") == ["lens dust", "normal fundus"]
    assert m.split_odir_keywords("Cataract, Drusen ") == ["cataract", "drusen"]
    assert m.split_odir_keywords(np.nan) == []


@pytest.mark.parametrize(
    "kw, quality_ok, finding",
    [
        ("normal fundus", True, False),
        ("lens dust，normal fundus", False, False),
        ("low image quality", False, False),
        ("moderate non proliferative retinopathy", True, True),
        ("glaucoma，lens dust", False, True),
    ],
)
def test_odir_quality_and_finding(kw, quality_ok, finding):
    kws = m.split_odir_keywords(kw)
    assert m.odir_quality_ok(kws) is quality_ok
    assert m.odir_has_finding(kws) is finding


def test_comma_decimal_and_bad_values():
    out = m.parse_comma_decimal(pd.Series(["0,5", "12", "1O", "Não", None]))
    assert out.iloc[0] == 0.5 and out.iloc[1] == 12.0
    assert out.iloc[2:].isna().all()


def test_brset_hypertension_english_and_portuguese():
    s = pd.Series(
        ["hypertension", "diabetes, hypertension , asthma", "SAH", "0", None, "dyslipidemia"]
    )
    assert m.brset_htn(s).tolist() == [True, True, True, False, False, False]


def test_brset_comorbidity_recorded():
    s = pd.Series(["", "0", None, " 0 ", "hypothyroidism"])
    assert m.brset_comorbidity_recorded(s).tolist() == [False, False, False, False, True]


def test_yes_no_case_insensitive():
    assert m.yes_no(pd.Series(["yes", "No", "YES", None])).tolist()[:3] == [1.0, 0.0, 1.0]


# --------------------------------------------------------------------------- patient rule


def test_patient_rule_uses_only_usable_images():
    df = pd.DataFrame(
        {
            "patient_uid": ["a", "a", "b", "b", "c"],
            "quality_ok": [True, True, True, False, True],
            "healthy_image": [True, False, True, False, True],
        }
    )
    out = m.apply_patient_rule(df)
    # a: one usable eye is diseased -> both eyes unhealthy
    # b: the diseased eye is unusable -> the usable eye stays healthy, the unusable one never is
    assert out["healthy"].tolist() == [False, False, True, False, True]


def test_age_filter_bounds():
    df = pd.DataFrame({"age": [0, 1, 50, 99, 100, None]})
    assert m.apply_age_filter(df, 1, 99)["age"].tolist() == [1, 50, 99]


# --------------------------------------------------------------------------- real data regression


@pytest.fixture(scope="module")
def master():
    cfg = load_config()
    if not cfg.data_path(cfg["brset"]["labels"]).exists():
        pytest.skip("data not present on this machine")
    return m.build_master_table(cfg)


def test_brset_counts_match_spec(master):
    """Spec section 4 sanity numbers (BRSET v1.0.2; aged/quality are one lower than the spec)."""
    b = master[master.dataset == "brset"]
    assert len(b) == 10_820
    assert b.patient_uid.nunique() == 5_649
    assert int(b.quality_ok.sum()) == 9_857
    assert int((b.htn == 1).sum()) == 3_320
    assert int((b.dm == 1).sum()) == 2_579
    assert int(b.healthy.sum()) == 2_318


def test_schema_and_invariants(master):
    assert list(master.columns) == m.COLUMNS
    assert not master.duplicated(["dataset", "image_id"]).any()
    assert master.patient_uid.str.match(r"^(odir|brset)_").all()
    assert master.age.between(1, 99).all()
    assert set(master.sex.dropna()) <= {"M", "F"}
    assert not master.loc[master.healthy, "quality_ok"].eq(False).any()
    # healthy patients have no disease label on any image
    healthy = master[master.healthy]
    assert (healthy.htn == 0).all() and (healthy.dm == 0).all()

"""Stages 8-9 on synthetic data: fake AutoMorph output with one planted biomarker effect.

Artery width is made to shrink with the "biological age" excess (bio age - age) that the age model
also sees, so it must come out as the clear (negative) association with the corrected gap; the
other biomarkers are noise. Everything runs in a temp folder.
"""

import json

import numpy as np
import pandas as pd
import pytest

from src.age_model import fit_ridge
from src.explain import gap_linear, gap_xgb_shap
from src.gap import bias_correction
from src.vessels import import_automorph, normative_z
from src.vessels.import_automorph import BIOMARKERS
from tests.test_stages_4_to_6 import _synthetic_project


def _fake_automorph(cfg, seed=0):
    rng = np.random.default_rng(seed)
    table = pd.read_csv(cfg.artefact("master_table", mkdir=False))
    table = table[table.split != "healthy_val"]
    excess = 4.0 * table.htn + 3.0 * table.dm  # same planted excess as the age-model data
    feats = {b: rng.normal(1.0, 0.1, len(table)) for b in BIOMARKERS}
    feats["CDR_vertical"] = rng.uniform(0.2, 0.7, len(table))
    feats["Artery_Average_width"] = (
        10 - 0.03 * table.age.to_numpy() - 0.25 * excess.to_numpy() + rng.normal(0, 0.3, len(table))
    )
    df = pd.DataFrame({"Name": table.image_id + ".png", **feats})
    df.loc[df.sample(frac=0.2, random_state=0).index, "CRAE_Knudtson_zone_b"] = (
        np.nan
    )  # written as an empty cell, like AutoMorph
    step = -(-len(df) // 3)
    for i in range(3):
        d = cfg.artefact("automorph_dir") / "runs" / f"batch_{i:03d}" / "Results" / "M3"
        d.mkdir(parents=True)
        df.iloc[i * step : (i + 1) * step].to_csv(d / "Macular_Features.csv", index=False)
        (d.parent.parent / "DONE").write_text("test")  # importer reads finished batches only


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    cfg_path, cfg = _synthetic_project(tmp_path_factory.mktemp("rag89"))
    argv = ["--config", str(cfg_path)]
    fit_ridge.main(argv)
    bias_correction.main(argv)
    _fake_automorph(cfg)
    out = {"cfg": cfg, "bio": import_automorph.main(argv), "z": normative_z.main(argv)}
    out["linear"] = gap_linear.main(argv)
    out["xgb"] = gap_xgb_shap.main(argv)
    return out


def test_import_cleans_and_flags_disc(results):
    bio = results["bio"]
    assert set(BIOMARKERS) <= set(bio.columns)
    assert 0.75 < bio.disc_found.mean() < 0.85
    assert not bio.image_id.str.endswith(".png").any()


def test_normative_z_is_standardised_in_healthy_train(results):
    z = results["z"]
    train = z[z.split == "healthy_train"]
    assert abs(train["z_Artery_Average_width"].mean()) < 0.05
    assert 0.9 < train["z_Artery_Average_width"].std() < 1.1
    assert results["cfg"].artefact("normative_models", mkdir=False).exists()


def test_linear_finds_the_planted_biomarker(results):
    cfg = results["cfg"]
    c = pd.read_csv(cfg.artefact("gap_linear_coefficients", mkdir=False))
    core = c[c.feature_set == "core"].set_index("biomarker")
    planted = core.loc["z_Artery_Average_width"]
    assert planted.coef_years_per_sd < 0 and planted.p_bh < 1e-3
    others = core.drop(index="z_Artery_Average_width")
    assert (others.p_bh > 0.01).mean() >= 0.75  # noise biomarkers mostly not significant
    for key in ("fig_linear_coefficients", "fig_biomarker_z_by_group"):
        assert cfg.artefact(key, mkdir=False).stat().st_size > 10_000


def test_xgb_shap_outputs_and_agreement(results):
    cfg, x = results["cfg"], results["xgb"]
    assert x["core"]["chosen"] in ("linear", "xgboost")
    assert x["agreement_spearman_linear_t_vs_shap"]["n_features"] == 8
    for key in ("fig_shap_beeswarm", "fig_shap_bar", "fig_shap_dependence", "fig_shap_waterfalls"):
        assert cfg.artefact(key, mkdir=False).exists(), key
    assert "xgb_biomarkers_to_age_cv_mae" in x["age_baseline"]
    assert json.loads(cfg.artefact("gap_xgb_summary", mkdir=False).read_text())["model"] == "ridge"


def test_report_card(results):
    from src.report import report_card as rc

    cfg = results["cfg"]
    src = rc.ReportSources(cfg)
    z = results["z"]
    image_id = z[(z.split == "disease_pool") & (z.htn == 1)].image_id.iloc[0]
    rep = rc.make_report(image_id, src)
    assert rep["automorph"] and len(rep["top_contributors"]) == 3
    assert rep["retinal_age"] == pytest.approx(rep["chronological_age"] + rep["corrected_gap"])
    assert "not a diagnosis" in rep["disclaimer"]
    out = cfg.artefact("report_cards_dir") / f"{image_id}.png"
    rc.plot_report(rep, cfg, out)
    assert out.stat().st_size > 10_000

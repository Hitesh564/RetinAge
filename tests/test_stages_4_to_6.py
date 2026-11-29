"""Stages 4-6 end to end on synthetic data with a planted effect.

Embeddings encode a "biological age" = age + 4 y if hypertensive + 3 y if diabetic (+ noise). The
chain ridge -> bias correction -> group comparison must recover a clearly positive hypertension
effect, no meaningful effect where nothing was planted, and a flat corrected gap vs age.
Everything is written to a temp folder, never to the real outputs/.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.age_model import embeddings_io as io
from src.age_model import fit_ridge, torch_age_model
from src.age_model import retfound as rf
from src.analysis import disease_groups, fairness
from src.common import load_config
from src.data.make_splits import assign_splits
from src.gap import bias_correction

HTN_EFFECT, DM_EFFECT = 4.0, 3.0


def _synthetic_project(tmp_path: Path, n_patients: int = 1200, dim: int = 48, seed: int = 0):
    rng = np.random.default_rng(seed)
    rows, embs = [], []
    direction = rng.normal(size=dim)
    direction /= np.linalg.norm(direction)
    for p in range(n_patients):
        ds = "brset" if p % 2 else "odir"
        age = float(rng.uniform(20, 85))
        sex = rng.choice(["M", "F"])
        healthy = p % 2 == 0 or p % 5 == 0
        htn = 0 if healthy else int(rng.random() < 0.55)
        dm = 0 if healthy else int(rng.random() < 0.45 or not htn)
        dm_years = float(rng.uniform(0, 25)) if dm and ds == "brset" else np.nan
        dr = float(rng.integers(0, 3)) if ds == "brset" else np.nan
        bio = age + HTN_EFFECT * htn + DM_EFFECT * dm + rng.normal(0, 2)
        for eye in ("left", "right"):
            embs.append(direction * (bio - 50) / 10 + rng.normal(0, 0.35, dim))
            rows.append(
                {
                    "image_id": f"{p}_{eye}",
                    "image_path": f"x/{p}_{eye}.jpg",
                    "patient_uid": f"{ds}_{p}",
                    "dataset": ds,
                    "camera": "cam_a" if ds == "brset" else "odir_mixed",
                    "eye": eye,
                    "age": age,
                    "sex": sex,
                    "quality_ok": True,
                    "htn": htn,
                    "dm": dm,
                    "dm_years": dm_years,
                    "dr_grade": dr,
                    "healthy": bool(healthy),
                }  # fmt: skip
            )
    table = pd.DataFrame(rows)
    table = assign_splits(
        table,
        {"seed": 42, "train": 0.7, "val": 0.15, "test": 0.15, "age_bins": [0, 30, 50, 70, 120]},
    )

    cfg_path = tmp_path / "cfg.yaml"
    base = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"
    cfg_path.write_text(
        f"inherit: {base.as_posix()}\ndata_root: {tmp_path.as_posix()}\n"
        f"output_root: {(tmp_path / 'out').as_posix()}\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    table.to_csv(cfg.artefact("master_table"), index=False)
    emb = np.asarray(embs, dtype=np.float32)
    out = cfg.artefact("embeddings_dir")
    for k in range(0, len(table), 1000):
        sl = slice(k, k + 1000)
        io.save_part(
            io.part_path(out, k // 1000),
            table.image_id[sl],
            table.dataset[sl],
            emb[sl],
            np.ones(len(emb[sl]), bool),
        )
    return cfg_path, cfg


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rag")
    cfg_path, cfg = _synthetic_project(tmp)
    argv = ["--config", str(cfg_path)]
    return {
        "cfg": cfg,
        "ridge": fit_ridge.main(argv),
        "bias": bias_correction.main(argv),
        "groups": disease_groups.main(argv),
        "fair": fairness.main(argv),
    }


def test_stage4_outputs_and_oof(results):
    cfg, r = results["cfg"], results["ridge"]
    preds = pd.read_csv(cfg.artefact("age_predictions", mkdir=False))
    assert set(preds.pred_source) == {"oof", "model"}
    assert (preds.loc[preds.split == "healthy_train", "pred_source"] == "oof").all()
    assert (
        r["splits"]["healthy_test"]["mae"] < 4.5
    )  # noise SD is 2 y on bio age plus embedding noise
    assert r["best_alpha"] in cfg["ridge"]["alphas"]
    assert cfg.artefact("ridge_model", mkdir=False).exists()
    assert cfg.artefact("test_subgroup_metrics", mkdir=False).exists()


def test_stage5_correction_removes_age_dependence(results):
    b = results["bias"]["healthy_test"]
    assert abs(b["pearson_r_gap_age_after"]) < 0.1
    assert abs(b["pearson_r_gap_age_after"]) <= abs(b["pearson_r_gap_age_before"]) + 0.02
    assert results["cfg"].artefact("fig_bias_correction", mkdir=False).stat().st_size > 10_000


def test_stage6_recovers_planted_effects(results):
    t = results["groups"].set_index("group")
    htn_only = t.loc["Hypertension only"]
    assert htn_only["adj_ci_low"] > 1.0  # planted +4 y
    assert htn_only["adj_p_bh"] < 1e-3
    assert t.loc["Hypertension + diabetes", "adj_diff"] > t.loc["Hypertension only", "adj_diff"]
    # no planted DR effect: DR grade groups straddle the same level
    dr = t.filter(like="DR grade", axis=0)["adj_diff"]
    assert dr.max() - dr.min() < 2.0
    trend = json.loads(results["cfg"].artefact("gap_vs_dm_years_trend", mkdir=False).read_text())
    assert (
        trend["ci_low"] < 0 < trend["ci_high"] or abs(trend["effect_per_10_years"]) < 1.0
    )  # nothing planted


def test_stage6_fairness_table(results):
    f = results["fair"]
    assert {"sex", "country", "age_band"} <= set(f.variable)
    assert (f.n_images >= 10).all()


# --------------------------------------------------------------------------- folded torch model


def test_folded_model_equals_pipeline():
    torch.manual_seed(0)
    feature = rf.RetfoundFeature(rf.build_encoder(None, arch="vit_tiny_patch16_224")).eval()
    x = torch.randn(12, 3, 224, 224)
    with torch.no_grad():
        feats = feature(x).numpy()
    y = np.random.default_rng(0).uniform(20, 80, len(feats))
    pipe = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(feats, y)
    model = torch_age_model.build_torch_age_model(feature, pipe)
    assert torch_age_model.check_equivalence(model, pipe, x) < 1e-3


def test_folded_model_survives_joblib(tmp_path):
    rng = np.random.default_rng(1)
    pipe = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(
        rng.normal(size=(50, 8)), rng.uniform(20, 80, 50)
    )
    joblib.dump(pipe, tmp_path / "m.joblib")
    w, b = torch_age_model.fold_pipeline(joblib.load(tmp_path / "m.joblib"))
    X = rng.normal(size=(5, 8))
    assert np.allclose(X @ w + b, pipe.predict(X), atol=1e-8)

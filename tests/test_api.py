import time

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from api.analysis import Analyzer
from api.app import create_app
from api.predictor import Predictor
from src.age_model.torch_age_model import TorchAgeModel


class TinyFeature(torch.nn.Module):
    """Stand-in for RETFound: mean intensity -> 1-d feature (so brighter = 'older')."""

    embed_dim = 1

    def forward(self, x):
        return x.mean(dim=(1, 2, 3))[:, None]


def _fundus(brightness: int) -> bytes:
    img = np.zeros((300, 300, 3), np.uint8)
    cv2.circle(img, (150, 150), 130, (brightness, brightness // 2, brightness // 4), -1)
    return cv2.imencode(".png", img)[1].tobytes()


@pytest.fixture
def client():
    model = TorchAgeModel.__new__(TorchAgeModel)
    torch.nn.Module.__init__(model)
    model.feature = TinyFeature()
    model.head = torch.nn.Linear(1, 1)
    with torch.no_grad():
        model.head.weight.fill_(10.0)
        model.head.bias.fill_(50.0)
    pred = Predictor(model, slope=-0.3, intercept=15.0, normal_range=(-14.0, 14.0), flip_tta=True)
    analyzer = Analyzer(None, pred, automorph=False, normative={}, coefs=pd.DataFrame())
    with TestClient(create_app(pred, analyzer)) as c:
        yield c, pred


def test_predict_applies_bias_correction(client):
    c, pred = client
    r = c.post(
        "/predict", files={"file": ("eye.png", _fundus(200), "image/png")}, data={"age": "60"}
    )
    assert r.status_code == 200, r.text
    j = r.json()
    raw = j["raw_predicted_age"]
    expected_gap = (raw - 60) - (-0.3 * 60 + 15.0)
    assert j["corrected_gap"] == pytest.approx(expected_gap, abs=0.01)
    assert j["retinal_age"] == pytest.approx(60 + expected_gap, abs=0.01)
    assert j["outside_normal_range"] == (abs(expected_gap) > 14)
    assert j["normal_range"] == [-14.0, 14.0] and "not a diagnosis" in j["disclaimer"]


def test_rejects_bad_inputs(client):
    c, _ = client
    ok = _fundus(200)
    assert (
        c.post(
            "/predict", files={"file": ("x.txt", b"hello", "text/plain")}, data={"age": "50"}
        ).status_code
        == 422
    )
    assert (
        c.post(
            "/predict", files={"file": ("e.png", ok, "image/png")}, data={"age": "5"}
        ).status_code
        == 422
    )
    black = cv2.imencode(".png", np.zeros((300, 300, 3), np.uint8))[1].tobytes()
    assert (
        c.post(
            "/predict", files={"file": ("b.png", black, "image/png")}, data={"age": "50"}
        ).status_code
        == 422
    )
    assert c.get("/health").json()["model_loaded"] is True


def test_analyze_runs_branch_a_step_by_step(client):
    c, _ = client
    r = c.post("/analyze", files={"file": ("eye.png", _fundus(200), "image/png")},
               data={"age": "60", "sex": "M", "camera": "canon"})  # fmt: skip
    assert r.status_code == 200, r.text
    job_id = r.json()["id"]
    for _ in range(100):
        j = c.get(f"/analyze/{job_id}").json()
        if j["status"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert j["status"] == "done", j["error"]
    steps = {s["key"]: s for s in j["steps"]}
    assert all(
        steps[k]["status"] == "done"
        for k in ("input", "preprocess", "encode", "estimate", "correct", "report")
    )
    assert steps["automorph"]["status"] == "skipped"  # AutoMorph disabled in this test
    assert steps["preprocess"]["images"]["input"].startswith("data:image/jpeg;base64,")
    pred = c.post(
        "/predict", files={"file": ("eye.png", _fundus(200), "image/png")}, data={"age": "60"}
    ).json()
    corr = steps["correct"]["data"]
    assert corr["corrected_gap"] == pytest.approx(
        pred["corrected_gap"], abs=0.06
    )  # same maths as /predict
    assert c.get("/analyze/nope").status_code == 404

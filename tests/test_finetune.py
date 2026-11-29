"""Approach C on CPU with a tiny ViT and synthetic images: the mechanics, not the accuracy."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from src.age_model import finetune_retfound as ft
from src.age_model import retfound as rf
from src.age_model.torch_age_model import TorchAgeModel
from src.analysis import fairness
from src.common import load_config
from src.data.make_splits import assign_splits
from src.gap import bias_correction


@pytest.fixture(scope="module")
def tiny_feature():
    torch.manual_seed(0)
    return rf.RetfoundFeature(rf.build_encoder(None, arch="vit_tiny_patch16_224")).eval()


def test_only_last_blocks_and_head_train(tiny_feature):
    model = TorchAgeModel(tiny_feature, np.zeros(tiny_feature.embed_dim), 50.0)
    names = ft.set_trainable(model, 2)
    n_blocks = len(model.feature.encoder.blocks)
    assert all(
        n.startswith(
            (
                f"feature.encoder.blocks.{n_blocks - 2}.",
                f"feature.encoder.blocks.{n_blocks - 1}.",
                "head.",
            )
        )
        for n in names
    )
    assert not model.feature.encoder.patch_embed.proj.weight.requires_grad
    with pytest.raises(ValueError):
        ft.set_trainable(model, n_blocks + 1)


def test_warmup_cosine_schedule():
    f = ft.lr_lambda(total_steps=100, warmup_steps=10)
    assert f(0) == pytest.approx(0.1) and f(9) == pytest.approx(1.0)
    assert f(55) == pytest.approx(0.5, abs=0.01) and f(100) == pytest.approx(0.0, abs=1e-6)


@pytest.fixture
def mini_project(tmp_path, monkeypatch, tiny_feature):
    rng = np.random.default_rng(0)
    data = tmp_path / "Data"
    (data / "imgs").mkdir(parents=True)
    rows = []
    for p in range(60):
        age = float(rng.uniform(20, 80))
        healthy = p % 3 != 0
        for eye in ("l", "r"):
            img = np.zeros((120, 160, 3), np.uint8)
            img[:, 20:140] = np.clip(
                age * 3 + rng.normal(0, 10, (120, 120, 3)), 0, 255
            )  # brightness ~ age
            name = f"{p}_{eye}.jpg"
            cv2.imencode(".jpg", img)[1].tofile(str(data / "imgs" / name))
            rows.append({"image_id": f"{p}_{eye}", "image_path": f"imgs/{name}", "patient_uid": f"brset_{p}",
                         "dataset": "brset" if p % 2 else "odir", "camera": "c", "eye": eye, "age": age,
                         "sex": "F" if p % 4 else "M", "quality_ok": True, "htn": int(not healthy), "dm": 0,
                         "dm_years": np.nan, "dr_grade": np.nan, "healthy": healthy})  # fmt: skip
    table = assign_splits(pd.DataFrame(rows), {"seed": 42, "train": 0.7, "val": 0.15, "test": 0.15,
                                               "age_bins": [0, 30, 50, 70, 120]})  # fmt: skip
    base = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        f"inherit: {base.as_posix()}\ndata_root: {data.as_posix()}\noutput_root: {(tmp_path / 'out').as_posix()}\n"
        "ridge: {cv_folds: 3}\n"
        "finetune: {epochs: 2, patience: 5, batch_size: 8, num_workers: 0, unfreeze_blocks: 2, warmup_epochs: 1}\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    table.to_csv(cfg.artefact("master_table"), index=False)
    monkeypatch.setattr(ft, "load_retfound_feature", lambda cfg, device: tiny_feature)
    return cfg_path, cfg


def test_finetune_end_to_end_and_tagged_outputs(mini_project, tiny_feature):
    cfg_path, cfg = mini_project
    frozen_before = tiny_feature.encoder.patch_embed.proj.weight.detach().clone()
    last_before = tiny_feature.encoder.blocks[-1].mlp.fc1.weight.detach().clone()

    result = ft.main(["--config", str(cfg_path), "--device", "cpu"])

    assert torch.equal(
        tiny_feature.encoder.patch_embed.proj.weight, frozen_before
    )  # frozen part untouched
    hist = pd.read_csv(cfg.artefact("finetune_history", mkdir=False))
    assert hist.epoch.tolist() == [0, 1, 2]  # epoch 0 = linear-probe head
    if result["best_epoch"] > 0:
        assert not torch.equal(tiny_feature.encoder.blocks[-1].mlp.fc1.weight, last_before)
    assert result["best_val_mae"] == pytest.approx(hist.val_mae.min(), abs=1e-6)
    assert "healthy_test" in result["splits"] and "healthy_train_in_sample" in result["splits"]

    preds = cfg.artefact("age_predictions", mkdir=False, tag="finetune")
    assert preds.name == "age_predictions_finetune.csv" and preds.exists()
    assert not cfg.artefact("age_predictions", mkdir=False).exists()  # approach A's file untouched
    assert cfg.artefact("finetune_checkpoint", mkdir=False).exists()

    # Stages 5-6 run unchanged on approach C's predictions
    bias = bias_correction.main(["--config", str(cfg_path), "--model", "finetune"])
    assert "healthy_test" in bias
    assert cfg.artefact("gaps", mkdir=False, tag="finetune").exists()
    fairness.main(["--config", str(cfg_path), "--model", "finetune"])
    assert cfg.artefact("fairness", mkdir=False, tag="finetune").exists()

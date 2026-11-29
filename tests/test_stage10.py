"""Stage 10 building blocks on hand-made inputs and a tiny ViT (no AutoMorph run or RETFound needed)."""

import numpy as np
import pytest
import torch

from src.age_model import retfound as rf
from src.age_model.preprocess import apply_geometry, compute_geometry
from src.age_model.torch_age_model import TorchAgeModel
from src.explain import deletion_test as dt
from src.explain import occlusion as occ
from src.explain.region_enrichment import enrichment


def _masks(size=224):
    retina = np.zeros((size, size), bool)
    retina[20:200, 20:200] = True
    vessel = np.zeros_like(retina)
    vessel[100:110, 20:200] = True
    disc = np.zeros_like(retina)
    disc[30:60, 30:60] = True
    empty = np.zeros_like(retina)
    return {"retina": retina, "vessel": vessel, "artery": vessel, "vein": empty, "disc": disc,
            "background": retina & ~vessel & ~disc}  # fmt: skip


def test_enrichment_uniform_heat_is_one():
    m = _masks()
    e = enrichment(np.ones((224, 224)), m)
    for r in ("vessel", "disc", "background"):
        assert e[r] == pytest.approx(1.0)
    assert np.isnan(e["vein"])  # region without mask -> left out


def test_enrichment_heat_on_vessels_only():
    m = _masks()
    heat = np.where(m["vessel"], 1.0, -0.5)  # negative attribution ignored
    e = enrichment(heat, m)
    assert e["vessel"] == pytest.approx(1 / m["vessel"][m["retina"]].mean())
    assert e["background"] == 0 and e["disc"] == 0


def test_deletion_inputs_replace_requested_patches():
    x = torch.zeros(1, 3, 64, 64)
    base = torch.ones_like(x)
    grid = dt.patch_grid(64, 32)  # 4 patches
    batch = dt.deletion_inputs(x, base, [3, 0, 1, 2], grid)
    assert batch.shape[0] == len(dt.FRACTIONS)
    assert batch[0].sum() == 0  # 0% deleted
    frac_deleted = batch.mean(dim=(1, 2, 3)).numpy()
    expected = np.round(dt.FRACTIONS * 4) / 4
    assert np.allclose(frac_deleted, expected)


@pytest.fixture(scope="module")
def tiny_age_model():
    torch.manual_seed(0)
    feat = rf.RetfoundFeature(rf.build_encoder(None, arch="vit_tiny_patch16_224")).eval()
    w = np.random.default_rng(0).normal(0, 1, feat.embed_dim)
    return TorchAgeModel(feat, w, 50.0).eval()


def test_occlusion_map_shape_and_units(tiny_age_model):
    x = torch.randn(1, 3, 224, 224)
    heat = occ.occlusion_map(
        tiny_age_model, x, {"window": 32, "stride": 16, "blur_kernel": 31}, batch=32
    )
    assert heat.shape == (224, 224) and np.isfinite(heat).all()
    assert np.abs(heat).max() > 0  # occluding something changes the predicted age


def test_masks_follow_the_image_geometry():
    img = np.zeros((300, 400, 3), np.uint8)
    img[:, 50:350] = 120
    mask = np.zeros((300, 400), np.uint8)
    mask[:, 50:60] = 1  # first content columns
    g = compute_geometry(img, 224)
    m = apply_geometry(mask, g, nearest=True)
    cols = np.flatnonzero(m.any(axis=0))
    assert cols.min() == g.pad_x  # mask starts exactly where the letterboxed content starts

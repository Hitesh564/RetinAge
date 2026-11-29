"""Stage 3 tests. A tiny random ViT stands in for RETFound, so no weights or GPU are needed."""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import timm
import torch

from src.age_model import embeddings_io as io
from src.age_model import extract_embeddings as ex
from src.age_model import preprocess as pp
from src.age_model import retfound as rf
from src.common import load_config

TINY = "vit_tiny_patch16_224"


def _fundus(h=300, w=400, border=40, seed=0) -> np.ndarray:
    """Bright disc-ish image with a black border on the left/right."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    img[:, border : w - border] = rng.integers(40, 255, (h, w - 2 * border, 3), dtype=np.uint8)
    return img


# --------------------------------------------------------------------------- preprocessing


def test_crop_and_letterbox_geometry():
    img = _fundus(h=300, w=400, border=40)  # content 300 x 320 -> longer side 320
    x, g = pp.preprocess(img, 224)
    assert x.shape == (3, 224, 224) and x.dtype == np.float32
    assert (g.y0, g.y1, g.x0, g.x1) == (0, 300, 40, 360)
    assert g.new_w == 224 and g.new_h == round(300 * 224 / 320)
    # padding rows are pure black -> normalised value of 0 is (0 - mean) / std
    black = (0 - pp.IMAGENET_MEAN) / pp.IMAGENET_STD
    assert np.allclose(x[:, 0, :], black[:, None], atol=1e-6)


def test_mask_follows_identical_geometry():
    img = _fundus()
    g = pp.compute_geometry(img, 224)
    mask = np.zeros(img.shape[:2], np.uint8)
    mask[100:120, 150:250] = 255
    m = pp.apply_geometry(mask, g, nearest=True)
    assert m.shape == (224, 224)
    assert set(np.unique(m)) <= {0, 255}  # nearest neighbour keeps it binary


def test_all_black_image_does_not_crash():
    x, g = pp.preprocess(np.zeros((50, 80, 3), np.uint8), 224)
    assert x.shape == (3, 224, 224)


def test_load_rgb_handles_spaces_and_bad_files(tmp_path: Path):
    folder = tmp_path / "Training Images"
    folder.mkdir()
    good = folder / "0_left.jpg"
    cv2.imencode(".jpg", _fundus()[:, :, ::-1])[1].tofile(str(good))
    bad = folder / "broken.jpg"
    bad.write_bytes(b"not an image")
    assert pp.load_rgb(good).shape == (300, 400, 3)
    assert pp.load_rgb(bad) is None
    assert pp.load_rgb(folder / "missing.jpg") is None


# --------------------------------------------------------------------------- checkpoint loading


def _tiny_checkpoint(tmp_path: Path, drop: str | None = None) -> Path:
    sd = timm.create_model(TINY, pretrained=False, num_classes=0).state_dict()
    sd = {f"module.{k}": v for k, v in sd.items()}  # DDP prefix, as some checkpoints have
    sd["module.decoder_embed.weight"] = torch.zeros(1)  # MAE decoder keys must be ignored
    sd["module.mask_token"] = torch.zeros(1)
    if drop:
        sd = {k: v for k, v in sd.items() if not k.startswith(f"module.{drop}")}
    path = tmp_path / "ckpt.pth"
    torch.save({"model": sd, "epoch": 1}, path)
    return path


def test_checkpoint_loads_and_drops_decoder(tmp_path):
    sd = rf.load_state_dict(_tiny_checkpoint(tmp_path))
    assert not any(k.startswith(("decoder", "mask_token", "module.")) for k in sd)
    enc = rf.build_encoder(sd, arch=TINY)
    assert isinstance(enc.norm, torch.nn.Identity)


def test_missing_encoder_key_raises(tmp_path):
    sd = rf.load_state_dict(_tiny_checkpoint(tmp_path, drop="blocks.3"))
    with pytest.raises(RuntimeError, match="missing encoder keys"):
        rf.build_encoder(sd, arch=TINY)


# --------------------------------------------------------------------------- feature definition


@pytest.fixture(scope="module")
def tiny_feature():
    torch.manual_seed(0)
    return rf.RetfoundFeature(rf.build_encoder(None, arch=TINY)).eval()


def test_feature_is_prenorm_patch_mean_layernorm(tiny_feature):
    x = torch.randn(2, 3, 224, 224)
    enc = tiny_feature.encoder
    with torch.no_grad():
        tok = enc.blocks(enc.norm_pre(enc._pos_embed(enc.patch_embed(x))))  # no final norm
        expected = torch.nn.functional.layer_norm(tok[:, 1:].mean(1), (enc.embed_dim,), eps=1e-6)
        got = tiny_feature(x)
    assert torch.allclose(got, expected, atol=1e-5)
    assert torch.allclose(got.mean(1), torch.zeros(2), atol=1e-4)  # LayerNorm without affine


def test_flip_tta_is_flip_invariant(tiny_feature):
    x = torch.randn(2, 3, 224, 224)
    a = rf.embed_batch(tiny_feature, x, flip_tta=True)
    b = rf.embed_batch(tiny_feature, torch.flip(x, dims=[3]), flip_tta=True)
    assert torch.allclose(a, b, atol=1e-5)


# --------------------------------------------------------------------------- end-to-end run


@pytest.fixture
def mini_project(tmp_path, monkeypatch, tiny_feature):
    data = tmp_path / "Data"
    (data / "imgs dir").mkdir(parents=True)
    rows = []
    for i in range(5):
        name = f"img{i:05d}.jpg"
        if i == 3:
            (data / "imgs dir" / name).write_bytes(b"corrupt")
        else:
            cv2.imencode(".jpg", _fundus(seed=i)[:, :, ::-1])[1].tofile(
                str(data / "imgs dir" / name)
            )
        rows.append({"image_id": name[:-4], "dataset": "brset", "image_path": f"imgs dir/{name}"})
    base = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        f"inherit: {base.as_posix()}\n"
        f"data_root: {data.as_posix()}\n"
        f"output_root: {(tmp_path / 'out').as_posix()}\n"
        "embeddings: {batch_size: 2, num_workers: 0, chunk_size: 2}\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    pd.DataFrame(rows).to_csv(cfg.artefact("master_table"), index=False)
    monkeypatch.setattr(ex, "load_retfound_feature", lambda cfg, device: tiny_feature)
    return cfg_path, cfg


def test_full_run_resume_and_report(mini_project):
    cfg_path, cfg = mini_project
    stats = ex.main(["--config", str(cfg_path), "--device", "cpu"])
    out = cfg.artefact("embeddings_dir")
    assert sorted(p.name for p in out.glob("part_*.npz")) == [
        "part_0000.npz",
        "part_0001.npz",
        "part_0002.npz",
    ]
    assert stats["rows"] == 5 and stats["ok"] == 4 and stats["unreadable"] == 1
    assert stats["check_passed"] and stats["dim"] == 192
    meta, emb = io.load_embeddings(out)
    assert len(meta) == 4 and emb.dtype == np.float32
    assert "img00003" not in set(meta.image_id)

    # resume: nothing recomputed
    mtimes = {p.name: p.stat().st_mtime_ns for p in out.glob("part_*.npz")}
    ex.main(["--config", str(cfg_path), "--device", "cpu"])
    assert mtimes == {p.name: p.stat().st_mtime_ns for p in out.glob("part_*.npz")}

    # changed settings are refused instead of silently mixed
    manifest = json.loads((out / "manifest.json").read_text())
    manifest["flip_tta"] = not manifest["flip_tta"]
    (out / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="different settings"):
        ex.main(["--config", str(cfg_path), "--device", "cpu"])


def test_smoke_test_writes_to_separate_dir(mini_project):
    cfg_path, cfg = mini_project
    ex.main(["--config", str(cfg_path), "--device", "cpu", "--limit", "3"])
    assert list(cfg.artefact("embeddings_smoketest_dir").glob("part_*.npz"))
    assert not list(cfg.artefact("embeddings_dir").glob("part_*.npz"))

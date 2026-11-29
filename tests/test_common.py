from pathlib import Path

import pytest

from src.common import ARTEFACTS, PROJECT_ROOT, load_config


def test_default_config_resolves_paths():
    cfg = load_config()
    assert cfg.data_root == (PROJECT_ROOT / "Data").resolve()
    assert cfg.output_root == (PROJECT_ROOT / "outputs").resolve()
    assert cfg["splits"]["seed"] == 42
    assert abs(sum(cfg["splits"][k] for k in ("train", "val", "test")) - 1.0) < 1e-9


def test_inherit_overrides_only_given_keys(tmp_path: Path):
    base = PROJECT_ROOT / "configs" / "config.yaml"
    child = tmp_path / "server.yaml"
    child.write_text(
        f"inherit: {base.as_posix()}\n"
        f"data_root: {tmp_path.as_posix()}\n"
        "embeddings: {batch_size: 128}\n",
        encoding="utf-8",
    )
    cfg = load_config(child)
    assert cfg.data_root == tmp_path
    assert cfg["embeddings"]["batch_size"] == 128
    assert cfg["embeddings"]["image_size"] == 224  # inherited, not lost by the merge


def test_artefact_paths(tmp_path: Path):
    child = tmp_path / "c.yaml"
    child.write_text(
        f"data_root: {tmp_path.as_posix()}\noutput_root: {(tmp_path / 'out').as_posix()}\n",
        encoding="utf-8",
    )
    cfg = load_config(child)
    p = cfg.artefact("master_table")
    assert p == tmp_path / "out" / ARTEFACTS["master_table"]
    assert p.parent.is_dir()
    assert cfg.artefact("embeddings_dir").is_dir()
    with pytest.raises(KeyError):
        cfg.artefact("does_not_exist")


def test_configured_data_files_exist():
    """Guards against path typos; skipped on machines without the data."""
    cfg = load_config()
    if not cfg.data_root.exists():
        pytest.skip("data not present on this machine")
    assert cfg.data_path(cfg["odir"]["annotations"]).is_file()
    assert cfg.data_path(cfg["odir"]["image_dir"]).is_dir()
    assert cfg.data_path(cfg["brset"]["labels"]).is_file()
    assert cfg.data_path(cfg["brset"]["image_dir"]).is_dir()

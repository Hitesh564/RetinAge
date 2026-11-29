from pathlib import Path

import pandas as pd
import pytest

from src.common import load_config
from src.vessels import prepare_automorph_batches as pab


def _table(n=30):
    rows = []
    for i in range(n):
        split = [
            "healthy_train",
            "healthy_test",
            "disease_pool",
            "excluded_quality",
            "healthy_val",
        ][i % 5]
        ds = "brset" if i % 2 else "odir"
        iid = f"img{i:05d}" if ds == "brset" else f"{i}_left"
        rows.append({"image_id": iid, "image_path": f"d/{iid}.jpg", "dataset": ds, "split": split,
                     "dr_grade": 2.0 if ds == "brset" else None})  # fmt: skip
    return pd.DataFrame(rows)


def _cfg(tmp_path: Path, table: pd.DataFrame):
    base = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"
    p = tmp_path / "c.yaml"
    p.write_text(f"inherit: {base.as_posix()}\ndata_root: {tmp_path.as_posix()}\n"
                 f"output_root: {(tmp_path / 'out').as_posix()}\n"
                 "automorph: {stop_at: null}\n", encoding="utf-8")  # fmt: skip  (no wall-clock cut-off in tests)
    cfg = load_config(p)
    table.to_csv(cfg.artefact("master_table"), index=False)
    return p, cfg


def test_priority_order_and_batches(tmp_path):
    p, cfg = _cfg(tmp_path, _table())
    manifest = pab.main(["--config", str(p), "--batch-size", "4"])
    ordered = manifest[manifest.batch != "pilot"]
    assert list(dict.fromkeys(ordered.split)) == ["healthy_train", "healthy_test", "disease_pool"]
    assert "excluded_quality" not in set(ordered.split) and "healthy_val" not in set(ordered.split)
    batches = sorted((cfg.artefact("automorph_dir") / "batches").glob("batch_*.txt"))
    assert len(batches) == -(-len(ordered) // 4)
    assert sum(len(b.read_text().split()) for b in batches) == len(ordered)
    assert (manifest.batch == "pilot").sum() > 0


def test_rejects_names_automorph_would_mangle(tmp_path):
    t = _table()
    t.loc[0, ["image_id", "image_path"]] = ["a.b", "d/a.b.jpg"]
    p, _ = _cfg(tmp_path, t)
    with pytest.raises(ValueError, match="dots"):
        pab.main(["--config", str(p)])


def test_features_of_one_batch_overlap_the_next_batch_networks(tmp_path, monkeypatch):
    import threading

    from src.vessels import run_automorph_local as ral

    p, cfg = _cfg(tmp_path, _table())
    pab.main(["--config", str(p), "--batch-size", "4"])
    names = sorted(x.stem for x in (cfg.artefact("automorph_dir") / "batches").glob("batch_*.txt"))
    events, lock = [], threading.Lock()

    def fake_run_batch(cfg, batch, device, until_features=False):
        with lock:
            events.append(("nets" if until_features else "features", batch))
        return None if until_features else {"batch": batch, "feature_rows": 1}

    monkeypatch.setattr(ral, "run_batch", fake_run_batch)
    monkeypatch.setattr(ral, "VENV_PY", Path(__file__))
    monkeypatch.setattr(ral, "REPO", tmp_path)
    done = ral.main(["--config", str(p), "--batches", "all"])

    assert [d["batch"] for d in done] == names  # every batch finished, in order
    for b in names:  # features of a batch never start before its own networks finished
        assert events.index(("nets", b)) < events.index(("features", b))
    # networks run strictly in order, one batch at a time (only features go to the thread)
    assert [e[1] for e in events if e[0] == "nets"] == names

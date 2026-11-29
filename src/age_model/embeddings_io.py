"""Read/write the Stage 3 embedding parts (``part_XXXX.npz``)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

PART_GLOB = "part_*.npz"


def part_path(out_dir: Path, index: int) -> Path:
    return out_dir / f"part_{index:04d}.npz"


def save_part(path: Path, image_id, dataset, emb: np.ndarray, ok: np.ndarray) -> None:
    """Atomic write: a crash never leaves a half-written part that a resume would trust."""
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(
        tmp,
        image_id=np.asarray(image_id, dtype=str),
        dataset=np.asarray(dataset, dtype=str),
        emb=emb.astype(np.float16),
        ok=np.asarray(ok, dtype=bool),
    )
    os.replace(tmp, path)


def read_part_ids(path: Path) -> list[tuple[str, str]]:
    with np.load(path) as z:
        return list(zip(z["dataset"].tolist(), z["image_id"].tolist(), strict=True))


def load_embeddings(emb_dir: str | Path, ok_only: bool = True) -> tuple[pd.DataFrame, np.ndarray]:
    """Concatenate all parts -> (DataFrame[image_id, dataset, ok], float32 N x D)."""
    parts = sorted(Path(emb_dir).glob(PART_GLOB))
    parts = [p for p in parts if ".tmp" not in p.name]
    if not parts:
        raise FileNotFoundError(f"No {PART_GLOB} in {emb_dir}")
    metas, embs = [], []
    for p in parts:
        with np.load(p) as z:
            metas.append(
                pd.DataFrame({"image_id": z["image_id"], "dataset": z["dataset"], "ok": z["ok"]})
            )
            embs.append(z["emb"].astype(np.float32))
    meta = pd.concat(metas, ignore_index=True)
    emb = np.concatenate(embs)
    if ok_only:
        keep = meta["ok"].to_numpy()
        meta, emb = meta[keep].reset_index(drop=True), emb[keep]
    return meta, emb

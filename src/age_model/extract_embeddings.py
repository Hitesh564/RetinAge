"""Stage 3: frozen RETFound embeddings for every image in the master table (GPU stage).

* Preprocessing: crop black border -> letterbox 224 -> ImageNet normalisation (src.age_model.preprocess).
* Feature: RETFound global-pool feature (src.age_model.retfound), averaged with the flipped image.
* Output: ``outputs/embeddings/part_XXXX.npz`` (image_id, dataset, emb float16 N x 1024, ok) plus
  ``manifest.json``. Unreadable images get a zero input and ``ok=False``.
* Resumable: parts whose image list matches are skipped, so a re-submitted Slurm job continues.
* ``--limit N`` is a smoke test on a random sample of N images, written to ``embeddings_smoketest/``.

Usage::

    python -m src.age_model.extract_embeddings --config configs/config.yaml --limit 64   # smoke test
    python -m src.age_model.extract_embeddings --config configs/server.yaml              # full run
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from torch.utils.data import DataLoader, Dataset

from src.age_model import embeddings_io as io
from src.age_model.preprocess import load_rgb, preprocess
from src.age_model.retfound import embed_batch, load_retfound_feature
from src.common import Config, get_logger, load_config, set_seed, stage_parser, start_run_log

log = get_logger("stage3.embeddings")


class FundusDataset(Dataset):
    """Master-table rows -> (normalised tensor, ok flag). Never raises on a bad image."""

    def __init__(self, abs_paths: list[str], size: int):
        self.paths = abs_paths
        self.size = size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, bool]:
        img = load_rgb(self.paths[i])
        if img is None:
            return torch.zeros(3, self.size, self.size), False
        x, _ = preprocess(img, self.size)
        return torch.from_numpy(x), True


def ids_hash(df: pd.DataFrame) -> str:
    key = "\n".join(df["dataset"] + "/" + df["image_id"])
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def build_manifest(cfg: Config, df: pd.DataFrame, device: torch.device) -> dict:
    e = cfg["embeddings"]
    return {
        "model": {
            "hf_repo_id": cfg["retfound"]["hf_repo_id"],
            "hf_filename": cfg["retfound"]["hf_filename"],
            "weights_path": cfg["retfound"].get("weights_path"),
            "arch": "vit_large_patch16_224",
            "feature": "mean(patch tokens, pre-norm) -> layer_norm(no affine, eps=1e-6)",
        },
        "preprocess": {"image_size": e["image_size"], "crop_threshold": 10, "letterbox": True},
        "flip_tta": bool(e["flip_tta"]),
        "chunk_size": int(e["chunk_size"]),
        "n_rows": len(df),
        "ids_sha256_16": ids_hash(df),
        "env": {
            "torch": torch.__version__,
            "timm": timm.__version__,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "host": platform.node(),
        },
    }


# Settings that must not change between a run and its resume.
_LOCKED = ("model", "preprocess", "flip_tta", "chunk_size", "n_rows", "ids_sha256_16")


def check_or_write_manifest(out_dir: Path, manifest: dict, overwrite: bool) -> None:
    path = out_dir / "manifest.json"
    if path.exists() and not overwrite:
        old = json.loads(path.read_text(encoding="utf-8"))
        diff = [k for k in _LOCKED if old.get(k) != manifest[k]]
        if diff:
            raise RuntimeError(
                f"{out_dir} was produced with different settings ({diff}). "
                "Use --overwrite to start again, or restore the original config/master table."
            )
        return
    manifest = {**manifest, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def run(
    cfg: Config,
    df: pd.DataFrame,
    out_dir: Path,
    device: torch.device,
    batch_size: int,
    overwrite: bool,
) -> None:
    e = cfg["embeddings"]
    size, chunk = int(e["image_size"]), int(e["chunk_size"])
    out_dir.mkdir(parents=True, exist_ok=True)
    check_or_write_manifest(out_dir, build_manifest(cfg, df, device), overwrite)

    n_parts = (len(df) + chunk - 1) // chunk
    todo = []
    for k in range(n_parts):
        rows = df.iloc[k * chunk : (k + 1) * chunk]
        p = io.part_path(out_dir, k)
        expected = list(zip(rows["dataset"], rows["image_id"], strict=True))
        if p.exists() and not overwrite:
            if io.read_part_ids(p) != expected:
                raise RuntimeError(
                    f"{p.name} holds different images than expected; use --overwrite"
                )
            continue
        todo.append((k, rows))
    log.info(
        "%d rows -> %d parts; %d done, %d to do", len(df), n_parts, n_parts - len(todo), len(todo)
    )
    if not todo:
        return

    model = load_retfound_feature(cfg, device)
    workers = int(e["num_workers"])
    for k, rows in todo:
        t0 = time.time()
        paths = [str(cfg.data_path(p)) for p in rows["image_path"]]
        loader = DataLoader(
            FundusDataset(paths, size),
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=device.type == "cuda",
            persistent_workers=False,
        )
        feats, oks = [], []
        for x, ok in loader:
            feats.append(
                embed_batch(model, x.to(device, non_blocking=True), e["flip_tta"]).cpu().numpy()
            )
            oks.append(ok.numpy())
        emb, ok = np.concatenate(feats), np.concatenate(oks)
        if not np.isfinite(emb[ok]).all():
            raise RuntimeError(f"Non-finite embeddings in part {k}")
        io.save_part(io.part_path(out_dir, k), rows["image_id"], rows["dataset"], emb, ok)
        dt = time.time() - t0
        log.info(
            "part %04d: %d images (%d unreadable) in %.0f s (%.3f s/image)",
            k, len(rows), int((~ok).sum()), dt, dt / len(rows),
        )  # fmt: skip


def report(out_dir: Path, expected_rows: int) -> dict:
    """Stage 3 check: counts, no NaN, non-zero spread."""
    meta, emb = io.load_embeddings(out_dir, ok_only=False)
    ok = meta["ok"].to_numpy()
    e = emb[ok]
    stats = {
        "rows": len(meta),
        "expected_rows": expected_rows,
        "ok": int(ok.sum()),
        "unreadable": int((~ok).sum()),
        "dim": int(emb.shape[1]),
        "has_nan": bool(np.isnan(e).any()),
        "mean_feature_std": float(e.std(axis=0).mean()) if len(e) > 1 else float("nan"),
        "min_feature_std": float(e.std(axis=0).min()) if len(e) > 1 else float("nan"),
    }
    passed = (
        stats["rows"] == expected_rows
        and not stats["has_nan"]
        and stats["mean_feature_std"] > 0
        and stats["ok"] > 0
    )
    stats["check_passed"] = bool(passed)
    for k, v in stats.items():
        log.info("  %-17s %s", k, v)
    if not passed:
        log.error("Stage 3 check FAILED")
    if stats["unreadable"]:
        bad = meta.loc[~meta["ok"], ["dataset", "image_id"]].head(3).to_dict("records")
        log.warning("Unreadable examples: %s", bad)
    return stats


def main(argv: list[str] | None = None) -> dict:
    parser = stage_parser(__doc__)
    parser.add_argument("--limit", type=int, default=None, help="smoke test on N random images")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:1 ...")
    parser.add_argument("--batch-size", type=int, default=None, help="override config batch_size")
    parser.add_argument("--overwrite", action="store_true", help="recompute existing parts")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    start_run_log(cfg, __file__)
    set_seed(cfg["splits"]["seed"])

    table = cfg.artefact("master_table", mkdir=False)
    if not table.exists():
        raise FileNotFoundError(f"{table} not found; run Stages 1-2 first")
    df = pd.read_csv(table, usecols=["image_id", "dataset", "image_path"], dtype=str)

    if args.limit:
        df = df.sample(n=min(args.limit, len(df)), random_state=cfg["splits"]["seed"])
        df = df.reset_index(drop=True)
        out_dir = cfg.artefact("embeddings_smoketest_dir")
        shutil.rmtree(out_dir)  # a smoke test always starts clean
        out_dir.mkdir(parents=True)
        overwrite = True
    else:
        out_dir = cfg.artefact("embeddings_dir")
        overwrite = args.overwrite

    device = pick_device(args.device)
    log.info(
        "Device: %s%s",
        device,
        f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "",
    )
    batch_size = args.batch_size or int(cfg["embeddings"]["batch_size"])
    t0 = time.time()
    run(cfg, df, out_dir, device, batch_size, overwrite)
    log.info("Finished in %.1f min; checking %s", (time.time() - t0) / 60, out_dir)
    return report(out_dir, len(df))


if __name__ == "__main__":
    main()

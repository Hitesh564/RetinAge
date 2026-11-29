"""Stage 7a: lists of images for AutoMorph, in priority order and in batches.

Priority (spec section 7): healthy_train (normative reference) -> healthy_test -> disease_pool.
The disease pool is shuffled with a fixed seed, so if time runs out, any prefix of it is a random
(representative) sample of hypertension / diabetes / DR. Unusable images are left out.

Also writes a 50-image **pilot**: a varied set (healthy BRSET + ODIR, BRSET DR grade >= 2,
ODIR disease, a few bad-quality images) to time AutoMorph and check its masks by eye first.

AutoMorph names its outputs ``<image stem>.png`` and its CSVs carry that as ``Name``; stems are unique
across both datasets (``0_left`` vs ``img00001``), so ``Name`` maps straight back to ``image_id``.

Outputs (under outputs/automorph/batches/): ``batch_XXX.txt`` and ``pilot.txt`` (image paths relative
to data_root), and ``manifest.csv`` (batch, image_id, dataset, split).

Usage::

    python -m src.vessels.prepare_automorph_batches --config configs/config.yaml
"""

from __future__ import annotations

from pathlib import PurePosixPath

import numpy as np
import pandas as pd

from src.common import (
    DISEASE_POOL,
    EXCLUDED_QUALITY,
    HEALTHY_TEST,
    HEALTHY_TRAIN,
    get_logger,
    load_config,
    stage_parser,
    start_run_log,
)

log = get_logger("stage7.automorph_batches")
PILOT_SIZE = 50


def priority_order(df: pd.DataFrame, seed: int, train_first: int | None = None) -> pd.DataFrame:
    """healthy_train (first `train_first`) -> healthy_test -> disease pool -> rest of healthy_train.

    Each block is shuffled with a fixed seed, so whatever prefix finishes is a representative sample.
    The first healthy_train block keeps both datasets in proportion.
    """
    train = df[df["split"] == HEALTHY_TRAIN].sample(frac=1.0, random_state=seed)
    if train_first and train_first < len(train):
        frac = train_first / len(train)
        head = pd.concat([d.head(round(len(d) * frac)) for _, d in train.groupby("dataset")])
        head = head.sample(frac=1.0, random_state=seed)
        rest = train.drop(head.index)
    else:
        head, rest = train, train.iloc[0:0]
    blocks = [
        ("healthy_train", head),
        ("healthy_test", df[df["split"] == HEALTHY_TEST].sample(frac=1.0, random_state=seed)),
        ("disease_pool", df[df["split"] == DISEASE_POOL].sample(frac=1.0, random_state=seed)),
        ("healthy_train_rest", rest),
    ]
    parts = [d.assign(priority=k, block=name) for k, (name, d) in enumerate(blocks)]
    return pd.concat(parts, ignore_index=True)


def pilot_set(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    def take(mask, n):
        idx = df.index[mask]
        return df.loc[rng.choice(idx, size=min(n, len(idx)), replace=False)]

    pool = df["split"] == DISEASE_POOL
    parts = [
        take((df["split"] == HEALTHY_TRAIN) & (df["dataset"] == "brset"), 12),
        take((df["split"] == HEALTHY_TRAIN) & (df["dataset"] == "odir"), 12),
        take(pool & (df["dataset"] == "brset") & (df["dr_grade"] >= 2), 10),
        take(pool & (df["dataset"] == "odir"), 10),
        take(df["split"] == EXCLUDED_QUALITY, 6),
    ]
    return pd.concat(parts).drop_duplicates("image_id").head(PILOT_SIZE)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = stage_parser(__doc__)
    parser.add_argument(
        "--batch-size", type=int, default=None, help="override automorph.batch_size"
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    start_run_log(cfg, __file__)
    batch_size = args.batch_size or int(cfg["automorph"]["batch_size"])
    seed = int(cfg["splits"]["seed"])

    df = pd.read_csv(cfg.artefact("master_table", mkdir=False), dtype={"image_id": str})
    stems = df["image_path"].map(lambda p: PurePosixPath(p).stem)
    if not (stems == df["image_id"]).all():
        raise ValueError("image_id must equal the file stem (AutoMorph joins on it)")
    if df["image_id"].duplicated().any():
        raise ValueError("image_id is not unique across datasets; AutoMorph outputs would collide")
    if df["image_id"].str.contains(".", regex=False).any():
        raise ValueError("image stems with extra dots are truncated by AutoMorph")

    out = cfg.artefact("automorph_dir") / "batches"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("batch_*.txt"):
        old.unlink()

    ordered = priority_order(df, seed, cfg["automorph"].get("healthy_train_first"))
    ordered["batch"] = [f"batch_{i // batch_size:03d}" for i in range(len(ordered))]
    for name, d in ordered.groupby("batch"):
        (out / f"{name}.txt").write_text("\n".join(d["image_path"]) + "\n", encoding="utf-8")

    pilot = pilot_set(df, seed).assign(batch="pilot", priority=-1, block="pilot")
    (out / "pilot.txt").write_text("\n".join(pilot["image_path"]) + "\n", encoding="utf-8")

    manifest = pd.concat([pilot, ordered])[
        ["batch", "priority", "block", "image_id", "dataset", "split"]
    ]
    manifest.to_csv(out / "manifest.csv", index=False)

    n_batches = ordered["batch"].nunique()
    summary = ordered.groupby("block", sort=False).agg(images=("image_id", "size"),
                                           first_batch=("batch", "min"), last_batch=("batch", "max"))  # fmt: skip
    log.info(
        "%d images in %d batches of %d (+ pilot of %d) -> %s",
        len(ordered),
        n_batches,
        batch_size,
        len(pilot),
        out,
    )
    print(summary.to_string())
    return manifest


if __name__ == "__main__":
    main()

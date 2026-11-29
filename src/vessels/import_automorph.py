"""Stage 8a: collect AutoMorph's feature CSVs into one clean per-image biomarker table.

Reads every ``outputs/automorph/runs/<batch>/Results/M3/Macular_Features.csv`` (BRSET is macula-centred;
the same file is used for ODIR, as the spec says), keeps the 12 core biomarkers, and cleans them:

* empty strings -> NaN; ``Name`` (``<stem>.png``) -> ``image_id``;
* tortuosity features -> ``log1p``;
* ``disc_found`` = the zone-B features (CRAE / CRVE / AVR) are present;
* AutoMorph quality (M1) is merged when it was run; images graded *Reject* are dropped.
  (On the laptop M1 is skipped; image quality comes from the dataset labels instead.)

Winsorisation and z-scores happen in ``normative_z`` (thresholds from healthy_train only).
Widths / CRAE / CRVE are in AutoMorph's default-resolution units, NOT microns: use ratios and z-scores.

Usage::

    python -m src.vessels.import_automorph --config configs/config.yaml
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.common import get_logger, load_config, stage_parser, start_run_log

log = get_logger("stage8.import_automorph")

# The 12 core biomarkers (spec section 8) with the direction expected with aging / hypertension.
BIOMARKERS = {
    "Fractal_dimension": "down",
    "Vessel_density": "down",
    "Artery_Average_width": "down",
    "Vein_Average_width": "up/stable",
    "Artery_Distance_tortuosity": "up",
    "Vein_Distance_tortuosity": "up",
    "Artery_Tortuosity_density": "up",
    "CRAE_Knudtson_zone_b": "down",
    "CRVE_Knudtson_zone_b": "up",
    "AVR_Knudtson_zone_b": "down",
    "Artery_Fractal_dimension": "down",
    "CDR_vertical": "up (glaucoma control)",
}
LOG_TRANSFORM = (
    "Artery_Distance_tortuosity",
    "Vein_Distance_tortuosity",
    "Artery_Tortuosity_density",
)
ZONE_FEATURES = ("CRAE_Knudtson_zone_b", "CRVE_Knudtson_zone_b", "AVR_Knudtson_zone_b")
AVR_RANGE = (0.2, 1.6)
# Whole-image features: available even when the optic disc is not found ("core" set in Stage 9).
# Measurable on every image ("core", Stage 9). Deviation from the spec: CDR_vertical is moved to the
# extended set because, like CRAE/CRVE/AVR, it needs the optic disc, which AutoMorph often misses.
DISC_DEPENDENT = (*ZONE_FEATURES, "CDR_vertical")
CORE = tuple(b for b in BIOMARKERS if b not in DISC_DEPENDENT)


def read_run(run_dir: Path) -> pd.DataFrame | None:
    path = run_dir / "Results" / "M3" / "Macular_Features.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    missing = [c for c in ["Name", *BIOMARKERS] if c not in df.columns]
    if missing:
        raise KeyError(f"{path} lacks columns {missing}; available: {list(df.columns)[:40]}")
    df = df[["Name", *BIOMARKERS]].copy()
    df["automorph_batch"] = run_dir.name
    q = run_dir / "Results" / "M1" / "results_ensemble.csv"
    if q.exists():
        qual = pd.read_csv(q)
        name_col = next(c for c in qual.columns if c.lower() in ("name", "image", "fundus"))
        qual["Name"] = qual[name_col].map(lambda s: Path(str(s)).stem + ".png")
        df = df.merge(qual[["Name", "Prediction"]], on="Name", how="left")
        df["automorph_quality"] = df.pop("Prediction").map({0: "Good", 1: "Usable", 2: "Reject"})
    else:
        df["automorph_quality"] = np.nan
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["image_id"] = df.pop("Name").map(lambda s: Path(str(s)).stem)
    for col in BIOMARKERS:
        df[col] = pd.to_numeric(df[col].replace(r"^\s*$", np.nan, regex=True), errors="coerce")
        df.loc[~np.isfinite(df[col]), col] = np.nan
    for col in LOG_TRANSFORM:
        df[col] = np.log1p(df[col].clip(lower=0))
    # AutoMorph codes a failed measurement as -1 and still divides by it (AVR = CRAE / -1 = -134).
    # Plausibility: CRAE/CRVE > 0 and AVR within 0.2-1.6; otherwise all three zone values are unusable.
    bad = ~((df["CRAE_Knudtson_zone_b"] > 0) & (df["CRVE_Knudtson_zone_b"] > 0)
            & df["AVR_Knudtson_zone_b"].between(AVR_RANGE[0], AVR_RANGE[1]))  # fmt: skip
    df.loc[bad, list(ZONE_FEATURES)] = np.nan
    df.loc[~df["CDR_vertical"].between(0, 1), "CDR_vertical"] = np.nan
    df["disc_found"] = df[list(ZONE_FEATURES)].notna().all(axis=1)
    rejected = df["automorph_quality"].eq("Reject")
    if rejected.any():
        log.info("Dropping %d images graded Reject by AutoMorph M1", int(rejected.sum()))
    return df[~rejected]


def collect(runs_root: Path) -> pd.DataFrame:
    # only FINISHED real batches (batch_XXX, pilot); test runs ("smoke") and the batch AutoMorph
    # is still working on never enter the data, so Stages 8-10 can run while AutoMorph continues
    dirs = [
        d
        for d in sorted(runs_root.glob("*"))
        if d.is_dir()
        and (d.name.startswith("batch_") or d.name == "pilot")
        and (d / "DONE").exists()
    ]
    frames = [f for d in dirs if (f := read_run(d)) is not None]
    if not frames:
        raise FileNotFoundError(f"No Results/M3/Macular_Features.csv under {runs_root}")
    df = pd.concat(frames, ignore_index=True)
    # an image may be in the pilot and in a batch: keep the batch result
    df = df.sort_values("automorph_batch", key=lambda s: s.eq("pilot")).drop_duplicates("Name")
    return clean(df)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    args = stage_parser(__doc__).parse_args(argv)
    cfg = load_config(args.config)
    start_run_log(cfg, __file__)
    bio = collect(cfg.artefact("automorph_dir") / "runs")

    table = pd.read_csv(cfg.artefact("master_table", mkdir=False), dtype={"image_id": str},
                        usecols=["image_id", "dataset", "split"])  # fmt: skip
    unknown = set(bio["image_id"]) - set(table["image_id"])
    if unknown:
        raise ValueError(
            f"{len(unknown)} AutoMorph images not in the master table, e.g. {sorted(unknown)[:3]}"
        )
    bio = bio.merge(table, on="image_id", how="left")
    bio.to_csv(cfg.artefact("biomarkers"), index=False)

    miss = bio[list(BIOMARKERS)].isna().mean().mul(100).round(1)
    summary = pd.DataFrame({"missing_pct": miss, "expected_with_aging": pd.Series(BIOMARKERS)})
    summary.to_csv(cfg.artefact("biomarker_missing"))
    log.info("%d images with AutoMorph features (%s); disc found in %.1f%%",
             len(bio), bio["split"].value_counts().to_dict(), 100 * bio["disc_found"].mean())  # fmt: skip
    print("\n" + summary.to_string())
    return bio


if __name__ == "__main__":
    main()

"""Stage 1: build the master table (one row per image) from ODIR-5K and BRSET.

Reads the raw annotation files, harmonises them into one schema, applies the quality and health
definitions from the spec (section 6, Stage 1), and writes ``outputs/tables/master_table.csv``.

``image_path`` is stored *relative to data_root* (POSIX separators), so the same table works on any
machine; resolve it with ``cfg.data_path(row.image_path)``.

Usage::

    python -m src.data.build_master_table --config configs/config.yaml [--check-images]
"""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from src.common import Config, get_logger, load_config, stage_parser, start_run_log

log = get_logger("stage1.master_table")

# Final column order of the master table.
COLUMNS = [
    "image_id", "image_path", "patient_uid", "dataset", "camera", "eye",
    "age", "sex", "quality_ok",
    "htn", "dm", "dm_years", "insulin", "dr_grade", "amd", "glaucoma_suspect",
    "any_eye_finding", "comorbidity_recorded", "healthy_image", "healthy",
    "odir_keywords",
]  # fmt: skip

# ODIR: an eye is bad quality if its keywords contain any of these.
ODIR_BAD_QUALITY = (
    "low image quality",
    "lens dust",
    "image offset",
    "no fundus image",
    "optic disk photographically invisible",
    "anterior segment image",
)
ODIR_NORMAL = "normal fundus"
_ODIR_KEYWORD_SPLIT = re.compile(r"[，,]")  # Chinese full-width comma or ASCII comma

# BRSET: the 13 eye-finding columns (all 0/1 in v1.0.2).
BRSET_FINDINGS = (
    "diabetic_retinopathy", "macular_edema", "scar", "nevus", "amd", "vascular_occlusion",
    "hypertensive_retinopathy", "drusen", "hemorrhage", "retinal_detachment", "myopic_fundus",
    "increased_cup_disc", "other",
)  # fmt: skip
# Hypertension in `comorbidities`. BRSET v1.0.2 writes it in English ("hypertension"); earlier
# releases used the Portuguese abbreviation "SAH" (systemic arterial hypertension). Accept both.
_BRSET_HTN = re.compile(r"hypertension|\bsah\b")
_BRSET_NO_COMORBIDITY = {"", "0"}
# BRSET `exam_eye` coding (BRSET data dictionary): 1 = right eye, 2 = left eye.
BRSET_EYE = {1: "right", 2: "left"}
BRSET_SEX = {1: "M", 2: "F"}


# --------------------------------------------------------------------------- parsing helpers


def split_odir_keywords(text: object) -> list[str]:
    """Split one eye's ODIR keyword string into lower-cased, stripped keywords."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return []
    return [k.strip().lower() for k in _ODIR_KEYWORD_SPLIT.split(str(text)) if k.strip()]


def odir_quality_ok(keywords: list[str]) -> bool:
    return not any(bad in kw for kw in keywords for bad in ODIR_BAD_QUALITY)


def odir_has_finding(keywords: list[str]) -> bool:
    """True if the eye has a keyword other than 'normal fundus' and the image-quality keywords."""
    return any(
        kw != ODIR_NORMAL and not any(bad in kw for bad in ODIR_BAD_QUALITY) for kw in keywords
    )


def parse_comma_decimal(series: pd.Series) -> pd.Series:
    """'0,5' -> 0.5. Unparseable values (e.g. '1O', 'Não') become NaN."""
    s = series.astype("string").str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")


def brset_htn(comorbidities: pd.Series) -> pd.Series:
    return comorbidities.fillna("").str.lower().str.contains(_BRSET_HTN)


def brset_comorbidity_recorded(comorbidities: pd.Series) -> pd.Series:
    """True when a comorbidity is listed; '' / NaN / '0' mean nothing recorded."""
    return ~comorbidities.fillna("").str.strip().str.lower().isin(_BRSET_NO_COMORBIDITY)


def yes_no(series: pd.Series) -> pd.Series:
    """'yes'/'Yes' -> 1.0, 'no'/'No' -> 0.0, anything else -> NaN."""
    return series.astype("string").str.strip().str.lower().map({"yes": 1.0, "no": 0.0}).astype(float)


def _rel(*parts: str | Path) -> str:
    return str(PurePosixPath(*[Path(p).as_posix() for p in parts]))


# --------------------------------------------------------------------------- loaders


def load_odir(cfg: Config) -> pd.DataFrame:
    """ODIR-5K: one row per patient in data.xlsx -> two image rows. Labels are per patient."""
    ocfg = cfg["odir"]
    raw = pd.read_excel(cfg.data_path(ocfg["annotations"]))
    rows = []
    for _, r in raw.iterrows():
        for eye, file_col, kw_col in (
            ("left", "Left-Fundus", "Left-Diagnostic Keywords"),
            ("right", "Right-Fundus", "Right-Diagnostic Keywords"),
        ):
            fname = r[file_col]
            if pd.isna(fname):
                continue
            fname = str(fname).strip()
            kws = split_odir_keywords(r[kw_col])
            rows.append(
                {
                    "image_id": Path(fname).stem,
                    "image_path": _rel(ocfg["image_dir"], fname),
                    "patient_uid": f"odir_{r['ID']}",
                    "dataset": "odir",
                    "camera": "odir_mixed",
                    "eye": eye,
                    "age": r["Patient Age"],
                    "sex": {"Male": "M", "Female": "F"}.get(str(r["Patient Sex"]).strip()),
                    "quality_ok": odir_quality_ok(kws),
                    "htn": int(r["H"] == 1),
                    "dm": int(r["D"] == 1),
                    "dm_years": np.nan,
                    "insulin": np.nan,
                    "dr_grade": np.nan,  # ODIR has no graded DR column
                    "amd": int(r["A"] == 1),
                    "glaucoma_suspect": int(r["G"] == 1),
                    "any_eye_finding": odir_has_finding(kws),
                    # "A systemic condition is listed": for ODIR that is the D or H label.
                    "comorbidity_recorded": bool(r["D"] == 1 or r["H"] == 1),
                    "healthy_image": bool(r["N"] == 1),
                    "odir_keywords": "; ".join(kws),
                }
            )
    df = pd.DataFrame(rows)
    log.info("ODIR: %d patients -> %d image rows", raw["ID"].nunique(), len(df))
    return df


def load_brset(cfg: Config) -> pd.DataFrame:
    """BRSET: one row per image. Images without an age are dropped."""
    bcfg = cfg["brset"]
    raw = pd.read_csv(cfg.data_path(bcfg["labels"]))
    n_all = len(raw)
    raw = raw[raw["patient_age"].notna()].copy()
    log.info("BRSET: %d rows, %d with an age (dropping %d)", n_all, len(raw), n_all - len(raw))

    dm_years = parse_comma_decimal(raw["diabetes_time_y"])
    n_bad = int((raw["diabetes_time_y"].notna() & dm_years.isna()).sum())
    if n_bad:
        log.warning("BRSET: %d unparseable diabetes_time_y values set to NaN", n_bad)

    findings = raw[list(BRSET_FINDINGS)].fillna(0).astype(int)
    htn = brset_htn(raw["comorbidities"])
    dm = yes_no(raw["diabetes"])
    recorded = brset_comorbidity_recorded(raw["comorbidities"])
    any_finding = (findings > 0).any(axis=1)

    df = pd.DataFrame(
        {
            "image_id": raw["image_id"].astype(str),
            "image_path": [_rel(bcfg["image_dir"], f"{i}{bcfg['image_ext']}") for i in raw["image_id"]],
            "patient_uid": "brset_" + raw["patient_id"].astype(str),
            "dataset": "brset",
            "camera": raw["camera"].astype(str),
            "eye": raw["exam_eye"].map(BRSET_EYE),
            "age": raw["patient_age"],
            "sex": raw["patient_sex"].map(BRSET_SEX),
            "quality_ok": raw["quality"].astype(str).str.strip().str.lower() == "adequate",
            "htn": htn.astype(int),
            "dm": dm.astype("Int64"),
            "dm_years": dm_years,
            "insulin": yes_no(raw["insulin"]),
            "dr_grade": raw["DR_ICDR"],
            "amd": findings["amd"],
            "glaucoma_suspect": findings["increased_cup_disc"],
            "any_eye_finding": any_finding,
            "comorbidity_recorded": recorded,
            "healthy_image": (~any_finding) & (dm == 0) & (~htn) & (~recorded),
            "odir_keywords": "",
        }
    )
    return df


# --------------------------------------------------------------------------- rules / checks


def apply_age_filter(df: pd.DataFrame, age_min: float, age_max: float) -> pd.DataFrame:
    df = df.copy()
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    keep = df["age"].between(age_min, age_max)
    if (~keep).any():
        log.info("Age filter [%s, %s]: dropping %d rows", age_min, age_max, int((~keep).sum()))
    return df[keep].reset_index(drop=True)


def apply_patient_rule(df: pd.DataFrame) -> pd.DataFrame:
    """healthy = quality_ok AND every quality_ok image of that patient is a healthy_image."""
    df = df.copy()
    usable = df[df["quality_ok"]]
    patient_all_healthy = usable.groupby("patient_uid")["healthy_image"].all()
    df["healthy"] = df["quality_ok"] & df["patient_uid"].map(patient_all_healthy).fillna(False).astype(bool)
    return df


def drop_missing_images(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    exists = df["image_path"].map(lambda p: cfg.data_path(p).is_file())
    missing = df.loc[~exists, "image_path"]
    log.info("--check-images: %d of %d files missing", len(missing), len(df))
    for p in missing.head(3):
        log.info("  missing: %s", p)
    return df[exists].reset_index(drop=True)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Per-dataset counts (images / patients / quality_ok / healthy / htn / dm)."""

    def block(d: pd.DataFrame) -> dict:
        return {
            "images": len(d),
            "patients": d["patient_uid"].nunique(),
            "quality_ok": int(d["quality_ok"].sum()),
            "healthy_images": int(d["healthy"].sum()),
            "healthy_patients": d.loc[d["healthy"], "patient_uid"].nunique(),
            "htn": int((d["htn"] == 1).sum()),
            "dm": int((d["dm"] == 1).sum()),
            "age_mean": round(float(d["age"].mean()), 1),
        }

    out = {name: block(d) for name, d in df.groupby("dataset")}
    out["total"] = block(df)
    return pd.DataFrame.from_dict(out, orient="index")


def build_master_table(cfg: Config, check_images: bool = False) -> pd.DataFrame:
    parts = []
    if cfg["odir"].get("enabled", True):
        parts.append(load_odir(cfg))
    if cfg["brset"].get("enabled", True):
        parts.append(load_brset(cfg))
    if not parts:
        raise ValueError("Both datasets are disabled in the config")
    df = pd.concat(parts, ignore_index=True)

    df = apply_age_filter(df, cfg["age"]["min"], cfg["age"]["max"])
    if check_images:
        df = drop_missing_images(df, cfg)
    df = apply_patient_rule(df)

    dup = df.duplicated(["dataset", "image_id"])
    if dup.any():
        raise ValueError(f"{int(dup.sum())} duplicate (dataset, image_id) rows")
    return df[COLUMNS]


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = stage_parser(__doc__)
    parser.add_argument(
        "--check-images", action="store_true", help="drop rows whose image file is missing"
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    start_run_log(cfg, __file__)

    df = build_master_table(cfg, check_images=args.check_images)
    out = cfg.artefact("master_table")
    df.to_csv(out, index=False)
    summary = summarise(df)
    summary.to_csv(cfg.artefact("master_summary"))

    log.info("Wrote %s (%d rows)", out, len(df))
    with pd.option_context("display.width", 140, "display.max_columns", 20):
        print("\n" + summary.to_string())
    return df


if __name__ == "__main__":
    main()

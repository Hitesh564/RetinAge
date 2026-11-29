"""Shared inputs for Stage 9: which rows and which biomarker z-scores explain the corrected gap."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import DISEASE_POOL, HEALTHY_TEST
from src.vessels.import_automorph import BIOMARKERS, CORE

FEATURE_SETS = {"core": list(CORE), "extended": list(BIOMARKERS)}
SHORT = {
    "Fractal_dimension": "Fractal dim.",
    "Vessel_density": "Vessel density",
    "Artery_Average_width": "Artery width",
    "Vein_Average_width": "Vein width",
    "Artery_Distance_tortuosity": "Artery tortuosity (log)",
    "Vein_Distance_tortuosity": "Vein tortuosity (log)",
    "Artery_Tortuosity_density": "Artery tort. density (log)",
    "CRAE_Knudtson_zone_b": "CRAE (zone B)",
    "CRVE_Knudtson_zone_b": "CRVE (zone B)",
    "AVR_Knudtson_zone_b": "AVR (zone B)",
    "Artery_Fractal_dimension": "Artery fractal dim.",
    "CDR_vertical": "Cup/disc ratio (vert.)",
}


def explain_rows(df: pd.DataFrame, feature_set: str) -> tuple[pd.DataFrame, list[str]]:
    """healthy_test + disease_pool rows (never seen by the age model) with all z's of the set."""
    biomarkers = FEATURE_SETS[feature_set]
    zcols = [f"z_{b}" for b in biomarkers if f"z_{b}" in df]
    d = df[df["split"].isin([HEALTHY_TEST, DISEASE_POOL])]
    if feature_set == "extended":
        d = d[d["disc_found"]]
    d = d.dropna(subset=[*zcols, "corrected_gap", "sex"]).reset_index(drop=True)
    return d, zcols


def design_matrix(d: pd.DataFrame, zcols: list[str]) -> pd.DataFrame:
    """z-scores + sex + dataset dummies (numeric, for sklearn / xgboost)."""
    X = d[zcols].copy()
    X["sex_F"] = (d["sex"] == "F").astype(float)
    X["dataset_odir"] = (d["dataset"] == "odir").astype(float)
    return X


def missing_report(df: pd.DataFrame) -> dict:
    d = df[df["split"].isin([HEALTHY_TEST, DISEASE_POOL])]
    out = {
        "rows_with_biomarkers": int(len(d)),
        "disc_found_pct": round(100 * float(d["disc_found"].mean()), 1),
    }
    for name in FEATURE_SETS:
        rows, _ = explain_rows(df, name)
        out[f"{name}_usable_rows"] = int(len(rows))
        out[f"{name}_missing_pct"] = round(100 * (1 - len(rows) / max(1, len(d))), 1)
    return out


def label(zcol: str) -> str:
    return SHORT.get(zcol.removeprefix("z_"), zcol)


def finite(a) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return a[np.isfinite(a)]

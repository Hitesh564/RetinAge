"""Statistics helpers that respect the two-eyes-per-patient structure."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests


def patient_mean_ci(
    df: pd.DataFrame, value: str, cluster: str = "patient_uid", level: float = 0.95
) -> dict:
    """Mean with a CI computed over patient means (eyes of one patient are not independent)."""
    per_patient = df.groupby(cluster)[value].mean()
    n = len(per_patient)
    mean = float(df[value].mean())
    if n < 2:
        return {"mean": mean, "ci_low": np.nan, "ci_high": np.nan, "n_patients": n}
    se = float(per_patient.std(ddof=1) / np.sqrt(n))
    t = float(stats.t.ppf(0.5 + level / 2, n - 1))
    centre = float(per_patient.mean())
    return {"mean": mean, "ci_low": centre - t * se, "ci_high": centre + t * se, "n_patients": n}


def ols_clustered(formula: str, df: pd.DataFrame, cluster: str = "patient_uid"):
    """OLS with patient-clustered standard errors."""
    groups = pd.factorize(df[cluster])[0]
    return smf.ols(formula, data=df).fit(cov_type="cluster", cov_kwds={"groups": groups})


def coef_row(fit, term: str, scale: float = 1.0) -> dict:
    lo, hi = fit.conf_int().loc[term]
    return {
        "coef": float(fit.params[term]) * scale,
        "ci_low": float(lo) * scale,
        "ci_high": float(hi) * scale,
        "p": float(fit.pvalues[term]),
    }


def bh(pvalues) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (NaNs passed through)."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return out

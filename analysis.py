"""
Causal Impact Analysis — Difference-in-Differences + Synthetic Control.

DiD:
    employment = α + β₁·treated + β₂·post + β₃·(treated×post) + controls + ε
    β₃ is the causal estimate of the treatment effect.

Parallel trends validation:
    Run DiD on pre-treatment years only; β₃ should be ~0.

Placebo test:
    Assign fake treatment year (before actual rollout); β₃ should be ~0.
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from typing import Tuple, Optional


# ── Difference-in-Differences ────────────────────────────────────────────────

def run_did(df: pd.DataFrame, controls: bool = True) -> dict:
    """
    Run standard DiD regression.

    Model:
        employment ~ treated + post + did_term + rainfall + literacy + C(year)
    """
    formula = "employment ~ treated + post + did_term"
    if controls:
        formula += " + rainfall + literacy + C(year)"

    model  = smf.ols(formula, data=df).fit(
        cov_type="cluster", cov_kwds={"groups": df["district_id"]}
    )

    coef   = model.params["did_term"]
    se     = model.bse["did_term"]
    pval   = model.pvalues["did_term"]
    ci     = model.conf_int().loc["did_term"]

    return {
        "estimator":    "DiD",
        "coef":         round(coef, 5),
        "se":           round(se, 5),
        "t_stat":       round(coef / se, 4),
        "p_value":      round(pval, 5),
        "ci_lower":     round(ci[0], 5),
        "ci_upper":     round(ci[1], 5),
        "significant":  pval < 0.05,
        "n_obs":        int(model.nobs),
        "r_squared":    round(model.rsquared, 4),
    }


# ── Parallel Trends Validation ───────────────────────────────────────────────

def parallel_trends_test(df: pd.DataFrame, treatment_year: int = 2008) -> dict:
    """
    Test parallel trends assumption using pre-treatment data only.
    If parallel trends hold, DiD estimate should be ~0 in the pre-period.
    """
    df_pre = df[df["year"] < treatment_year].copy()
    # Fake post = 1 for second half of pre-period
    mid    = sorted(df_pre["year"].unique())[len(df_pre["year"].unique()) // 2]
    df_pre["post"]     = (df_pre["year"] >= mid).astype(int)
    df_pre["did_term"] = df_pre["treated"] * df_pre["post"]

    result = run_did(df_pre, controls=True)
    result["estimator"] = "Parallel Trends Test"
    result["note"] = "Should be ~0 if parallel trends hold"
    return result


# ── Placebo Test ─────────────────────────────────────────────────────────────

def placebo_test(df: pd.DataFrame,
                 fake_year: int = 2006,
                 real_treatment_year: int = 2008) -> dict:
    """
    Placebo: assign fake treatment year before actual rollout.
    Estimate should be ~0 (no effect before treatment).
    """
    df_pre = df[df["year"] < real_treatment_year].copy()
    df_pre["post"]     = (df_pre["year"] >= fake_year).astype(int)
    df_pre["did_term"] = df_pre["treated"] * df_pre["post"]

    result = run_did(df_pre, controls=True)
    result["estimator"] = f"Placebo (fake year={fake_year})"
    result["note"] = "Should be ~0 (no effect before actual rollout)"
    return result


# ── Event Study ───────────────────────────────────────────────────────────────

def event_study(df: pd.DataFrame,
                treatment_year: int = 2008) -> pd.DataFrame:
    """
    Event-study design: estimate treatment effect at each year relative
    to treatment_year. Pre-period coefficients should be ~0 (parallel trends).

    Returns DataFrame with: year_rel, coef, ci_lower, ci_upper
    """
    df = df.copy()
    df["year_rel"] = df["year"] - treatment_year

    # Omit year_rel = -1 as reference
    rows = []
    for yr in sorted(df["year_rel"].unique()):
        if yr == -1:
            continue
        df[f"yr_{yr}"] = ((df["year_rel"] == yr) & (df["treated"] == 1)).astype(int)

    yr_dummies = [c for c in df.columns if c.startswith("yr_")]
    if not yr_dummies:
        return pd.DataFrame()

    formula = f"employment ~ {' + '.join(yr_dummies)} + rainfall + literacy + C(district_id)"
    model   = smf.ols(formula, data=df).fit(
        cov_type="cluster", cov_kwds={"groups": df["district_id"]}
    )

    results = []
    for yr, col in [(int(c[3:]), c) for c in yr_dummies]:
        if col in model.params.index:
            ci = model.conf_int().loc[col]
            results.append({
                "year_rel": yr,
                "coef":     round(model.params[col], 5),
                "ci_lower": round(ci[0], 5),
                "ci_upper": round(ci[1], 5),
                "p_value":  round(model.pvalues[col], 5),
            })

    return pd.DataFrame(results).sort_values("year_rel").reset_index(drop=True)

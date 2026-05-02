"""
MGNREGA District-Level Employment Dataset.

Built-in synthetic dataset that mirrors the real MGNREGA structure
so the analysis runs out of the box without any downloads.

Real data source (optional):
  https://nrega.nic.in/MGNREGA_new/Nrega_MIS.aspx
  or via data.gov.in
"""

import numpy as np
import pandas as pd
from typing import Tuple


def generate_synthetic_mgnrega(
    n_districts: int = 100,
    start_year: int = 2004,
    end_year: int = 2020,
    treatment_year: int = 2008,   # MGNREGA phase-2 expansion
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate synthetic panel data that mimics MGNREGA structure.

    Panel: district × year
    - ~50% of districts get treatment (scheme intensification)
    - Treatment effect: +8–12% employment rate in treated districts post-rollout
    - Pre-trends: parallel (assumption holds by construction here)

    Columns:
        district_id  : unique district identifier
        state        : state name (synthetic)
        year         : year
        treated      : 1 if district received intensified rollout
        post         : 1 if year >= treatment_year
        did_term     : treated × post (the DiD interaction)
        employment   : rural employment rate (0–1)
        rainfall     : annual rainfall (mm, covariate)
        literacy     : literacy rate (covariate)
    """
    np.random.seed(seed)

    states = [f"State_{i}" for i in range(1, 11)]
    years  = list(range(start_year, end_year + 1))

    districts = []
    for d in range(n_districts):
        treated    = int(d < n_districts // 2)
        state      = states[d % len(states)]
        base_emp   = np.random.uniform(0.40, 0.65)   # baseline employment
        literacy   = np.random.uniform(0.45, 0.85)
        rain_base  = np.random.uniform(600, 1400)

        for y in years:
            post    = int(y >= treatment_year)
            trend   = (y - start_year) * 0.005          # secular trend
            rain    = rain_base + np.random.normal(0, 80)
            rain_fx = (rain - rain_base) * 0.00005       # rainfall effect

            # Treatment effect only for treated × post
            treat_fx = treated * post * np.random.uniform(0.08, 0.12)
            noise    = np.random.normal(0, 0.02)

            emp = np.clip(base_emp + trend + rain_fx + treat_fx + noise, 0, 1)

            districts.append({
                "district_id": d,
                "state":       state,
                "year":        y,
                "treated":     treated,
                "post":        post,
                "did_term":    treated * post,
                "employment":  round(emp, 4),
                "rainfall":    round(rain, 1),
                "literacy":    round(literacy, 3),
            })

    df = pd.DataFrame(districts)
    return df


def load_data(path: str = None) -> pd.DataFrame:
    """
    Load data. If path is None, use built-in synthetic data.
    If path is provided, loads a CSV with the same column structure.
    """
    if path:
        df = pd.read_csv(path)
        print(f"Loaded {len(df):,} rows from {path}")
    else:
        df = generate_synthetic_mgnrega()
        print(f"Using synthetic MGNREGA dataset: "
              f"{df['district_id'].nunique()} districts × "
              f"{df['year'].nunique()} years = {len(df):,} observations")
    return df

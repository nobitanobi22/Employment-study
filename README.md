# Causal Impact Analysis: MGNREGA Employment Study

Causal inference study estimating the effect of MGNREGA scheme intensification on rural employment using **Difference-in-Differences** and robustness checks.

## Methods

```
DiD model:
  employment = α + β₁·treated + β₂·post + β₃·(treated×post) + controls + ε

  β₃ = causal estimate of MGNREGA effect on employment rate
  Controls: rainfall, literacy rate, year FE, district clustering
```

**Robustness checks:**
- Parallel trends test (pre-period DiD should be ~0)
- Placebo test (fake treatment year should yield ~0 effect)
- Event study (year-by-year treatment effects)

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Run on built-in synthetic data (no download needed)
python run.py

# Run on real MGNREGA data (CSV with matching columns)
python run.py --data mgnrega_districts.csv
```

Results and plots saved to `./results/`.

## Files

```
mgnrega-causal/
├── data.py       # synthetic data generator + real data loader
├── analysis.py   # DiD, parallel trends, placebo, event study
├── visualize.py  # event study plot + trends plot
├── run.py        # main entry point
├── requirements.txt
└── README.md
```

## Data columns (if using real data)

| Column | Description |
|---|---|
| `district_id` | unique district ID |
| `year` | year (2004–2020) |
| `treated` | 1 if district received intensified rollout |
| `post` | 1 if year >= treatment year |
| `did_term` | treated × post |
| `employment` | rural employment rate (0–1) |
| `rainfall` | annual rainfall (mm) |
| `literacy` | district literacy rate |

## References

- Abadie (2005) — Semiparametric DiD Estimators
- Callaway & Sant'Anna (2021) — DiD with Multiple Time Periods
- Card & Krueger (1994) — Classic DiD: minimum wage study

"""
Main entry point.

Usage:
    python run.py                        # synthetic data
    python run.py --data my_data.csv     # real data CSV
    python run.py --out_dir results
"""

import argparse, os
from data import load_data
from analysis import run_did, parallel_trends_test, placebo_test, event_study
from visualize import plot_event_study, plot_trends


def print_result(r: dict):
    sig = "✓ significant" if r["significant"] else "✗ not significant"
    print(f"  Estimator : {r['estimator']}")
    print(f"  Coef (β₃) : {r['coef']}  SE={r['se']}")
    print(f"  95% CI    : [{r['ci_lower']}, {r['ci_upper']}]")
    print(f"  p-value   : {r['p_value']}  → {sig}")
    if "note" in r:
        print(f"  Note      : {r['note']}")
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",           default=None)
    parser.add_argument("--treatment_year", type=int, default=2008)
    parser.add_argument("--out_dir",        default="results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = load_data(args.data)

    print("\n── Difference-in-Differences ─────────────────────────────────")
    print_result(run_did(df, controls=True))

    print("── Parallel Trends Test (should be ~0) ───────────────────────")
    print_result(parallel_trends_test(df, args.treatment_year))

    print("── Placebo Test (should be ~0) ───────────────────────────────")
    print_result(placebo_test(df, fake_year=args.treatment_year - 2,
                              real_treatment_year=args.treatment_year))

    print("── Event Study ───────────────────────────────────────────────")
    es = event_study(df, args.treatment_year)
    if not es.empty:
        print(es.to_string(index=False))
        plot_event_study(es, args.treatment_year,
                         f"{args.out_dir}/event_study.png")

    plot_trends(df, args.treatment_year, f"{args.out_dir}/trends.png")
    print(f"\nPlots saved to ./{args.out_dir}/")


if __name__ == "__main__":
    main()

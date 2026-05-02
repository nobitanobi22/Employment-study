"""Plots: event study, pre/post employment trends, DiD summary."""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path


def plot_event_study(es_df: pd.DataFrame,
                     treatment_year: int = 2008,
                     save_path: str = None):
    fig, ax = plt.subplots(figsize=(12, 5))

    pre  = es_df[es_df["year_rel"] < 0]
    post = es_df[es_df["year_rel"] >= 0]

    for part, color in [(pre, "#457b9d"), (post, "#e63946")]:
        ax.plot(part["year_rel"], part["coef"], "o-", color=color, linewidth=2)
        ax.fill_between(part["year_rel"], part["ci_lower"], part["ci_upper"],
                        alpha=0.15, color=color)

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.axvline(0, color="gray", linewidth=1.0, linestyle=":", label="Treatment")
    ax.set_xlabel("Years relative to treatment", fontsize=12)
    ax.set_ylabel("Treatment effect (employment rate)", fontsize=12)
    ax.set_title("Event Study: MGNREGA Treatment Effect Over Time", fontsize=13)
    ax.legend(["Pre-period", "Post-period", "95% CI", "Treatment year"])
    ax.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Saved → {save_path}")
    plt.close()


def plot_trends(df: pd.DataFrame, treatment_year: int = 2008,
                save_path: str = None):
    """Average employment trends: treated vs control."""
    avg = df.groupby(["year", "treated"])["employment"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(12, 5))
    for t, label, color in [(1, "Treated", "#e63946"), (0, "Control", "#457b9d")]:
        sub = avg[avg["treated"] == t]
        ax.plot(sub["year"], sub["employment"], "o-",
                label=label, color=color, linewidth=2)

    ax.axvline(treatment_year, color="gray", linestyle=":", linewidth=1.5,
               label=f"Treatment ({treatment_year})")
    ax.set_xlabel("Year", fontsize=12)
    ax.set_ylabel("Avg Employment Rate", fontsize=12)
    ax.set_title("Employment Trends: Treated vs Control Districts", fontsize=13)
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Saved → {save_path}")
    plt.close()

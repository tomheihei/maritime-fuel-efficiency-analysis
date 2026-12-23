import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.config import FIGURES_DIR

logger = logging.getLogger(__name__)


def _save_fig(
    fig: plt.Figure, filename: str, output_dir: Path = FIGURES_DIR
) -> Path:  # Save chart as PNG and close it.
    output_dir.mkdir(parents=True, exist_ok=True)
    filepath = output_dir / filename
    fig.tight_layout()
    fig.savefig(filepath, dpi=200)
    plt.close(fig)
    logger.info("Saved figure to %s", filepath)
    return filepath


def plot_fuel_efficiency_by_ship_type(  # Chart 1: Compare fuel per nautical mile across the top 5 ship types.
    df: pd.DataFrame, output_dir: Path = FIGURES_DIR
) -> Path:
    top5 = df["ship_type"].value_counts().head(5).index
    sub = df[df["ship_type"].isin(top5)]

    order = (
        sub.groupby("ship_type", observed=True)["fuel_per_nm_kg"]
        .median()
        .sort_values(ascending=False)
        .index
    )

    groups = [
        g["fuel_per_nm_kg"].values for _, g in sub.groupby("ship_type", observed=True)
    ]
    _, p_val = stats.kruskal(*groups)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(
        data=sub,
        y="ship_type",
        x="fuel_per_nm_kg",
        order=order,
        showfliers=False,
        ax=ax,
    )
    ax.set_title(f"Fuel Consumption per Nautical Mile by Ship Type (p = {p_val:.2e})")
    ax.set_xlabel("Fuel Consumption (kg / nm)")
    ax.set_ylabel("")
    return _save_fig(fig, "01_fuel_efficiency_by_ship_type.png", output_dir)


def plot_container_speed_vs_fuel(  # Chart 2: Show speed vs. hourly fuel burn for container ships.
    df: pd.DataFrame, output_dir: Path = FIGURES_DIR
) -> Path:

    cont = df[df["ship_type"] == "Container ship"]

    slope, intercept, r_val, _, _ = stats.linregress(
        np.log(cont["avg_speed_knots"]),
        np.log(cont["fuel_burn_mt_per_hour"]),
    )
    x_line = np.linspace(
        cont["avg_speed_knots"].min(), cont["avg_speed_knots"].max(), 100
    )
    y_line = np.exp(intercept) * (x_line**slope)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(
        cont["avg_speed_knots"],
        cont["fuel_burn_mt_per_hour"],
        alpha=0.25,
        s=15,
        label="Vessels",
    )
    ax.plot(
        x_line,
        y_line,
        color="red",
        linewidth=2,
        label=f"Fit: Fuel ~ Speed^{slope:.2f} (R²={r_val**2:.2f})",
    )
    ax.set_title("Container Ship Speed vs. Hourly Fuel Burn")
    ax.set_xlabel("Average Speed (knots)")
    ax.set_ylabel("Fuel Burn (MT / hour)")
    ax.set_ylim(0, cont["fuel_burn_mt_per_hour"].quantile(0.99) * 1.1)
    ax.legend()
    return _save_fig(fig, "02_container_speed_vs_fuel_burn.png", output_dir)


def plot_fleet_co2_concentration(  # Chart 3: Show share of total fleet CO2 emissions by top 6 ship types.
    df: pd.DataFrame, output_dir: Path = FIGURES_DIR
) -> Path:

    total_co2 = df["total_co2_mt"].sum()
    co2_share = (
        df.groupby("ship_type", observed=True)["total_co2_mt"]
        .sum()
        .sort_values(ascending=False)
        .head(6)
        / total_co2
        * 100
    )

    top10_cutoff = df["total_co2_mt"].quantile(0.90)
    top10_share = (
        df[df["total_co2_mt"] >= top10_cutoff]["total_co2_mt"].sum() / total_co2 * 100
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    co2_share.sort_values().plot(kind="barh", ax=ax)
    ax.set_title(
        f"CO2 Emission Share by Ship Type (Top 10% Vessels = {top10_share:.1f}% of Total)"
    )
    ax.set_xlabel("Share of Total Fleet CO2 (%)")
    ax.set_ylabel("")
    return _save_fig(fig, "03_fleet_co2_concentration.png", output_dir)

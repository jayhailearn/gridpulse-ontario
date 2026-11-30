
# GridPulse - Stage 6B.3
# Seasonal temperature-demand exploratory analysis

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ontario_demand_weather_2023_2024.csv"
)

FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Load validated weather-demand data
# --------------------------------------------------

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["Date"]
)

assert len(df) == 17544

assert df[
    ["Ontario Demand", "temperature_2m"]
].notna().all().all()

# --------------------------------------------------
# 3. Assign meteorological seasons
# --------------------------------------------------

df["month"] = df["Date"].dt.month

season_conditions = [
    df["month"].isin([12, 1, 2]),
    df["month"].isin([3, 4, 5]),
    df["month"].isin([6, 7, 8]),
    df["month"].isin([9, 10, 11])
]

season_labels = [
    "Winter",
    "Spring",
    "Summer",
    "Autumn"
]

df["Season"] = np.select(
    season_conditions,
    season_labels,
    default="Unknown"
)

assert not (df["Season"] == "Unknown").any()

# --------------------------------------------------
# 4. Calculate correlations by season
# --------------------------------------------------

print("\nGRIDPULSE - SEASONAL TEMPERATURE EDA")
print("=" * 60)

print("\nPEARSON CORRELATION BY SEASON")
print("-" * 60)

for season in season_labels:

    subset = df[df["Season"] == season]

    correlation = subset[
        ["temperature_2m", "Ontario Demand"]
    ].corr().loc["temperature_2m", "Ontario Demand"]

    print(
        f"{season:8s} | "
        f"Observations: {len(subset):5d} | "
        f"Correlation: {correlation:+.4f}"
    )

# --------------------------------------------------
# 5. Create temperature intervals
# --------------------------------------------------

temperature_edges = np.arange(-30, 41, 5)

df["temperature_bin"] = pd.cut(
    df["temperature_2m"],
    bins=temperature_edges,
    right=False
)

seasonal_stats = (
    df.groupby(
        ["Season", "temperature_bin"],
        observed=True
    )["Ontario Demand"]
    .agg(
        Observations="count",
        Mean_Demand_MW="mean"
    )
    .reset_index()
)

seasonal_stats["Bin_Midpoint_C"] = (
    seasonal_stats["temperature_bin"]
    .map(lambda interval: interval.mid)
    .astype(float)
)

print("\nSEASONAL DEMAND BY TEMPERATURE")
print("-" * 60)

print(
    seasonal_stats.round(2).to_string(index=False)
)

# --------------------------------------------------
# 6. Identify bins with sufficient observations
# --------------------------------------------------

# Minimum sample count for visual clarity.
# This is a descriptive screening rule,
# not a formal statistical significance test.

MIN_OBSERVATIONS = 30

plot_data = seasonal_stats[
    seasonal_stats["Observations"] >= MIN_OBSERVATIONS
].copy()

print("\nBINS WITH AT LEAST 30 OBSERVATIONS")

for season in season_labels:

    count = len(
        plot_data[plot_data["Season"] == season]
    )

    print(f"{season}: {count} temperature bins")

# --------------------------------------------------
# 7. Visualize each seasonal relationship
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 7))

for season in season_labels:

    subset = plot_data[
        plot_data["Season"] == season
    ].sort_values("Bin_Midpoint_C")

    ax.plot(
        subset["Bin_Midpoint_C"],
        subset["Mean_Demand_MW"],
        marker="o",
        linewidth=2,
        label=season
    )

ax.set_title(
    "Temperature vs. Ontario Electricity Demand by Season\n"
    "Historical Observations, 2023-2024"
)

ax.set_xlabel("Toronto Temperature (°C)")
ax.set_ylabel("Average Ontario Demand (MW)")

ax.grid(alpha=0.25)
ax.legend(title="Season")

fig.tight_layout()

output_path = (
    FIGURE_DIR
    / "seasonal_temperature_demand.png"
)

fig.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

print("\nFigure saved to:")
print(output_path)

plt.show()

print("\nSeasonal temperature analysis complete.")

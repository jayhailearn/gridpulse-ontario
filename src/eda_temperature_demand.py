
# GridPulse - Stage 6B.2
# Exploratory temperature-demand analysis

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. Set project paths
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
# 2. Load the validated analytical dataset
# --------------------------------------------------

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["Date"]
)

assert len(df) == 17544

required_columns = [
    "Ontario Demand",
    "temperature_2m",
    "relative_humidity_2m"
]

assert df[required_columns].notna().all().all()

# --------------------------------------------------
# 3. Calculate overall linear correlation
# --------------------------------------------------

correlation = df[
    ["temperature_2m", "Ontario Demand"]
].corr().loc["temperature_2m", "Ontario Demand"]

print("\nGRIDPULSE - TEMPERATURE DEMAND EDA")
print("=" * 60)

print("Observations:", len(df))

print(
    f"Pearson temperature-demand correlation: "
    f"{correlation:.4f}"
)

# --------------------------------------------------
# 4. Group temperatures into 5-degree intervals
# --------------------------------------------------

temperature_edges = np.arange(-30, 41, 5)

df["temperature_bin"] = pd.cut(
    df["temperature_2m"],
    bins=temperature_edges,
    right=False
)

temperature_stats = (
    df.groupby(
        "temperature_bin",
        observed=True
    )["Ontario Demand"]
    .agg(
        Observations="count",
        Mean_Demand_MW="mean",
        Minimum_Demand_MW="min",
        Maximum_Demand_MW="max"
    )
    .reset_index()
)

# Determine the midpoint of each bin
temperature_stats["Bin_Midpoint_C"] = (
    temperature_stats["temperature_bin"]
    .map(lambda interval: interval.mid)
    .astype(float)
)

print("\nDEMAND BY TEMPERATURE INTERVAL")
print("-" * 60)

print(
    temperature_stats.round(2).to_string(index=False)
)

# --------------------------------------------------
# 5. Find the temperature interval with
#    the lowest average electricity demand
# --------------------------------------------------

lowest_index = (
    temperature_stats["Mean_Demand_MW"].idxmin()
)

lowest_bin = temperature_stats.loc[lowest_index]

print("\nLOWEST MEAN-DEMAND TEMPERATURE INTERVAL")
print("Interval:", lowest_bin["temperature_bin"])

print(
    f"Average demand: "
    f"{lowest_bin['Mean_Demand_MW']:,.2f} MW"
)

print(
    "Observations:",
    int(lowest_bin["Observations"])
)

# --------------------------------------------------
# 6. Plot average demand against temperature
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    temperature_stats["Bin_Midpoint_C"],
    temperature_stats["Mean_Demand_MW"],
    marker="o",
    linewidth=2
)

ax.set_title(
    "Ontario Electricity Demand vs. Toronto Temperature\n"
    "Historical Observations, 2023-2024"
)

ax.set_xlabel("Toronto Temperature (°C)")
ax.set_ylabel("Average Ontario Demand (MW)")

ax.grid(alpha=0.25)

fig.tight_layout()

output_path = (
    FIGURE_DIR / "temperature_demand_relationship.png"
)

fig.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

print("\nFigure saved to:")
print(output_path)

plt.show()

print("\nTemperature-demand EDA complete.")

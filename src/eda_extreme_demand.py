
# GridPulse - Stage 4D.1
# Investigating unusually high electricity demand

from pathlib import Path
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
    / "ontario_demand_2023_2025.csv"
)

FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Load the processed dataset
# --------------------------------------------------

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["Date"]
)

# Keep only observed demand measurements
df = df.dropna(subset=["Ontario Demand"]).copy()

df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month

# --------------------------------------------------
# 3. Select the development period
# --------------------------------------------------

development = df[
    df["Year"].isin([2023, 2024])
].copy()

print("\nDEVELOPMENT DATA")
print("=" * 50)
print("Observations:", len(development))
print("Years:", sorted(development["Year"].unique()))

# --------------------------------------------------
# 4. Calculate the 95th-percentile threshold
# --------------------------------------------------

threshold = development[
    "Ontario Demand"
].quantile(0.95)

print(f"\n95th-percentile threshold: {threshold:,.2f} MW")

# --------------------------------------------------
# 5. Identify high-demand observations
# --------------------------------------------------

development["is_high_demand"] = (
    development["Ontario Demand"] > threshold
)

total_high = int(development["is_high_demand"].sum())

percentage_high = (
    development["is_high_demand"].mean() * 100
)

print("\nHIGH-DEMAND EVENTS")
print("=" * 50)
print("Number of high-demand hours:", total_high)
print(f"Percentage of hours: {percentage_high:.2f}%")

# --------------------------------------------------
# 6. Examine monthly frequency
# --------------------------------------------------

monthly_events = (
    development.groupby("Month")["is_high_demand"]
    .agg(["sum", "count", "mean"])
    .reset_index()
)

monthly_events["percentage"] = (
    monthly_events["mean"] * 100
)

print("\nHIGH-DEMAND EVENTS BY MONTH")
print("=" * 50)

print(
    monthly_events[
        ["Month", "sum", "count", "percentage"]
    ].round(2).to_string(index=False)
)

# --------------------------------------------------
# 7. Plot monthly high-demand frequency
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(
    monthly_events["Month"],
    monthly_events["percentage"]
)

ax.set_title(
    "Frequency of High Electricity Demand by Month\n"
    "Ontario, 2023-2024 Development Data"
)

ax.set_xlabel("Month")
ax.set_ylabel("High-Demand Hours (%)")

ax.set_xticks(range(1, 13))
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

output_path = (
    FIGURE_DIR / "high_demand_monthly_frequency.png"
)

fig.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

print("\nFigure saved to:")
print(output_path)

plt.show()

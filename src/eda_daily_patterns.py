
# GridPulse - Stage 4B.1
# Exploring daily electricity demand patterns

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. Set up project paths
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
# 2. Load the processed data
# --------------------------------------------------

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["Date"]
)

# Retain only actual demand observations
df = df.dropna(subset=["Ontario Demand"]).copy()

# --------------------------------------------------
# 3. Create calendar features
# --------------------------------------------------

# Monday = 0, Sunday = 6
df["day_of_week"] = df["Date"].dt.dayofweek

# Classify observations
df["day_type"] = df["day_of_week"].apply(
    lambda x: "Weekend" if x >= 5 else "Weekday"
)

# --------------------------------------------------
# 4. Calculate average hourly demand
# --------------------------------------------------

hourly_profile = (
    df.groupby(["Hour", "day_type"])["Ontario Demand"]
    .mean()
    .unstack()
)

print("\nAVERAGE HOURLY DEMAND BY DAY TYPE")
print("=" * 55)
print(hourly_profile.round(2).to_string())

# --------------------------------------------------
# 5. Identify the peak hour for each day type
# --------------------------------------------------

for day_type in ["Weekday", "Weekend"]:

    peak_hour = hourly_profile[day_type].idxmax()
    peak_demand = hourly_profile[day_type].max()

    low_hour = hourly_profile[day_type].idxmin()
    low_demand = hourly_profile[day_type].min()

    print(f"\n{day_type.upper()} DEMAND PROFILE")
    print(f"Peak hour ending: {peak_hour}")
    print(f"Peak average demand: {peak_demand:,.2f} MW")
    print(f"Lowest hour ending: {low_hour}")
    print(f"Lowest average demand: {low_demand:,.2f} MW")

# --------------------------------------------------
# 6. Visualize daily demand profiles
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 6))

ax.plot(
    hourly_profile.index,
    hourly_profile["Weekday"],
    marker="o",
    linewidth=2,
    label="Weekday"
)

ax.plot(
    hourly_profile.index,
    hourly_profile["Weekend"],
    marker="s",
    linewidth=2,
    label="Weekend"
)

ax.set_title(
    "Average Hourly Electricity Demand in Ontario\n"
    "Weekdays vs. Weekends (2023–2025)"
)

ax.set_xlabel("Hour Ending")
ax.set_ylabel("Average Electricity Demand (MW)")

ax.set_xticks(range(1, 25))
ax.grid(alpha=0.25)
ax.legend()

fig.tight_layout()

# --------------------------------------------------
# 7. Save the figure
# --------------------------------------------------

output_path = FIGURE_DIR / "weekday_weekend_demand.png"

fig.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

print("\nFigure saved to:")
print(output_path)

plt.show()


# GridPulse - Stage 4C.1
# Monthly electricity demand analysis (2023-2025)

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import calendar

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
# 2. Load the processed dataset
# --------------------------------------------------

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["Date"]
)

# Exclude the explicitly missing observation
df = df.dropna(subset=["Ontario Demand"]).copy()

# --------------------------------------------------
# 3. Create year and month features
# --------------------------------------------------

df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month

# --------------------------------------------------
# 4. Calculate monthly statistics
# --------------------------------------------------

monthly_stats = (
    df.groupby(["Year", "Month"])["Ontario Demand"]
    .agg(["mean", "min", "max", "count"])
    .reset_index()
)

monthly_stats = monthly_stats.rename(
    columns={
        "mean": "Mean_Demand_MW",
        "min": "Minimum_Demand_MW",
        "max": "Maximum_Demand_MW",
        "count": "Observed_Hours"
    }
)

print("\nMONTHLY ELECTRICITY DEMAND STATISTICS")
print("=" * 60)

print(
    monthly_stats.round(2).to_string(index=False)
)

# --------------------------------------------------
# 5. Identify the highest and lowest monthly means
# --------------------------------------------------

highest = monthly_stats.loc[
    monthly_stats["Mean_Demand_MW"].idxmax()
]

lowest = monthly_stats.loc[
    monthly_stats["Mean_Demand_MW"].idxmin()
]

print("\nHIGHEST MONTHLY MEAN")
print(
    f"{int(highest['Year'])}-"
    f"{int(highest['Month']):02d}: "
    f"{highest['Mean_Demand_MW']:,.2f} MW"
)

print("\nLOWEST MONTHLY MEAN")
print(
    f"{int(lowest['Year'])}-"
    f"{int(lowest['Month']):02d}: "
    f"{lowest['Mean_Demand_MW']:,.2f} MW"
)

# --------------------------------------------------
# 6. Prepare data for plotting
# --------------------------------------------------

monthly_profile = monthly_stats.pivot(
    index="Month",
    columns="Year",
    values="Mean_Demand_MW"
)

# --------------------------------------------------
# 7. Plot monthly mean demand by year
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 6))

for year in monthly_profile.columns:

    ax.plot(
        monthly_profile.index,
        monthly_profile[year],
        marker="o",
        linewidth=2,
        label=str(year)
    )

month_labels = [
    calendar.month_abbr[m] for m in range(1, 13)
]

ax.set_xticks(range(1, 13))
ax.set_xticklabels(month_labels)

ax.set_title(
    "Monthly Average Hourly Electricity Demand in Ontario\n"
    "2023-2025"
)

ax.set_xlabel("Month")
ax.set_ylabel("Average Hourly Demand (MW)")
ax.grid(alpha=0.25)
ax.legend(title="Year")

fig.tight_layout()

# --------------------------------------------------
# 8. Save the figure
# --------------------------------------------------

output_path = (
    FIGURE_DIR / "monthly_demand_comparison.png"
)

fig.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

print("\nFigure saved to:")
print(output_path)

plt.show()


# GridPulse - Stage 4A.1
# Exploratory analysis of Ontario electricity demand

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# 1. Define paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ontario_demand_2023_2025.csv"
)

FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load validated data
df = pd.read_csv(
    DATA_PATH,
    parse_dates=["Date"]
)

# 3. Select actual observed demand values
demand = df["Ontario Demand"].dropna()

# 4. Calculate descriptive statistics
print("\nONTARIO ELECTRICITY DEMAND STATISTICS")
print("=" * 45)

print("Observations:", len(demand))
print(f"Mean: {demand.mean():,.2f} MW")
print(f"Median: {demand.median():,.2f} MW")
print(f"Standard deviation: {demand.std():,.2f} MW")
print(f"Minimum: {demand.min():,.0f} MW")
print(f"Maximum: {demand.max():,.0f} MW")
print(f"Skewness: {demand.skew():.4f}")

# 5. Plot demand distribution
fig, ax = plt.subplots(figsize=(10, 6))

ax.hist(
    demand,
    bins=50,
    edgecolor="white",
    alpha=0.85
)

# Mark the mean and median
ax.axvline(
    demand.mean(),
    linestyle="--",
    linewidth=2,
    label=f"Mean: {demand.mean():,.0f} MW"
)

ax.axvline(
    demand.median(),
    linestyle=":",
    linewidth=2,
    label=f"Median: {demand.median():,.0f} MW"
)

ax.set_title(
    "Distribution of Hourly Ontario Electricity Demand\n"
    "2023–2025"
)

ax.set_xlabel("Electricity Demand (MW)")
ax.set_ylabel("Number of Hours")
ax.legend()

ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

# 6. Save portfolio-quality figure
output_path = FIGURE_DIR / "demand_distribution.png"

fig.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

print("\nFigure saved to:")
print(output_path)

plt.show()

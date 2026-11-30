
# GridPulse - Stage 6C.5
# Assess the demand impact of a GFS forecast archive gap

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "ontario_demand_2023_2025.csv"
)

# Exact missing forecast timestamps (UTC)
GAP_START = pd.Timestamp("2023-12-30 00:00:00", tz="UTC")
GAP_END = pd.Timestamp("2024-01-19 11:00:00", tz="UTC")

# Previously established model-training threshold.
HIGH_DEMAND_THRESHOLD = 19221.45

# --------------------------------------------------
# 1. Load IESO demand data
# --------------------------------------------------

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["Date"]
)

df = df[
    df["Date"].dt.year.isin([2023, 2024])
].copy()

df = df.sort_values(
    ["Date", "Hour"]
).reset_index(drop=True)

assert len(df) == 17544

# --------------------------------------------------
# 2. Convert IESO Hour Ending to UTC
# --------------------------------------------------

# IESO fixed EST = UTC-5
# Match weather at the start of each demand interval

df["time_utc"] = (
    df["Date"]
    + pd.to_timedelta(df["Hour"] - 1, unit="h")
    + pd.Timedelta(hours=5)
).dt.tz_localize("UTC")

# --------------------------------------------------
# 3. Mark demand records affected by the forecast gap
# --------------------------------------------------

df["missing_gfs_forecast"] = df["time_utc"].between(
    GAP_START,
    GAP_END,
    inclusive="both"
)

df["Year"] = df["Date"].dt.year

df["high_demand"] = (
    df["Ontario Demand"] > HIGH_DEMAND_THRESHOLD
)

assert df["time_utc"].is_unique

affected = df[df["missing_gfs_forecast"]].copy()

print("\nGRIDPULSE - MISSING FORECAST IMPACT")
print("=" * 65)

print("Demand records:", len(df))
print("Affected demand hours:", len(affected))

print("\nFIRST AFFECTED DEMAND RECORD")
print(
    affected[
        ["Date", "Hour", "time_utc", "Ontario Demand"]
    ].head(1).to_string(index=False)
)

print("\nLAST AFFECTED DEMAND RECORD")
print(
    affected[
        ["Date", "Hour", "time_utc", "Ontario Demand"]
    ].tail(1).to_string(index=False)
)

# --------------------------------------------------
# 4. Count missing records by demand year
# --------------------------------------------------

print("\nAFFECTED DEMAND HOURS BY YEAR")
print("-" * 65)

yearly_counts = df.groupby("Year").agg(
    Total_Hours=("Hour", "size"),
    Affected_Hours=("missing_gfs_forecast", "sum")
)

yearly_counts["Affected_Percent"] = (
    100
    * yearly_counts["Affected_Hours"]
    / yearly_counts["Total_Hours"]
)

print(yearly_counts.round(2).to_string())

# --------------------------------------------------
# 5. Compare demand in affected and unaffected hours
# --------------------------------------------------

summary = (
    df.groupby(["Year", "missing_gfs_forecast"])
    .agg(
        Observations=("Ontario Demand", "size"),
        Mean_Demand_MW=("Ontario Demand", "mean"),
        Maximum_Demand_MW=("Ontario Demand", "max"),
        High_Demand_Hours=("high_demand", "sum")
    )
    .reset_index()
)

summary["High_Demand_Percent"] = (
    100
    * summary["High_Demand_Hours"]
    / summary["Observations"]
)

summary["Forecast_Status"] = summary[
    "missing_gfs_forecast"
].map({
    True: "Affected",
    False: "Unaffected"
})

print("\nDEMAND COMPARISON BY YEAR")
print("-" * 65)

print(
    summary[
        [
            "Year",
            "Forecast_Status",
            "Observations",
            "Mean_Demand_MW",
            "Maximum_Demand_MW",
            "High_Demand_Hours",
            "High_Demand_Percent"
        ]
    ].round(2).to_string(index=False)
)

# --------------------------------------------------
# 6. Validate the expected interval mapping
# --------------------------------------------------

assert len(affected) == 492

assert affected["time_utc"].min() == GAP_START
assert affected["time_utc"].max() == GAP_END

print("\nEXPECTED COVERAGE CHECK")
print("-" * 65)

print(
    "Affected 2023 demand hours:",
    int(yearly_counts.loc[2023, "Affected_Hours"])
)

print(
    "Affected 2024 demand hours:",
    int(yearly_counts.loc[2024, "Affected_Hours"])
)

assert yearly_counts.loc[2023, "Affected_Hours"] == 53
assert yearly_counts.loc[2024, "Affected_Hours"] == 439

print("\nMISSING FORECAST IMPACT AUDIT: PASS")

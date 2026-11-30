
# GridPulse - Stage 6C.8
# Merge archived GFS forecasts with IESO demand
# while preserving unavailable forecast values.

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEMAND_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "ontario_demand_2023_2025.csv"
)

FORECAST_PATH = (
    PROJECT_ROOT / "data" / "raw"
    / "gfs_temperature_forecasts_2023_2024.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "ontario_demand_gfs_forecasts_2023_2024.csv"
)

FORECAST_COLUMN = "gfs_temperature_24h_ahead"

# --------------------------------------------------
# 1. Load demand and forecast datasets
# --------------------------------------------------

demand = pd.read_csv(
    DEMAND_PATH,
    parse_dates=["Date"]
)

demand = demand[
    demand["Date"].dt.year.isin([2023, 2024])
].copy()

demand = demand.sort_values(
    ["Date", "Hour"]
).reset_index(drop=True)

forecast = pd.read_csv(FORECAST_PATH)

forecast["time_utc"] = pd.to_datetime(
    forecast["time_utc"],
    utc=True
)

assert len(demand) == 17544
assert len(forecast) == 17568

assert demand[["Date", "Hour"]].duplicated().sum() == 0
assert forecast["time_utc"].is_unique

# --------------------------------------------------
# 2. Construct IESO UTC interval-start timestamps
# --------------------------------------------------

# IESO market time uses fixed EST (UTC-5).
# HE1 starts at 00:00 EST.
# HE24 starts at 23:00 EST.

assert demand["Hour"].between(1, 24).all()

demand["time_utc"] = (
    demand["Date"]
    + pd.to_timedelta(demand["Hour"] - 1, unit="h")
    + pd.Timedelta(hours=5)
).dt.tz_localize("UTC")

assert demand["time_utc"].is_unique

# --------------------------------------------------
# 3. Left join demand to archived forecasts
# --------------------------------------------------

merged = demand.merge(
    forecast[["time_utc", FORECAST_COLUMN]],
    on="time_utc",
    how="left",
    validate="one_to_one",
    indicator=True
)

print("\nGRIDPULSE - GFS FORECAST DEMAND MERGE")
print("=" * 65)

print("Demand records:", len(demand))
print("Forecast UTC records:", len(forecast))
print("Merged records:", len(merged))

# --------------------------------------------------
# 4. Validate timestamp matching
# --------------------------------------------------

matched_keys = int(
    (merged["_merge"] == "both").sum()
)

unmatched_keys = int(
    (merged["_merge"] == "left_only").sum()
)

print("\nTIMESTAMP MATCHING")
print("-" * 65)

print("Matched timestamps:", matched_keys)
print("Unmatched timestamps:", unmatched_keys)

assert len(merged) == 17544
assert matched_keys == 17544
assert unmatched_keys == 0

assert merged["Date"].equals(demand["Date"])
assert merged["Hour"].equals(demand["Hour"])

pd.testing.assert_series_equal(
    merged["Ontario Demand"],
    demand["Ontario Demand"]
)

assert not merged[["Date", "Hour"]].duplicated().any()

print("Demand records preserved: PASS")
print("Demand values preserved: PASS")
print("Timestamp matching: PASS")

# --------------------------------------------------
# 5. Identify forecast availability
# --------------------------------------------------

merged["gfs_forecast_available"] = (
    merged[FORECAST_COLUMN].notna()
)

available_count = int(
    merged["gfs_forecast_available"].sum()
)

missing_count = int(
    (~merged["gfs_forecast_available"]).sum()
)

print("\nFORECAST AVAILABILITY")
print("-" * 65)

print("Available forecasts:", available_count)
print("Missing forecasts:", missing_count)

assert available_count == 17052
assert missing_count == 492

# --------------------------------------------------
# 6. Verify the exact missing interval
# --------------------------------------------------

GAP_START = pd.Timestamp(
    "2023-12-30 00:00:00+00:00"
)

GAP_END = pd.Timestamp(
    "2024-01-19 11:00:00+00:00"
)

expected_missing = merged["time_utc"].between(
    GAP_START,
    GAP_END,
    inclusive="both"
)

actual_missing = ~merged["gfs_forecast_available"]

assert actual_missing.equals(expected_missing)

missing_rows = merged[actual_missing]

print("\nMISSING FORECAST INTERVAL")
print("-" * 65)

print("First missing UTC:", missing_rows["time_utc"].min())
print("Last missing UTC:", missing_rows["time_utc"].max())

print("\nMISSING FORECASTS BY DEMAND YEAR")

missing_by_year = (
    missing_rows["Date"].dt.year
    .value_counts()
    .sort_index()
)

print(missing_by_year.to_string())

assert missing_by_year.loc[2023] == 53
assert missing_by_year.loc[2024] == 439

print("\nMissing forecast interval: PASS")

# --------------------------------------------------
# 7. Engineer forecast-based temperature features
# --------------------------------------------------

# These transformations use archived FORECAST
# temperatures, not future realized temperatures.

BASE_TEMPERATURE = 18.0

temperature = merged[FORECAST_COLUMN]

merged["gfs_heating_degree_hour_18"] = (
    BASE_TEMPERATURE - temperature
).clip(lower=0)

merged["gfs_cooling_degree_hour_18"] = (
    temperature - BASE_TEMPERATURE
).clip(lower=0)

weather_features = [
    FORECAST_COLUMN,
    "gfs_heating_degree_hour_18",
    "gfs_cooling_degree_hour_18"
]

assert (
    merged[weather_features].isna().all(axis=1)
    == actual_missing
).all()

assert (
    merged.loc[
        merged["gfs_forecast_available"],
        weather_features
    ].notna().all().all()
)

print("\nFORECAST FEATURE VALIDATION: PASS")

# --------------------------------------------------
# 8. Save without modifying source datasets
# --------------------------------------------------

merged = merged.drop(columns=["_merge"])

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

merged.to_csv(OUTPUT_PATH, index=False)

# --------------------------------------------------
# 9. Validate the saved CSV
# --------------------------------------------------

reloaded = pd.read_csv(OUTPUT_PATH)

assert len(reloaded) == 17544

assert reloaded[FORECAST_COLUMN].notna().sum() == 17052

assert reloaded[FORECAST_COLUMN].isna().sum() == 492

assert reloaded[
    ["Date", "Hour"]
].duplicated().sum() == 0

print("\nSAVED DATASET VALIDATION: PASS")

print("\nFIRST FIVE MERGED RECORDS")
print(
    merged[
        [
            "Date",
            "Hour",
            "Ontario Demand",
            "time_utc",
            FORECAST_COLUMN,
            "gfs_forecast_available",
            "gfs_heating_degree_hour_18",
            "gfs_cooling_degree_hour_18"
        ]
    ].head().to_string(index=False)
)

print("\nOutput file:")
print(OUTPUT_PATH)

print("\nALL GFS-DEMAND MERGE CHECKS PASSED")

# GridPulse - Stage 7A.4
# Merge 2025 IESO demand with archived GFS forecasts.
# Preserve the missing IESO demand observation.
#
# No model training or test predictions.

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
    / "gfs_temperature_forecasts_2025.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "ontario_demand_gfs_2025.csv"
)

FORECAST_COLUMN = "gfs_temperature_24h_ahead"

print("\nGRIDPULSE - 2025 GFS-DEMAND TEST MERGE")
print("=" * 70)

# --------------------------------------------------
# 1. Load 2025 demand
# --------------------------------------------------

demand_all = pd.read_csv(
    DEMAND_PATH,
    parse_dates=["Date"]
)

demand = demand_all.loc[
    demand_all["Date"].dt.year == 2025
].copy()

demand = demand.sort_values(
    ["Date", "Hour"]
).reset_index(drop=True)

assert len(demand) == 8760

assert not demand[
    ["Date", "Hour"]
].duplicated().any()

assert demand["Hour"].between(1, 24).all()

demand["Ontario Demand"] = pd.to_numeric(
    demand["Ontario Demand"],
    errors="coerce"
)

# Read the existing missing-source indicator.
assert "is_missing_source_record" in demand.columns

missing_source = (
    demand["is_missing_source_record"]
    .astype(str)
    .str.strip()
    .str.lower()
    .eq("true")
)

missing_target = demand[
    "Ontario Demand"
].isna()

assert int(missing_source.sum()) == 1
assert int(missing_target.sum()) == 1

# The missing-source flag and missing target
# must identify the same original IESO record.
assert missing_source.equals(missing_target)

expected_gap = (
    demand["Date"].eq(pd.Timestamp("2025-05-01"))
    & demand["Hour"].eq(1)
)

assert missing_target.equals(expected_gap)

print("\nIESO DEMAND VALIDATION")
print("-" * 70)

print("2025 demand positions:", len(demand))
print("Observed demand values:", int((~missing_target).sum()))
print("Missing demand values:", int(missing_target.sum()))

print("\nMissing demand record:")
print(
    demand.loc[
        missing_target,
        ["Date", "Hour", "Ontario Demand"]
    ].to_string(index=False)
)

print("\nIESO SOURCE GAP VALIDATION: PASS")

# --------------------------------------------------
# 2. Load GFS forecasts
# --------------------------------------------------

forecast = pd.read_csv(FORECAST_PATH)

forecast["time_utc"] = pd.to_datetime(
    forecast["time_utc"],
    utc=True
)

forecast[FORECAST_COLUMN] = pd.to_numeric(
    forecast[FORECAST_COLUMN],
    errors="coerce"
)

assert len(forecast) == 8784
assert forecast["time_utc"].is_unique
assert forecast[FORECAST_COLUMN].notna().all()

print("\nFORECAST SOURCE VALIDATION: PASS")

# --------------------------------------------------
# 3. Construct IESO UTC interval-start timestamps
# --------------------------------------------------

# IESO uses fixed EST (UTC-5).
# HE1 starts at 00:00 EST.
# HE24 starts at 23:00 EST.

demand["time_utc"] = (
    demand["Date"]
    + pd.to_timedelta(
        demand["Hour"] - 1,
        unit="h"
    )
    + pd.Timedelta(hours=5)
).dt.tz_localize("UTC")

assert demand["time_utc"].is_unique

assert demand["time_utc"].min() == pd.Timestamp(
    "2025-01-01 05:00:00+00:00"
)

assert demand["time_utc"].max() == pd.Timestamp(
    "2026-01-01 04:00:00+00:00"
)

# --------------------------------------------------
# 4. Merge without losing demand observations
# --------------------------------------------------

merged = demand.merge(
    forecast[["time_utc", FORECAST_COLUMN]],
    on="time_utc",
    how="left",
    validate="one_to_one",
    indicator=True
)

assert len(merged) == 8760

matched = int(
    (merged["_merge"] == "both").sum()
)

unmatched = int(
    (merged["_merge"] == "left_only").sum()
)

assert matched == 8760
assert unmatched == 0

# Preserve demand targets exactly.
pd.testing.assert_series_equal(
    merged["Ontario Demand"],
    demand["Ontario Demand"]
)

assert (
    merged["Ontario Demand"].isna()
    .equals(missing_target)
)

print("\nTIMESTAMP MERGE")
print("-" * 70)

print("Matched timestamps:", matched)
print("Unmatched timestamps:", unmatched)

print("\nDEMAND PRESERVATION: PASS")

merged = merged.drop(columns=["_merge"])

# --------------------------------------------------
# 5. Preserve forecast availability
# --------------------------------------------------

merged["gfs_forecast_available"] = (
    merged[FORECAST_COLUMN].notna()
)

available = int(
    merged["gfs_forecast_available"].sum()
)

assert available == 8760

# --------------------------------------------------
# 6. Reproduce frozen model's weather features
# --------------------------------------------------

BASE_TEMPERATURE = 18.0

temperature = merged[FORECAST_COLUMN]

merged["gfs_heating_degree_hour_18"] = (
    BASE_TEMPERATURE - temperature
).clip(lower=0)

merged["gfs_cooling_degree_hour_18"] = (
    temperature - BASE_TEMPERATURE
).clip(lower=0)

winter = merged["Date"].dt.month.isin(
    [12, 1, 2]
).astype(int)

merged["winter_heating_degree_hour_18"] = (
    winter * merged["gfs_heating_degree_hour_18"]
)

weather_features = [
    "gfs_heating_degree_hour_18",
    "gfs_cooling_degree_hour_18",
    "winter_heating_degree_hour_18"
]

assert merged[weather_features].notna().all().all()

# The one missing demand target must remain missing,
# despite its weather forecast being present.
assert merged.loc[
    expected_gap,
    "Ontario Demand"
].isna().all()

assert merged.loc[
    expected_gap,
    "gfs_forecast_available"
].all()

print("\n2025 WEATHER FEATURE VALIDATION")
print("-" * 70)

print("Available GFS forecasts:", available)
print("Missing GFS forecasts:", 8760 - available)

print("Heating feature missing:", int(
    merged["gfs_heating_degree_hour_18"].isna().sum()
))

print("Cooling feature missing:", int(
    merged["gfs_cooling_degree_hour_18"].isna().sum()
))

print("Winter interaction missing:", int(
    merged["winter_heating_degree_hour_18"].isna().sum()
))

print("\nWEATHER FEATURE VALIDATION: PASS")

# --------------------------------------------------
# 7. Save without deleting or imputing demand
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

merged.to_csv(OUTPUT_PATH, index=False)

# --------------------------------------------------
# 8. Reload and validate the saved dataset
# --------------------------------------------------

reloaded = pd.read_csv(OUTPUT_PATH)

assert len(reloaded) == 8760

assert reloaded["Ontario Demand"].notna().sum() == 8759

assert reloaded["Ontario Demand"].isna().sum() == 1

assert reloaded[FORECAST_COLUMN].notna().sum() == 8760

assert not reloaded[
    ["Date", "Hour"]
].duplicated().any()

print("\nFINAL 2025 TEST MERGE SUMMARY")
print("-" * 70)

print("Total demand positions:", len(reloaded))
print("Observed demand targets:", int(
    reloaded["Ontario Demand"].notna().sum()
))
print("Missing demand targets:", int(
    reloaded["Ontario Demand"].isna().sum()
))
print("Available weather forecasts:", int(
    reloaded[FORECAST_COLUMN].notna().sum()
))

print("\nMISSING DEMAND RECORD AFTER MERGE")
print(
    merged.loc[
        expected_gap,
        [
            "Date",
            "Hour",
            "Ontario Demand",
            "time_utc",
            FORECAST_COLUMN,
            "gfs_forecast_available"
        ]
    ].to_string(index=False)
)

print("\nSAVED DATASET VALIDATION: PASS")

print("\nOutput file:")
print(OUTPUT_PATH)

print("\n2025 demand-weather merge complete.")

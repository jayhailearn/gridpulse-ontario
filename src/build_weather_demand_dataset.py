
# GridPulse - Stage 6B.1
# Build and validate the weather-demand analytical dataset

from pathlib import Path
import pandas as pd

# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEMAND_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ontario_demand_2023_2025.csv"
)

WEATHER_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "toronto_weather_2023_2025_boundary.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ontario_demand_weather_2023_2024.csv"
)

# --------------------------------------------------
# 2. Load source datasets
# --------------------------------------------------

demand = pd.read_csv(
    DEMAND_PATH,
    parse_dates=["Date"]
)

weather = pd.read_csv(WEATHER_PATH)

weather["time_utc"] = pd.to_datetime(
    weather["time_utc"],
    utc=True
)

# Restrict electricity demand to development years
demand = demand[
    demand["Date"].dt.year.isin([2023, 2024])
].copy()

demand = demand.sort_values(
    ["Date", "Hour"]
).reset_index(drop=True)

# --------------------------------------------------
# 3. Construct UTC timestamps for IESO intervals
# --------------------------------------------------

# IESO market time uses fixed EST (UTC-5).
# Hour Ending 1 begins at 00:00 EST.
#
# Match weather at the start of each interval.

assert demand["Hour"].between(1, 24).all()

interval_start_est = (
    demand["Date"]
    + pd.to_timedelta(demand["Hour"] - 1, unit="h")
)

demand["time_utc"] = (
    interval_start_est + pd.Timedelta(hours=5)
).dt.tz_localize("UTC")

# --------------------------------------------------
# 4. Check join-key uniqueness
# --------------------------------------------------

assert len(demand) == 17544

assert demand["time_utc"].is_unique
assert weather["time_utc"].is_unique

assert not demand[["Date", "Hour"]].duplicated().any()

print("\nGRIDPULSE - WEATHER DEMAND MERGE")
print("=" * 60)

print("Demand records:", len(demand))
print("Weather records:", len(weather))

# --------------------------------------------------
# 5. Perform the left join
# --------------------------------------------------

merged = demand.merge(
    weather[
        [
            "time_utc",
            "temperature_2m",
            "relative_humidity_2m"
        ]
    ],
    on="time_utc",
    how="left",
    validate="one_to_one",
    indicator=True
)

# --------------------------------------------------
# 6. Validate merge coverage
# --------------------------------------------------

matched = int(
    (merged["_merge"] == "both").sum()
)

unmatched = int(
    (merged["_merge"] == "left_only").sum()
)

print("\nMERGE COVERAGE")
print("-" * 60)

print("Merged records:", len(merged))
print("Matched records:", matched)
print("Unmatched records:", unmatched)

assert len(merged) == len(demand)
assert matched == 17544
assert unmatched == 0

assert merged["Date"].equals(demand["Date"])
assert merged["Hour"].equals(demand["Hour"])

assert not merged[["Date", "Hour"]].duplicated().any()

print("Row count and keys: PASS")
print("Timestamp coverage: PASS")

# --------------------------------------------------
# 7. Validate demand and weather values
# --------------------------------------------------

assert merged["Ontario Demand"].notna().all()

weather_columns = [
    "temperature_2m",
    "relative_humidity_2m"
]

assert merged[weather_columns].notna().all().all()

assert merged["relative_humidity_2m"].between(
    0, 100
).all()

# Confirm source demand values were preserved
pd.testing.assert_series_equal(
    merged["Ontario Demand"],
    demand["Ontario Demand"],
    check_names=True
)

print("Demand values preserved: PASS")
print("Weather completeness: PASS")
print("Humidity bounds: PASS")

# --------------------------------------------------
# 8. Remove merge diagnostic column
# --------------------------------------------------

merged = merged.drop(columns=["_merge"])

# --------------------------------------------------
# 9. Examine selected records
# --------------------------------------------------

print("\nFIRST FIVE MERGED RECORDS")

print(
    merged[
        [
            "Date",
            "Hour",
            "time_utc",
            "Ontario Demand",
            "temperature_2m",
            "relative_humidity_2m"
        ]
    ].head().to_string(index=False)
)

print("\nSAMPLE: JANUARY 10, 2024 - HE18")

sample = merged[
    (merged["Date"] == "2024-01-10")
    & (merged["Hour"] == 18)
]

assert len(sample) == 1

assert sample["time_utc"].iloc[0] == pd.Timestamp(
    "2024-01-10 22:00:00+00:00"
)

print(
    sample[
        [
            "Date",
            "Hour",
            "time_utc",
            "Ontario Demand",
            "temperature_2m",
            "relative_humidity_2m"
        ]
    ].to_string(index=False)
)

# --------------------------------------------------
# 10. Save and verify the processed output
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

merged.to_csv(OUTPUT_PATH, index=False)

reloaded = pd.read_csv(OUTPUT_PATH)

assert len(reloaded) == 17544

assert reloaded[
    ["temperature_2m", "relative_humidity_2m"]
].notna().all().all()

print("\nSAVED DATASET VALIDATION: PASS")

print("\nOutput file:")
print(OUTPUT_PATH)

print("\nALL MERGE VALIDATION CHECKS PASSED")

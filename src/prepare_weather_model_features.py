
# GridPulse - Stage 6C.9
# Prepare a controlled demand-only vs weather-aware
# modelling dataset.

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEMAND_FEATURES_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "demand_features_2023_2024_lag48.csv"
)

WEATHER_FEATURES_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "ontario_demand_gfs_forecasts_2023_2024.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "weather_model_features_2023_2024.csv"
)

TARGET = "Ontario Demand"

DEMAND_FEATURES = [
    "Hour",
    "day_of_week",
    "month",
    "demand_lag_24",
    "demand_lag_48",
    "demand_lag_168",
    "previous_day_mean"
]

WEATHER_FEATURES = [
    "gfs_heating_degree_hour_18",
    "gfs_cooling_degree_hour_18"
]

# --------------------------------------------------
# 1. Load datasets
# --------------------------------------------------

demand = pd.read_csv(
    DEMAND_FEATURES_PATH,
    parse_dates=["Date"]
)

weather = pd.read_csv(
    WEATHER_FEATURES_PATH,
    parse_dates=["Date"]
)

assert len(demand) == 17544
assert len(weather) == 17544

KEYS = ["Date", "Hour"]

assert not demand.duplicated(KEYS).any()
assert not weather.duplicated(KEYS).any()

# --------------------------------------------------
# 2. Select weather information for the join
# --------------------------------------------------

weather_columns = KEYS + [
    TARGET,
    "gfs_temperature_24h_ahead",
    "gfs_heating_degree_hour_18",
    "gfs_cooling_degree_hour_18",
    "gfs_forecast_available"
]

weather_subset = weather[
    weather_columns
].copy()

# Rename the duplicate target temporarily
# so we can verify that it is preserved.
weather_subset = weather_subset.rename(
    columns={TARGET: "weather_file_demand"}
)

# --------------------------------------------------
# 3. Merge using Date and Hour
# --------------------------------------------------

merged = demand.merge(
    weather_subset,
    on=KEYS,
    how="left",
    validate="one_to_one",
    indicator=True
)

print("\nGRIDPULSE - CONTROLLED WEATHER FEATURES")
print("=" * 65)

print("Demand feature rows:", len(demand))
print("Weather feature rows:", len(weather))
print("Merged rows:", len(merged))

assert len(merged) == 17544

assert (merged["_merge"] == "both").all()

assert not merged.duplicated(KEYS).any()

# Verify target values agree across files
assert np.allclose(
    merged[TARGET],
    merged["weather_file_demand"],
    equal_nan=True
)

merged = merged.drop(
    columns=["_merge", "weather_file_demand"]
)

print("One-to-one merge: PASS")
print("Demand target consistency: PASS")

# --------------------------------------------------
# 4. Define modelling eligibility
# --------------------------------------------------

# Required historical demand predictors
demand_complete = merged[
    DEMAND_FEATURES
].notna().all(axis=1)

# Required archived GFS forecast predictors
weather_complete = merged[
    WEATHER_FEATURES
].notna().all(axis=1)

target_complete = merged[TARGET].notna()

# Both models must use the same eligible rows.
merged["eligible_for_weather_model"] = (
    demand_complete
    & weather_complete
    & target_complete
)

# --------------------------------------------------
# 5. Validate forecast availability
# --------------------------------------------------

available = (
    merged["gfs_forecast_available"]
    .astype(str)
    .str.lower()
    .eq("true")
)

assert available.equals(weather_complete)

assert int((~weather_complete).sum()) == 492

print("\nFORECAST AVAILABILITY")
print("-" * 65)

print("Available weather rows:", int(available.sum()))
print("Missing weather rows:", int((~available).sum()))

# --------------------------------------------------
# 6. Report chronological modelling splits
# --------------------------------------------------

merged["Year"] = merged["Date"].dt.year

print("\nMODELLING ELIGIBILITY BY YEAR")
print("-" * 65)

for year in [2023, 2024]:

    subset = merged[
        merged["Year"] == year
    ]

    eligible = subset[
        subset["eligible_for_weather_model"]
    ]

    print(f"\nYear: {year}")
    print("Total records:", len(subset))

    print(
        "Missing weather:",
        int((~weather_complete.loc[subset.index]).sum())
    )

    print(
        "Eligible model records:",
        len(eligible)
    )

    print(
        "Excluded from modelling:",
        len(subset) - len(eligible)
    )

# --------------------------------------------------
# 7. Verify expected observation counts
# --------------------------------------------------

train = merged[
    (merged["Year"] == 2023)
    & merged["eligible_for_weather_model"]
].copy()

validation = merged[
    (merged["Year"] == 2024)
    & merged["eligible_for_weather_model"]
].copy()

# 2023: 8592 lag-complete rows minus 53 missing
# archived GFS forecast hours.
assert len(train) == 8539

# 2024: 8784 rows minus 439 missing forecasts.
assert len(validation) == 8345

assert train["Date"].max() < validation["Date"].min()

model_columns = (
    DEMAND_FEATURES
    + WEATHER_FEATURES
    + [TARGET]
)

assert train[model_columns].notna().all().all()
assert validation[model_columns].notna().all().all()

print("\nCONTROLLED COMPARISON")
print("-" * 65)

print("Training observations:", len(train))
print("Validation observations:", len(validation))
print("Training year:", 2023)
print("Validation year:", 2024)

print("\nCHRONOLOGICAL SPLIT: PASS")
print("COMPLETE MODEL FEATURES: PASS")

# --------------------------------------------------
# 8. Save all rows, including ineligible ones
# --------------------------------------------------

merged = merged.drop(columns=["Year"])

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

merged.to_csv(OUTPUT_PATH, index=False)

reloaded = pd.read_csv(OUTPUT_PATH)

assert len(reloaded) == 17544

assert (
    reloaded["eligible_for_weather_model"]
    .astype(str)
    .str.lower()
    .eq("true")
    .sum()
    == 16884
)

print("\nSAVED DATASET VALIDATION: PASS")

print("\nSaved to:")
print(OUTPUT_PATH)

print("\nControlled feature preparation complete.")

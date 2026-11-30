
# GridPulse - Stage 7A.5
# Construct 2025 historical-demand and calendar features.
#
# Reproduce and verify the 2024 development definitions.
# Do not load the frozen model or calculate test metrics.

from pathlib import Path
import json
import numpy as np
import pandas as pd
import holidays

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"

HISTORY_PATH = PROCESSED / "ontario_demand_2023_2025.csv"
REFERENCE_PATH = (
    PROCESSED / "demand_features_2023_2024_lag48.csv"
)
WEATHER_PATH = PROCESSED / "ontario_demand_gfs_2025.csv"
METADATA_PATH = (
    ROOT / "models"
    / "ridge_gfs_winter_interaction_v1.json"
)
OUTPUT_PATH = PROCESSED / "ontario_test_features_2025.csv"

KEYS = ["Date", "Hour"]
TARGET = "Ontario Demand"

print("\nGRIDPULSE - 2025 TEST FEATURE PREPARATION")
print("=" * 70)

# --------------------------------------------------
# 1. Load the complete historical timeline
# --------------------------------------------------

history = pd.read_csv(
    HISTORY_PATH,
    parse_dates=["Date"]
)

history = history.sort_values(KEYS).reset_index(drop=True)
history[TARGET] = pd.to_numeric(
    history[TARGET], errors="coerce"
)

assert len(history) == 26304
assert not history.duplicated(KEYS).any()

expected_dates = pd.date_range(
    "2023-01-01", "2025-12-31", freq="D"
)
expected_grid = pd.MultiIndex.from_product(
    [expected_dates, range(1, 25)],
    names=KEYS
)

actual_grid = pd.MultiIndex.from_frame(history[KEYS])
assert actual_grid.equals(expected_grid)

print("Historical hourly timeline: PASS")

# --------------------------------------------------
# 2. Create demand lags on the complete timeline
# --------------------------------------------------

for hours in [24, 48, 168]:
    history[f"demand_lag_{hours}"] = (
        history[TARGET].shift(hours)
    )

history["day_of_week"] = history["Date"].dt.day_of_week
history["month"] = history["Date"].dt.month

# --------------------------------------------------
# 3. Construct possible previous_day_mean definitions
#    and identify the one used in development.
# --------------------------------------------------

# Candidate A: previous calendar day's mean.
# A day is complete only when all 24 readings exist.
daily_stats = history.groupby("Date")[TARGET].agg(
    ["mean", "count"]
)

complete_daily_mean = daily_stats["mean"].where(
    daily_stats["count"] == 24
)

previous_date = history["Date"] - pd.Timedelta(days=1)

history["candidate_calendar_day"] = (
    previous_date.map(complete_daily_mean)
)

# Candidate B: preceding 24 consecutive hours.
history["candidate_trailing_24"] = (
    history[TARGET]
    .shift(1)
    .rolling(24, min_periods=24)
    .mean()
)

# Candidate C: rolling average of lagged demand,
# with at least one observation available.
history["candidate_lag24_rolling"] = (
    history[TARGET]
    .shift(24)
    .rolling(24, min_periods=1)
    .mean()
)

# --------------------------------------------------
# 4. Compare candidates against the saved 2024
#    feature dataset (not 2025 test performance).
# --------------------------------------------------

reference = pd.read_csv(
    REFERENCE_PATH,
    parse_dates=["Date"]
)

reference = reference.loc[
    reference["Date"].dt.year == 2024
].copy()

audit = history.loc[
    history["Date"].dt.year == 2024
].merge(
    reference[
        KEYS + [
            TARGET,
            "demand_lag_24",
            "demand_lag_48",
            "demand_lag_168",
            "previous_day_mean"
        ]
    ],
    on=KEYS,
    how="inner",
    validate="one_to_one",
    suffixes=("_reconstructed", "_reference")
)

assert len(audit) == 8784

print("\n2024 DEVELOPMENT FEATURE REPRODUCTION")
print("-" * 70)

for column in [
    TARGET,
    "demand_lag_24",
    "demand_lag_48",
    "demand_lag_168"
]:
    original = audit[f"{column}_reference"].to_numpy()
    recreated = audit[f"{column}_reconstructed"].to_numpy()

    assert np.allclose(
        original, recreated,
        rtol=1e-8, atol=1e-5,
        equal_nan=True
    ), f"Feature definition mismatch: {column}"

    print(f"{column}: PASS")

candidates = [
    "candidate_calendar_day",
    "candidate_trailing_24",
    "candidate_lag24_rolling"
]

matches = []

for candidate in candidates:
    same = np.allclose(
        audit["previous_day_mean"].to_numpy(),
        audit[candidate].to_numpy(),
        rtol=1e-8,
        atol=1e-5,
        equal_nan=True
    )

    print(f"{candidate}: {'MATCH' if same else 'NO MATCH'}")

    if same:
        matches.append(candidate)

# Do not silently choose a definition that
# disagrees with our original development features.
if len(matches) != 1:
    raise ValueError(
        "Could not uniquely reproduce previous_day_mean. "
        f"Matching candidates: {matches}. "
        "Inspect the original feature-engineering script "
        "before preparing test predictions."
    )

selected = matches[0]

history["previous_day_mean"] = history[selected]

print("\nVerified previous_day_mean definition:", selected)
print("2024 FEATURE REPRODUCTION: PASS")

# --------------------------------------------------
# 5. Select 2025 historical features
# --------------------------------------------------

feature_columns = [
    "day_of_week",
    "month",
    "demand_lag_24",
    "demand_lag_48",
    "demand_lag_168",
    "previous_day_mean"
]

history_2025 = history.loc[
    history["Date"].dt.year == 2025,
    KEYS + feature_columns
].copy()

assert len(history_2025) == 8760

# --------------------------------------------------
# 6. Join to the validated 2025 demand-weather data
# --------------------------------------------------

weather = pd.read_csv(
    WEATHER_PATH,
    parse_dates=["Date"]
)

assert len(weather) == 8760
assert not weather.duplicated(KEYS).any()

merged = weather.merge(
    history_2025,
    on=KEYS,
    how="left",
    validate="one_to_one",
    indicator=True
)

assert len(merged) == 8760
assert merged["_merge"].eq("both").all()

merged = merged.drop(columns="_merge")

# --------------------------------------------------
# 7. Recreate Ontario holiday feature
# --------------------------------------------------

ontario_holidays = holidays.country_holidays(
    "CA",
    subdiv="ON",
    years=[2025]
)

merged["is_holiday"] = (
    merged["Date"].dt.date
    .map(lambda date: int(date in ontario_holidays))
)

# --------------------------------------------------
# 8. Validate the cross-year lag boundary
# --------------------------------------------------

first = merged.loc[
    (merged["Date"] == "2025-01-01")
    & (merged["Hour"] == 1)
].iloc[0]

last_2024_he1 = history.loc[
    (history["Date"] == "2024-12-31")
    & (history["Hour"] == 1),
    TARGET
].iloc[0]

assert np.isclose(
    first["demand_lag_24"],
    last_2024_he1
)

print("\nCROSS-YEAR LAG VALIDATION: PASS")

# --------------------------------------------------
# 9. Validate missing demand and its lag effects
# --------------------------------------------------

missing_target = merged[TARGET].isna()

assert missing_target.sum() == 1

gap = (
    merged["Date"].eq(pd.Timestamp("2025-05-01"))
    & merged["Hour"].eq(1)
)

assert missing_target.equals(gap)

expected_missing_lags = {
    "demand_lag_24": "2025-05-02",
    "demand_lag_48": "2025-05-03",
    "demand_lag_168": "2025-05-08"
}

for column, date_string in expected_missing_lags.items():

    affected = (
        merged["Date"].eq(pd.Timestamp(date_string))
        & merged["Hour"].eq(1)
    )

    assert merged.loc[affected, column].isna().all()
    assert merged[column].isna().sum() == 1

print("\nMISSING-VALUE PROPAGATION")
print("-" * 70)
print("Missing observed targets:", int(missing_target.sum()))

for column in [
    "demand_lag_24",
    "demand_lag_48",
    "demand_lag_168",
    "previous_day_mean"
]:
    print(
        f"{column}: "
        f"{int(merged[column].isna().sum())} missing"
    )

print("MISSING LAG VALIDATION: PASS")

# --------------------------------------------------
# 10. Validate frozen model feature specification
# --------------------------------------------------

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)

model_features = metadata["feature_order"]

assert len(model_features) == len(set(model_features))
assert set(model_features).issubset(merged.columns)
assert metadata["training_year"] == 2023
assert metadata["validation_year"] == 2024

# A test row needs a real observed target
# and all required model features.
merged["eligible_for_test"] = (
    merged[TARGET].notna()
    & merged[model_features].notna().all(axis=1)
)

eligible_count = int(merged["eligible_for_test"].sum())
excluded_count = len(merged) - eligible_count

print("\n2025 TEST ELIGIBILITY")
print("-" * 70)
print("Total hourly positions:", len(merged))
print("Observed demand targets:", int((~missing_target).sum()))
print("Eligible test observations:", eligible_count)
print("Excluded test observations:", excluded_count)
print("Weather forecasts available:",
      int(merged["gfs_forecast_available"].sum()))

assert eligible_count + excluded_count == 8760
assert not merged.loc[
    merged["eligible_for_test"],
    model_features + [TARGET]
].isna().any().any()

# --------------------------------------------------
# 11. Save and reload, without making predictions
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
merged.to_csv(OUTPUT_PATH, index=False)

reloaded = pd.read_csv(OUTPUT_PATH)

assert len(reloaded) == 8760
assert reloaded[TARGET].isna().sum() == 1

reloaded_eligible = (
    reloaded["eligible_for_test"]
    .astype(str).str.lower().eq("true")
)

assert reloaded_eligible.sum() == eligible_count

print("\nSAVED 2025 FEATURE DATASET: PASS")
print("Output file:", OUTPUT_PATH)

print("\n2025 test feature preparation complete.")
print("No model predictions or test metrics calculated.")

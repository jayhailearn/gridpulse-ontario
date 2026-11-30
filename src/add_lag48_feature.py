
# GridPulse - Stage 5D.1
# Add and validate a two-day demand lag

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FEATURE_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "demand_features_2023_2024.csv"
)

SOURCE_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "ontario_demand_2023_2025.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "demand_features_2023_2024_lag48.csv"
)

# 1. Load existing features and source demand
features = pd.read_csv(
    FEATURE_PATH, parse_dates=["Date"]
)

source = pd.read_csv(
    SOURCE_PATH, parse_dates=["Date"]
)

source = source[
    source["Date"].dt.year <= 2024
].copy()

# 2. Prepare a lookup for two days earlier
history = source[
    ["Date", "Hour", "Ontario Demand"]
].copy()

# Move the historical date forward two days
# to match the date we want to predict
history["Date"] += pd.Timedelta(days=2)

history = history.rename(
    columns={"Ontario Demand": "demand_lag_48"}
)

# 3. Merge by date and hour
features = features.merge(
    history,
    on=["Date", "Hour"],
    how="left",
    validate="one_to_one"
)

# 4. Independent check against source values
source_lookup = source.set_index(
    ["Date", "Hour"]
)["Ontario Demand"]

sample = features[
    (features["Date"] == "2024-01-10")
    & (features["Hour"] == 18)
].iloc[0]

expected = source_lookup.loc[
    (pd.Timestamp("2024-01-08"), 18)
]

assert sample["demand_lag_48"] == expected

# 5. Validate coverage and missing positions
assert len(features) == 17544

assert not features[
    ["Date", "Hour"]
].duplicated().any()

assert features["demand_lag_48"].isna().sum() == 48

assert features.loc[
    features["Date"].dt.year == 2024,
    "demand_lag_48"
].notna().all()

# 6. Save the expanded feature dataset
features.to_csv(OUTPUT_PATH, index=False)

print("\nGRIDPULSE - LAG 48 FEATURE")
print("=" * 55)

print("Total observations:", len(features))
print(
    "Missing lag-48 values:",
    features["demand_lag_48"].isna().sum()
)

print("\nJANUARY 10, 2024 - HE18")
print("Target date:", sample["Date"].date())
print("Reference date: 2024-01-08")
print("Expected demand:", expected)
print("Lag-48 feature:", sample["demand_lag_48"])

print("\nFEATURE VALIDATION: PASS")
print("\nSaved to:")
print(OUTPUT_PATH)

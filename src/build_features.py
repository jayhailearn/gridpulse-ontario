
# GridPulse - Stage 5B.1
# Build initial leakage-safe forecasting features

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ontario_demand_2023_2025.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "demand_features_2023_2024.csv"
)

# 1. Load the validated dataset
df = pd.read_csv(
    DATA_PATH,
    parse_dates=["Date"]
)

# 2. Restrict to development years
df = df[df["Date"].dt.year <= 2024].copy()

df = df.sort_values(
    ["Date", "Hour"]
).reset_index(drop=True)

assert not df[["Date", "Hour"]].duplicated().any()

# 3. Calendar features
df["day_of_week"] = df["Date"].dt.day_of_week
df["month"] = df["Date"].dt.month

# 4. Historical demand features
# One day and seven days earlier, same hour
df["demand_lag_24"] = (
    df["Ontario Demand"].shift(24)
)

df["demand_lag_168"] = (
    df["Ontario Demand"].shift(168)
)

# 5. Previous-day average demand
daily_mean = (
    df.groupby("Date", as_index=False)["Ontario Demand"]
    .mean()
)

daily_mean["Date"] += pd.Timedelta(days=1)

daily_mean = daily_mean.rename(
    columns={
        "Ontario Demand": "previous_day_mean"
    }
)

df = df.merge(
    daily_mean,
    on="Date",
    how="left",
    validate="many_to_one"
)

# 6. Select output columns
feature_columns = [
    "Date",
    "Hour",
    "day_of_week",
    "month",
    "demand_lag_24",
    "demand_lag_168",
    "previous_day_mean",
    "Ontario Demand"
]

features = df[feature_columns].copy()

# 7. Validate the feature dataset
assert len(features) == 17544

assert not features[
    ["Date", "Hour"]
].duplicated().any()

# 8. Save features
features.to_csv(OUTPUT_PATH, index=False)

print("\nGRIDPULSE FEATURE ENGINEERING")
print("=" * 55)

print("Total records:", len(features))

print("\nFIRST FIVE ROWS:")
print(features.head().to_string(index=False))

print("\nMISSING VALUES BY COLUMN:")
print(features.isna().sum())

print("\nSAMPLE FROM JANUARY 10, 2024:")
sample = features[
    (features["Date"] == "2024-01-10")
    & (features["Hour"].isin([1, 12, 18]))
]

print(sample.to_string(index=False))

print("\nSaved to:")
print(OUTPUT_PATH)

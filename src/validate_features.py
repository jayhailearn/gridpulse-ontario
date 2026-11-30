
# GridPulse - Stage 5B.2
# Validate engineered forecasting features

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "demand_features_2023_2024.csv"
)

SOURCE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ontario_demand_2023_2025.csv"
)

# --------------------------------------------------
# 1. Load feature and source datasets
# --------------------------------------------------

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["Date"]
)

source = pd.read_csv(
    SOURCE_PATH,
    parse_dates=["Date"]
)

source = source[
    source["Date"].dt.year <= 2024
].copy()

# --------------------------------------------------
# 2. Structural validation
# --------------------------------------------------

print("\nGRIDPULSE FEATURE VALIDATION")
print("=" * 55)

assert len(df) == 17544

assert not df[["Date", "Hour"]].duplicated().any()

ordered = df.sort_values(
    ["Date", "Hour"]
).reset_index(drop=True)

assert df.equals(ordered)

assert df["Ontario Demand"].notna().all()

print("Dataset structure: PASS")

# --------------------------------------------------
# 3. Verify lag features against original demand
# --------------------------------------------------

for lag_days, feature_name in [
    (1, "demand_lag_24"),
    (7, "demand_lag_168")
]:

    # Reconstruct the expected lag by date-hour lookup
    history = source[
        ["Date", "Hour", "Ontario Demand"]
    ].copy()

    history["Date"] += pd.Timedelta(days=lag_days)

    history = history.rename(
        columns={"Ontario Demand": "Expected_Lag"}
    )

    check = df.merge(
        history,
        on=["Date", "Hour"],
        how="left",
        validate="one_to_one"
    )

    actual_values = check[feature_name]
    expected_values = check["Expected_Lag"]

    # Compare values, including matching missing positions
    pd.testing.assert_series_equal(
        actual_values.reset_index(drop=True),
        expected_values.reset_index(drop=True),
        check_names=False
    )

    print(f"{feature_name}: PASS")

# --------------------------------------------------
# 4. Verify previous-day mean
# --------------------------------------------------

daily_mean = (
    source.groupby("Date")["Ontario Demand"]
    .mean()
)

expected_previous_mean = df["Date"].map(
    daily_mean.shift(1, freq="D")
)

pd.testing.assert_series_equal(
    df["previous_day_mean"].reset_index(drop=True),
    expected_previous_mean.reset_index(drop=True),
    check_names=False
)

print("Previous-day mean: PASS")

# --------------------------------------------------
# 5. Validate calendar features
# --------------------------------------------------

assert (
    df["day_of_week"] == df["Date"].dt.day_of_week
).all()

assert (
    df["month"] == df["Date"].dt.month
).all()

print("Calendar features: PASS")

# --------------------------------------------------
# 6. Validate train-validation readiness
# --------------------------------------------------

feature_columns = [
    "Hour",
    "day_of_week",
    "month",
    "demand_lag_24",
    "demand_lag_168",
    "previous_day_mean"
]

train = df[df["Date"].dt.year == 2023].copy()
validation = df[df["Date"].dt.year == 2024].copy()

usable_train = train.dropna(
    subset=feature_columns + ["Ontario Demand"]
)

assert len(usable_train) == 8592
assert len(validation) == 8784

assert validation[feature_columns].notna().all().all()

assert train["Date"].max() < validation["Date"].min()

print("Chronological train-validation split: PASS")
print("Usable training rows:", len(usable_train))
print("Validation rows:", len(validation))

print("\nALL FEATURE VALIDATION CHECKS PASSED")


# GridPulse - Stage 6B.4
# Engineering heating and cooling degree-hour proxies

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "ontario_demand_weather_2023_2024.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "weather_degree_features_2023_2024.csv"
)

# --------------------------------------------------
# 1. Load historical analytical data
# --------------------------------------------------

df = pd.read_csv(
    INPUT_PATH,
    parse_dates=["Date"]
)

assert len(df) == 17544

assert df[
    ["temperature_2m", "Ontario Demand"]
].notna().all().all()

# --------------------------------------------------
# 2. Set the reference temperature
# --------------------------------------------------

BASE_TEMPERATURE = 18.0

temperature = df["temperature_2m"]

# --------------------------------------------------
# 3. Engineer heating and cooling features
# --------------------------------------------------

df["heating_degree_hour_18"] = np.maximum(
    BASE_TEMPERATURE - temperature,
    0
)

df["cooling_degree_hour_18"] = np.maximum(
    temperature - BASE_TEMPERATURE,
    0
)

# --------------------------------------------------
# 4. Validate engineered features
# --------------------------------------------------

assert (df["heating_degree_hour_18"] >= 0).all()
assert (df["cooling_degree_hour_18"] >= 0).all()

# A temperature cannot be simultaneously
# above and below the same reference temperature.
assert not (
    (df["heating_degree_hour_18"] > 0)
    & (df["cooling_degree_hour_18"] > 0)
).any()

# Reconstruct the original temperature
reconstructed = (
    BASE_TEMPERATURE
    + df["cooling_degree_hour_18"]
    - df["heating_degree_hour_18"]
)

assert np.allclose(
    reconstructed,
    temperature
)

assert not df[["Date", "Hour"]].duplicated().any()

print("\nGRIDPULSE - WEATHER FEATURE ENGINEERING")
print("=" * 60)

print("Observations:", len(df))
print("Reference temperature:", BASE_TEMPERATURE)

print("\nFEATURE SUMMARY")
print(
    df[
        [
            "heating_degree_hour_18",
            "cooling_degree_hour_18"
        ]
    ].describe().round(2).to_string()
)

# --------------------------------------------------
# 5. Correlation with electricity demand
# --------------------------------------------------

print("\nFEATURE CORRELATIONS WITH ONTARIO DEMAND")

for feature in [
    "temperature_2m",
    "heating_degree_hour_18",
    "cooling_degree_hour_18"
]:
    correlation = df[
        [feature, "Ontario Demand"]
    ].corr().iloc[0, 1]

    print(f"{feature}: {correlation:+.4f}")

# --------------------------------------------------
# 6. Inspect a few temperature ranges
# --------------------------------------------------

sample_ranges = [
    ("Cold", df["temperature_2m"] < 0),
    ("Mild", df["temperature_2m"].between(10, 15)),
    ("Hot", df["temperature_2m"] >= 25)
]

print("\nFEATURES BY TEMPERATURE GROUP")

for label, mask in sample_ranges:
    subset = df.loc[mask]

    print(f"\n{label} observations: {len(subset)}")

    print(
        subset[
            [
                "temperature_2m",
                "heating_degree_hour_18",
                "cooling_degree_hour_18",
                "Ontario Demand"
            ]
        ].mean().round(2).to_string()
    )

# --------------------------------------------------
# 7. Save analytical dataset
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(OUTPUT_PATH, index=False)

print("\nFEATURE VALIDATION: PASS")
print("\nSaved to:")
print(OUTPUT_PATH)

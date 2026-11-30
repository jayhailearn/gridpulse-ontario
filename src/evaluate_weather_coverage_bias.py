
# GridPulse - Stage 6C.6
# Evaluate how missing weather coverage changes
# the measured accuracy of our previous-day baseline

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "ontario_demand_2023_2025.csv"
)

GAP_START = pd.Timestamp(
    "2023-12-30 00:00:00", tz="UTC"
)

GAP_END = pd.Timestamp(
    "2024-01-19 11:00:00", tz="UTC"
)

# Training-derived high-demand threshold
THRESHOLD = 19221.45

# --------------------------------------------------
# 1. Load 2023-2024 demand
# --------------------------------------------------

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["Date"]
)

df = df[df["Date"].dt.year.isin([2023, 2024])].copy()

df = df.sort_values(
    ["Date", "Hour"]
).reset_index(drop=True)

assert len(df) == 17544
assert not df[["Date", "Hour"]].duplicated().any()

# --------------------------------------------------
# 2. Reconstruct previous-day baseline
# --------------------------------------------------

df["baseline_prediction"] = (
    df["Ontario Demand"].shift(24)
)

# Convert fixed EST interval start to UTC
df["time_utc"] = (
    df["Date"]
    + pd.to_timedelta(df["Hour"] - 1, unit="h")
    + pd.Timedelta(hours=5)
).dt.tz_localize("UTC")

# --------------------------------------------------
# 3. Isolate 2024 validation observations
# --------------------------------------------------

validation = df[
    df["Date"].dt.year == 2024
].copy()

assert len(validation) == 8784
assert validation["baseline_prediction"].notna().all()

validation["weather_available"] = ~(
    validation["time_utc"].between(
        GAP_START,
        GAP_END,
        inclusive="both"
    )
)

available = validation[
    validation["weather_available"]
]

missing = validation[
    ~validation["weather_available"]
]

assert len(available) == 8345
assert len(missing) == 439

# --------------------------------------------------
# 4. Define evaluation function
# --------------------------------------------------

def evaluate(group, name):

    actual = group["Ontario Demand"].to_numpy()
    predicted = group["baseline_prediction"].to_numpy()

    errors = actual - predicted
    high_mask = actual > THRESHOLD

    high_errors = errors[high_mask]

    result = {
        "Sample": name,
        "Hours": len(group),
        "MAE_MW": np.abs(errors).mean(),
        "RMSE_MW": np.sqrt(np.mean(errors ** 2)),
        "Bias_MW": errors.mean(),
        "High_Demand_Hours": int(high_mask.sum()),
        "High_Demand_MAE_MW": (
            np.abs(high_errors).mean()
            if len(high_errors) else np.nan
        )
    }

    return result

# --------------------------------------------------
# 5. Compare all three evaluation samples
# --------------------------------------------------

results = pd.DataFrame([
    evaluate(validation, "Full 2024"),
    evaluate(available, "Weather available"),
    evaluate(missing, "Weather missing")
])

print("\nGRIDPULSE - WEATHER COVERAGE BIAS TEST")
print("=" * 75)

print("\nPREVIOUS-DAY BASELINE BY EVALUATION SAMPLE")
print("-" * 75)

print(results.round(2).to_string(index=False))

# --------------------------------------------------
# 6. Compare the headline MAE results
# --------------------------------------------------

full_mae = results.loc[
    results["Sample"] == "Full 2024",
    "MAE_MW"
].iloc[0]

available_mae = results.loc[
    results["Sample"] == "Weather available",
    "MAE_MW"
].iloc[0]

missing_mae = results.loc[
    results["Sample"] == "Weather missing",
    "MAE_MW"
].iloc[0]

print("\nSAMPLE-SELECTION EFFECT")
print("-" * 75)

print(f"Full-year MAE: {full_mae:,.2f} MW")

print(
    f"Weather-available MAE: "
    f"{available_mae:,.2f} MW"
)

print(
    f"Weather-missing MAE: "
    f"{missing_mae:,.2f} MW"
)

difference = available_mae - full_mae

print(
    f"\nAvailable-minus-full MAE: "
    f"{difference:+,.2f} MW"
)

print(
    "\nThis difference is caused by evaluating "
    "the same baseline on different subsets."
)

# --------------------------------------------------
# 7. Validate full-year baseline
# --------------------------------------------------

assert np.isclose(
    full_mae,
    751.24,
    atol=0.02
)

print("\nBASELINE REPRODUCTION CHECK: PASS")
print("\nCoverage-bias evaluation complete.")

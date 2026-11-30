
# GridPulse - Stage 7B.2
# Read-only analysis of the first independent 2025 test.
# No training, tuning, or changes to frozen test results.

from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

REPORT_DIR = ROOT / "reports" / "independent_test"

PREDICTIONS_PATH = REPORT_DIR / "predictions_2025.csv"
METRICS_PATH = REPORT_DIR / "metrics_2025.json"

TARGET = "Ontario Demand"

BASELINE = "Previous_Day_Prediction"
MODEL = "Frozen_Model_Prediction"

# --------------------------------------------------
# 1. Load preserved independent-test results
# --------------------------------------------------

df = pd.read_csv(
    PREDICTIONS_PATH,
    parse_dates=["Date"]
)

with open(METRICS_PATH, "r", encoding="utf-8") as file:
    report = json.load(file)

assert len(df) == 8760
assert df["Date"].dt.year.eq(2025).all()
assert not df[["Date", "Hour"]].duplicated().any()

eligible = (
    df["eligible_for_test"]
    .astype(str)
    .str.lower()
    .eq("true")
)

test = df.loc[eligible].copy()

assert len(test) == 8733
assert test[[TARGET, BASELINE, MODEL]].notna().all().all()

threshold = report["high_demand_threshold_mw"]

# --------------------------------------------------
# 2. Verify saved metrics before further analysis
# --------------------------------------------------

def evaluate(actual, predicted):

    errors = (
        np.asarray(actual)
        - np.asarray(predicted)
    )

    return {
        "MAE_MW": float(np.abs(errors).mean()),
        "RMSE_MW": float(np.sqrt(np.mean(errors ** 2))),
        "Bias_MW": float(errors.mean()),
        "Underprediction_Percent": float(
            100 * (errors > 0).mean()
        )
    }


for prediction_column, report_key in [
    (BASELINE, "previous_day_baseline"),
    (MODEL, "frozen_ridge_model")
]:

    calculated = evaluate(
        test[TARGET],
        test[prediction_column]
    )

    saved = report[report_key]

    for metric, value in calculated.items():

        assert np.isclose(
            value,
            saved[metric],
            atol=1e-8
        ), f"Saved metric mismatch: {metric}"

print("\nGRIDPULSE - 2025 TEST RESULT DIAGNOSTIC")
print("=" * 70)

print("Preserved test metrics: PASS")
print("Eligible observations:", len(test))
print("Frozen model hash:", report["model_sha256"])

# --------------------------------------------------
# 3. Assign meteorological seasons
# --------------------------------------------------

season_map = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Autumn", 10: "Autumn", 11: "Autumn"
}

seasons = ["Winter", "Spring", "Summer", "Autumn"]

test["Season"] = test["Date"].dt.month.map(season_map)

# --------------------------------------------------
# 4. Overall model performance by season
# --------------------------------------------------

seasonal_results = []

for season in seasons:

    subset = test[test["Season"] == season]

    baseline_metrics = evaluate(
        subset[TARGET],
        subset[BASELINE]
    )

    model_metrics = evaluate(
        subset[TARGET],
        subset[MODEL]
    )

    improvement = (
        100
        * (
            baseline_metrics["MAE_MW"]
            - model_metrics["MAE_MW"]
        )
        / baseline_metrics["MAE_MW"]
    )

    seasonal_results.append({
        "Season": season,
        "Hours": len(subset),
        "Baseline_MAE": baseline_metrics["MAE_MW"],
        "Model_MAE": model_metrics["MAE_MW"],
        "Model_RMSE": model_metrics["RMSE_MW"],
        "Model_Bias": model_metrics["Bias_MW"],
        "Model_Underprediction_Pct": (
            model_metrics["Underprediction_Percent"]
        ),
        "MAE_Improvement_Pct": improvement
    })

seasonal_summary = pd.DataFrame(seasonal_results)

print("\n2025 OVERALL PERFORMANCE BY SEASON")
print("-" * 70)

print(seasonal_summary.round(2).to_string(index=False))

assert seasonal_summary["Hours"].sum() == 8733

# --------------------------------------------------
# 5. High-demand performance by season
# --------------------------------------------------

high_demand = test.loc[
    test[TARGET] > threshold
].copy()

assert len(high_demand) == 1344

high_results = []

for season in seasons:

    subset = high_demand[
        high_demand["Season"] == season
    ]

    if subset.empty:
        continue

    baseline_metrics = evaluate(
        subset[TARGET],
        subset[BASELINE]
    )

    model_metrics = evaluate(
        subset[TARGET],
        subset[MODEL]
    )

    high_results.append({
        "Season": season,
        "High_Demand_Hours": len(subset),
        "Baseline_MAE": baseline_metrics["MAE_MW"],
        "Model_MAE": model_metrics["MAE_MW"],
        "Model_Bias": model_metrics["Bias_MW"],
        "Model_Underprediction_Pct": (
            model_metrics["Underprediction_Percent"]
        )
    })

high_summary = pd.DataFrame(high_results)

print("\n2025 HIGH-DEMAND PERFORMANCE BY SEASON")
print("-" * 70)

print(high_summary.round(2).to_string(index=False))

assert high_summary["High_Demand_Hours"].sum() == 1344

# --------------------------------------------------
# 6. Identify large absolute prediction errors
# --------------------------------------------------

test["Model_Error"] = (
    test[TARGET] - test[MODEL]
)

test["Absolute_Model_Error"] = (
    test["Model_Error"].abs()
)

largest_errors = test.nlargest(
    10, "Absolute_Model_Error"
)

print("\nTEN LARGEST ABSOLUTE MODEL ERRORS")
print("-" * 70)

print(
    largest_errors[
        [
            "Date",
            "Hour",
            TARGET,
            MODEL,
            "Model_Error",
            "Season"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)

print("\n2025 SEASONAL DIAGNOSTIC: PASS")

print(
    "Original prediction and metrics files "
    "were not modified."
)

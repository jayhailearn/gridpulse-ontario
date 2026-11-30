
# GridPulse - Stage 7B.1
# Independent evaluation of frozen Ridge model on 2025.
#
# IMPORTANT:
# - No model fitting
# - No hyperparameter tuning
# - No feature engineering changes
# - Preserve the original independent-test results

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    ROOT / "data" / "processed"
    / "ontario_test_features_2025.csv"
)

MODEL_PATH = (
    ROOT / "models"
    / "ridge_gfs_winter_interaction_v1.joblib"
)

METADATA_PATH = (
    ROOT / "models"
    / "ridge_gfs_winter_interaction_v1.json"
)

RESULTS_DIR = ROOT / "reports" / "independent_test"
PREDICTIONS_PATH = RESULTS_DIR / "predictions_2025.csv"
METRICS_PATH = RESULTS_DIR / "metrics_2025.json"

print("\nGRIDPULSE - INDEPENDENT 2025 MODEL TEST")
print("=" * 70)

# --------------------------------------------------
# 1. Protect the original test results
# --------------------------------------------------

if PREDICTIONS_PATH.exists() or METRICS_PATH.exists():
    raise FileExistsError(
        "A 2025 independent-test report already exists. "
        "Do not overwrite it. Preserve the original result."
    )

# --------------------------------------------------
# 2. Load the frozen model and metadata
# --------------------------------------------------

assert MODEL_PATH.is_file()
assert METADATA_PATH.is_file()
assert DATA_PATH.is_file()

with open(METADATA_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)

assert metadata["training_year"] == 2023
assert metadata["validation_year"] == 2024
assert metadata["training_observations"] == 8539
assert metadata["validation_observations"] == 8345

# Accept the two algorithm labels used in our
# previous model-freezing scripts.

assert metadata["algorithm"] in [
    "Ridge",
    "Ridge Regression"
], (
    f"Unexpected algorithm: {metadata['algorithm']}"
)

# Earlier metadata versions may use either
# 'alpha' or 'ridge_alpha'.

saved_alpha = metadata.get(
    "alpha",
    metadata.get("ridge_alpha")
)

assert saved_alpha is not None, (
    "Missing Ridge alpha in frozen metadata."
)

assert float(saved_alpha) == 1.0

# Only load joblib files created by a trusted source.
model = joblib.load(MODEL_PATH)

assert model.named_steps["regression"].alpha == 1.0

features = metadata["feature_order"]
target = metadata["target"]
threshold = metadata["high_demand_threshold_mw"]

print("Frozen model:", metadata["model_name"])
print("Training year:", metadata["training_year"])
print("Validation year:", metadata["validation_year"])
print("High-demand threshold:", threshold, "MW")

# Record the exact serialized model evaluated.
model_sha256 = hashlib.sha256(
    MODEL_PATH.read_bytes()
).hexdigest()

print("Model SHA256:", model_sha256)

# --------------------------------------------------
# 3. Load and validate the 2025 dataset
# --------------------------------------------------

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["Date"]
)

df = df.sort_values(
    ["Date", "Hour"]
).reset_index(drop=True)

assert len(df) == 8760
assert df["Date"].dt.year.eq(2025).all()

assert not df[["Date", "Hour"]].duplicated().any()
assert set(features).issubset(df.columns)

assert df[target].notna().sum() == 8759
assert df[target].isna().sum() == 1

eligible = (
    df["eligible_for_test"]
    .astype(str)
    .str.strip()
    .str.lower()
    .eq("true")
)

# Independently reconstruct the eligibility flag.
expected_eligible = (
    df[target].notna()
    & df[features].notna().all(axis=1)
)

assert eligible.equals(expected_eligible)
assert int(eligible.sum()) == 8733
assert int((~eligible).sum()) == 27

test = df.loc[eligible].copy()

assert test[features + [target]].notna().all().all()

print("\nTEST DATA VALIDATION")
print("-" * 70)

print("Total 2025 hours:", len(df))
print("Eligible test hours:", len(test))
print("Excluded hours:", int((~eligible).sum()))
print("Observed targets:", int(df[target].notna().sum()))

print("TEST DATA VALIDATION: PASS")

# --------------------------------------------------
# 4. Verify the 27 documented exclusions
# --------------------------------------------------

expected_excluded = (
    (
        df["Date"].eq(pd.Timestamp("2025-05-01"))
        & df["Hour"].eq(1)
    )
    |
    df["Date"].eq(pd.Timestamp("2025-05-02"))
    |
    (
        df["Date"].eq(pd.Timestamp("2025-05-03"))
        & df["Hour"].eq(1)
    )
    |
    (
        df["Date"].eq(pd.Timestamp("2025-05-08"))
        & df["Hour"].eq(1)
    )
)

assert int(expected_excluded.sum()) == 27
assert (~eligible).equals(expected_excluded)

print("Missing-source exclusion validation: PASS")

# --------------------------------------------------
# 5. Predict using the FROZEN model
# --------------------------------------------------

actual = test[target].to_numpy()

model_predictions = model.predict(
    test[features]
)

# Same-hour previous-day baseline.
baseline_predictions = test[
    "demand_lag_24"
].to_numpy()

assert len(model_predictions) == 8733
assert np.isfinite(model_predictions).all()

print("\nFROZEN MODEL PREDICTIONS: PASS")

# --------------------------------------------------
# 6. Evaluation metrics
# --------------------------------------------------

def evaluate(y_true, y_pred):

    errors = (
        np.asarray(y_true)
        - np.asarray(y_pred)
    )

    return {
        "observations": int(len(errors)),
        "MAE_MW": float(
            mean_absolute_error(y_true, y_pred)
        ),
        "RMSE_MW": float(
            np.sqrt(
                mean_squared_error(y_true, y_pred)
            )
        ),
        "Bias_MW": float(errors.mean()),
        "Underprediction_Percent": float(
            100 * (errors > 0).mean()
        )
    }

baseline_metrics = evaluate(
    actual,
    baseline_predictions
)

model_metrics = evaluate(
    actual,
    model_predictions
)

print("\nOVERALL 2025 TEST PERFORMANCE")
print("-" * 70)

overall_table = pd.DataFrame([
    {
        "Model": "Previous Day Baseline",
        **baseline_metrics
    },
    {
        "Model": "Frozen Ridge + GFS + Winter",
        **model_metrics
    }
])

print(
    overall_table.round(2).to_string(index=False)
)

mae_improvement = (
    100
    * (
        baseline_metrics["MAE_MW"]
        - model_metrics["MAE_MW"]
    )
    / baseline_metrics["MAE_MW"]
)

print(
    f"\nMAE improvement over baseline: "
    f"{mae_improvement:+.2f}%"
)

# --------------------------------------------------
# 7. High-demand evaluation
# --------------------------------------------------

# Threshold is fixed from development.
# Do not recompute it from 2025 demand.

high_mask = actual > threshold

high_count = int(high_mask.sum())

print("\n2025 HIGH-DEMAND TEST PERFORMANCE")
print("-" * 70)

print("High-demand observations:", high_count)

if high_count > 0:

    baseline_high = evaluate(
        actual[high_mask],
        baseline_predictions[high_mask]
    )

    model_high = evaluate(
        actual[high_mask],
        model_predictions[high_mask]
    )

    high_table = pd.DataFrame([
        {
            "Model": "Previous Day Baseline",
            **baseline_high
        },
        {
            "Model": "Frozen Ridge + GFS + Winter",
            **model_high
        }
    ])

    print(
        high_table.round(2).to_string(index=False)
    )

else:
    baseline_high = None
    model_high = None
    print("No high-demand test observations.")

# --------------------------------------------------
# 8. Preserve all 2025 records in output
# --------------------------------------------------

output = df[
    ["Date", "Hour", target, "eligible_for_test"]
].copy()

output["Previous_Day_Prediction"] = np.nan
output["Frozen_Model_Prediction"] = np.nan

output.loc[
    eligible, "Previous_Day_Prediction"
] = baseline_predictions

output.loc[
    eligible, "Frozen_Model_Prediction"
] = model_predictions

output["Previous_Day_Error"] = (
    output[target]
    - output["Previous_Day_Prediction"]
)

output["Frozen_Model_Error"] = (
    output[target]
    - output["Frozen_Model_Prediction"]
)

assert len(output) == 8760

assert (
    output["Frozen_Model_Prediction"]
    .notna().sum()
    == 8733
)

assert (
    output["Frozen_Model_Error"]
    .notna().sum()
    == 8733
)

assert output.loc[
    ~eligible, "Frozen_Model_Prediction"
].isna().all()

# --------------------------------------------------
# 9. Save original independent-test results
# --------------------------------------------------

report = {
    "evaluation": "First independent 2025 test",
    "evaluated_at_utc": (
        datetime.now(timezone.utc).isoformat()
    ),
    "model_name": metadata["model_name"],
    "model_sha256": model_sha256,
    "training_year": 2023,
    "development_validation_year": 2024,
    "independent_test_year": 2025,
    "eligible_test_observations": 8733,
    "excluded_test_observations": 27,
    "high_demand_threshold_mw": threshold,
    "previous_day_baseline": baseline_metrics,
    "frozen_ridge_model": model_metrics,
    "mae_improvement_over_baseline_percent": (
        float(mae_improvement)
    ),
    "high_demand_baseline": baseline_high,
    "high_demand_frozen_model": model_high,
    "limitations": [
        "Toronto GFS weather represents one location",
        "Weather series is approximately 24-hour lead",
        "Single daily forecast issuance is not verified",
        "27 test hours excluded due to missing IESO demand or dependent features",
        "Model selected using repeated 2024 development validation"
    ]
}

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

output.to_csv(
    PREDICTIONS_PATH,
    index=False
)

with open(
    METRICS_PATH,
    "w",
    encoding="utf-8"
) as f:
    json.dump(report, f, indent=4)

print("\nRESULTS SAVED")
print("-" * 70)

print("Predictions:", PREDICTIONS_PATH)
print("Metrics:", METRICS_PATH)

print("\nINDEPENDENT 2025 TEST COMPLETE")
print("Frozen model was not retrained.")

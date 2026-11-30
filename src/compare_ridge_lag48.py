
# GridPulse - Stage 5D.2
# Controlled Ridge Regression comparison:
# Holiday model with and without demand_lag_48

from pathlib import Path

import holidays
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error


# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "demand_features_2023_2024_lag48.csv"
)


# --------------------------------------------------
# 2. Load the validated feature dataset
# --------------------------------------------------

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["Date"]
)

# --------------------------------------------------
# 3. Add the Ontario holiday indicator
# --------------------------------------------------

ontario_holidays = holidays.country_holidays(
    "CA",
    subdiv="ON",
    years=[2023, 2024]
)

df["is_holiday"] = df["Date"].dt.date.map(
    lambda date: int(date in ontario_holidays)
)

# --------------------------------------------------
# 4. Define feature sets
# --------------------------------------------------

categorical_features = [
    "Hour",
    "day_of_week",
    "month",
    "is_holiday"
]

base_numerical_features = [
    "demand_lag_24",
    "demand_lag_168",
    "previous_day_mean"
]

lag48_numerical_features = (
    base_numerical_features + ["demand_lag_48"]
)

target = "Ontario Demand"

# --------------------------------------------------
# 5. Create identical training and validation sets
# --------------------------------------------------

train = df[df["Date"].dt.year == 2023].copy()
validation = df[df["Date"].dt.year == 2024].copy()

# Use identical rows for both models
all_features = (
    categorical_features + lag48_numerical_features
)

train = train.dropna(
    subset=all_features + [target]
).copy()

assert len(train) == 8592
assert len(validation) == 8784

assert validation[
    all_features + [target]
].notna().all().all()

assert train["Date"].max() < validation["Date"].min()

print("\nGRIDPULSE - CONTROLLED LAG-48 EXPERIMENT")
print("=" * 60)
print("Training observations:", len(train))
print("Validation observations:", len(validation))


# --------------------------------------------------
# 6. Define a reusable model training function
# --------------------------------------------------

def train_and_evaluate(model_name, numerical_features):

    feature_columns = (
        categorical_features + numerical_features
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "calendar",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            ),
            (
                "numerical",
                StandardScaler(),
                numerical_features
            )
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", Ridge(alpha=1.0))
        ]
    )

    X_train = train[feature_columns]
    y_train = train[target]

    X_val = validation[feature_columns]
    y_val = validation[target]

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    mae = mean_absolute_error(y_val, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_val, predictions)
    )

    # Retrospective error analysis
    errors = y_val.to_numpy() - predictions

    details = validation[
        ["Date", "Hour", target]
    ].copy()

    details["Prediction_MW"] = predictions
    details["Error_MW"] = errors
    details["Absolute_Error_MW"] = np.abs(errors)

    return {
        "Model": model_name,
        "MAE_MW": mae,
        "RMSE_MW": rmse,
        "Details": details
    }


# --------------------------------------------------
# 7. Train both Ridge models
# --------------------------------------------------

base_result = train_and_evaluate(
    "Ridge + Holiday",
    base_numerical_features
)

lag48_result = train_and_evaluate(
    "Ridge + Holiday + Lag48",
    lag48_numerical_features
)


# --------------------------------------------------
# 8. Compare overall validation performance
# --------------------------------------------------

summary = pd.DataFrame([
    {
        "Model": result["Model"],
        "MAE_MW": result["MAE_MW"],
        "RMSE_MW": result["RMSE_MW"]
    }
    for result in [base_result, lag48_result]
])

print("\nOVERALL MODEL COMPARISON")
print("-" * 60)

print(summary.round(2).to_string(index=False))

mae_change = (
    (base_result["MAE_MW"] - lag48_result["MAE_MW"])
    / base_result["MAE_MW"]
) * 100

rmse_change = (
    (base_result["RMSE_MW"] - lag48_result["RMSE_MW"])
    / base_result["RMSE_MW"]
) * 100

print(f"\nMAE improvement from Lag48: {mae_change:.2f}%")
print(f"RMSE improvement from Lag48: {rmse_change:.2f}%")

# --------------------------------------------------
# 9. Evaluate performance during high demand
# --------------------------------------------------

# Threshold calculated using training targets only
threshold = train[target].quantile(0.95)

print(
    f"\nTraining high-demand threshold: "
    f"{threshold:,.2f} MW"
)

print("\nERRORS BY DEMAND GROUP")
print("-" * 60)

for result in [base_result, lag48_result]:

    details = result["Details"].copy()

    details["Demand_Group"] = np.where(
        details[target] > threshold,
        "High Demand",
        "Normal Demand"
    )

    grouped = (
        details.groupby("Demand_Group")
        .agg(
            Observations=("Error_MW", "size"),
            MAE_MW=("Absolute_Error_MW", "mean"),
            Bias_MW=("Error_MW", "mean")
        )
    )

    print(f"\n{result['Model']}")
    print(grouped.round(2).to_string())


# --------------------------------------------------
# 10. Compare performance on June 17, 2024
# --------------------------------------------------

print("\nJUNE 17, 2024 - HIGH-DEMAND HOURS")
print("-" * 60)

for result in [base_result, lag48_result]:

    details = result["Details"]

    selected = details[
        (details["Date"] == "2024-06-17")
        & (details["Hour"].isin([18, 21, 22]))
    ]

    print(f"\n{result['Model']}")

    print(
        selected[
            ["Hour", target, "Prediction_MW", "Error_MW"]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}"
        )
    )

print("\nControlled model comparison complete.")


# --------------------------------------------------
# 11. Compare models against the previous-day
#     baseline during high-demand hours
# --------------------------------------------------

print("\nHIGH-DEMAND BASELINE COMPARISON")
print("=" * 60)

# Use the SAME 2023-derived threshold
# calculated earlier in this script.

high_demand_mask = (
    validation[target] > threshold
).to_numpy()

actual = validation[target].to_numpy()

# Previous-day baseline
baseline_predictions = validation[
    "demand_lag_24"
].to_numpy()

# Collect all three methods
models = {
    "Previous Day Baseline": baseline_predictions,
    "Ridge + Holiday": (
        base_result["Details"]["Prediction_MW"].to_numpy()
    ),
    "Ridge + Holiday + Lag48": (
        lag48_result["Details"]["Prediction_MW"].to_numpy()
    )
}

results = []

for model_name, predictions in models.items():

    # Evaluate on the identical high-demand hours
    errors = (
        actual[high_demand_mask]
        - predictions[high_demand_mask]
    )

    mae = np.abs(errors).mean()
    bias = errors.mean()
    rmse = np.sqrt(np.mean(errors ** 2))

    results.append({
        "Model": model_name,
        "High_Demand_MAE": mae,
        "High_Demand_RMSE": rmse,
        "High_Demand_Bias": bias
    })

summary = pd.DataFrame(results)

print("High-demand observations:", high_demand_mask.sum())

print("\n")
print(summary.round(2).to_string(index=False))

print("\nHigh-demand comparison complete.")


# GridPulse - Stage 5C.1
# First machine-learning forecasting model: Ridge Regression

from pathlib import Path

import numpy as np
import pandas as pd
import holidays

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "demand_features_2023_2024.csv"
)

# --------------------------------------------------
# 2. Load feature dataset
# --------------------------------------------------

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["Date"]
)

# Ontario public holidays for the development period
ontario_holidays = holidays.country_holidays(
    "CA",
    subdiv="ON",
    years=[2023, 2024]
)

# Holidays are known in advance, so this feature
# is available when making a day-ahead forecast.
df["is_holiday"] = df["Date"].dt.date.map(
    lambda date: int(date in ontario_holidays)
)

print("\nHOLIDAY FEATURE CHECK")
print("2023 holiday observations:",
      df.loc[df["Date"].dt.year == 2023, "is_holiday"].sum())

print("2024 holiday observations:",
      df.loc[df["Date"].dt.year == 2024, "is_holiday"].sum())

labour_day = df[
    (df["Date"] == "2024-09-02")
    & (df["Hour"] == 13)
]

assert labour_day["is_holiday"].iloc[0] == 1
print("Labour Day 2024 flag: PASS")

categorical_features = [
    "Hour",
    "day_of_week",
    "month",
    "is_holiday"
]

numerical_features = [
    "demand_lag_24",
    "demand_lag_168",
    "previous_day_mean"
]

feature_columns = categorical_features + numerical_features

target_column = "Ontario Demand"

# --------------------------------------------------
# 3. Chronological training and validation split
# --------------------------------------------------

train = df[df["Date"].dt.year == 2023].copy()
validation = df[df["Date"].dt.year == 2024].copy()

# Remove training rows with unavailable historical features
train = train.dropna(
    subset=feature_columns + [target_column]
)

assert len(train) == 8592
assert len(validation) == 8784

assert validation[
    feature_columns + [target_column]
].notna().all().all()

X_train = train[feature_columns]
y_train = train[target_column]

X_val = validation[feature_columns]
y_val = validation[target_column]

# --------------------------------------------------
# 4. Define feature preprocessing
# --------------------------------------------------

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

# --------------------------------------------------
# 5. Build the machine-learning pipeline
# --------------------------------------------------

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", Ridge(alpha=1.0))
    ]
)

# --------------------------------------------------
# 6. Train the model using 2023 only
# --------------------------------------------------

model.fit(X_train, y_train)

# --------------------------------------------------
# 7. Predict 2024 demand
# --------------------------------------------------

predictions = model.predict(X_val)

# --------------------------------------------------
# 8. Evaluate Ridge Regression
# --------------------------------------------------

ridge_mae = mean_absolute_error(y_val, predictions)

ridge_rmse = np.sqrt(
    mean_squared_error(y_val, predictions)
)

# --------------------------------------------------
# 9. Compare against previous-day baseline
# --------------------------------------------------

baseline_predictions = validation["demand_lag_24"]

baseline_mae = mean_absolute_error(
    y_val,
    baseline_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        y_val,
        baseline_predictions
    )
)

# --------------------------------------------------
# 10. Print results
# --------------------------------------------------

print("\nGRIDPULSE - RIDGE REGRESSION")
print("=" * 55)

print("Training year: 2023")
print("Validation year: 2024")

print("Training observations:", len(X_train))
print("Validation observations:", len(X_val))

print("\nMODEL COMPARISON")
print("-" * 55)

results = pd.DataFrame([
    {
        "Model": "Previous Day Baseline",
        "MAE_MW": baseline_mae,
        "RMSE_MW": baseline_rmse
    },
    {
        "Model": "Ridge Regression",
        "MAE_MW": ridge_mae,
        "RMSE_MW": ridge_rmse
    }
])

print(results.round(2).to_string(index=False))

improvement = (
    (baseline_mae - ridge_mae) / baseline_mae
) * 100

print(f"\nMAE improvement vs baseline: {improvement:.2f}%")

# --------------------------------------------------
# 11. Inspect sample predictions
# --------------------------------------------------

comparison = validation[
    ["Date", "Hour", target_column]
].copy()

comparison["Prediction_MW"] = predictions

comparison["Error_MW"] = (
    comparison[target_column] - comparison["Prediction_MW"]
)

print("\nFIRST FIVE VALIDATION PREDICTIONS:")

print(
    comparison.head().to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)

print("\nTraining and evaluation complete.")


# --------------------------------------------------
# 12. Analyze model errors by demand level
# --------------------------------------------------

print("\nRIDGE REGRESSION - ERROR ANALYSIS")
print("=" * 55)

# Calculate the high-demand threshold from
# the 2023 training data only
high_demand_threshold = y_train.quantile(0.95)

print(
    f"2023 training 95th-percentile threshold: "
    f"{high_demand_threshold:,.2f} MW"
)

# Classify validation observations for diagnostic analysis
comparison["Demand_Group"] = np.where(
    comparison["Ontario Demand"] > high_demand_threshold,
    "High Demand",
    "Normal Demand"
)

# Calculate absolute errors
comparison["Absolute_Error_MW"] = (
    comparison["Error_MW"].abs()
)

# Compare error statistics by demand group
group_results = (
    comparison.groupby("Demand_Group")
    .agg(
        Observations=("Error_MW", "size"),
        MAE_MW=("Absolute_Error_MW", "mean"),
        Bias_MW=("Error_MW", "mean")
    )
)

print("\nERRORS BY DEMAND GROUP")
print(group_results.round(2).to_string())

# --------------------------------------------------
# 13. Analyze errors by month
# --------------------------------------------------

comparison["Month"] = comparison["Date"].dt.month

monthly_errors = (
    comparison.groupby("Month")
    .agg(
        Observations=("Error_MW", "size"),
        MAE_MW=("Absolute_Error_MW", "mean"),
        Bias_MW=("Error_MW", "mean")
    )
)

print("\nERRORS BY MONTH")
print(monthly_errors.round(2).to_string())

# --------------------------------------------------
# 14. Identify the five largest absolute errors
# --------------------------------------------------

worst_predictions = comparison.nlargest(
    5,
    "Absolute_Error_MW"
)

print("\nFIVE LARGEST ABSOLUTE ERRORS")

print(
    worst_predictions[
        [
            "Date",
            "Hour",
            "Ontario Demand",
            "Prediction_MW",
            "Error_MW",
            "Absolute_Error_MW"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)

# --------------------------------------------------
# 15. Investigate Labour Day predictions
# --------------------------------------------------

labour_day_errors = comparison[
    (comparison["Date"] == "2024-09-02")
    & (comparison["Hour"].isin([12, 13, 14]))
]

print("\nLABOUR DAY ERROR CHECK")
print(
    labour_day_errors[
        ["Date", "Hour", "Ontario Demand",
         "Prediction_MW", "Error_MW"]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)

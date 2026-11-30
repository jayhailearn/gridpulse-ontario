
# GridPulse - Stage 5E.1
# First nonlinear electricity demand forecasting model

from pathlib import Path
import holidays
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

# --------------------------------------------------
# 1. Load feature data
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "demand_features_2023_2024_lag48.csv"
)

df = pd.read_csv(DATA_PATH, parse_dates=["Date"])

# --------------------------------------------------
# 2. Add Ontario public holidays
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
# 3. Define features and target
# --------------------------------------------------

features = [
    "Hour",
    "day_of_week",
    "month",
    "is_holiday",
    "demand_lag_24",
    "demand_lag_48",
    "demand_lag_168",
    "previous_day_mean"
]

target = "Ontario Demand"

# --------------------------------------------------
# 4. Chronological train-validation split
# --------------------------------------------------

train = df[df["Date"].dt.year == 2023].copy()
validation = df[df["Date"].dt.year == 2024].copy()

train = train.dropna(
    subset=features + [target]
)

assert len(train) == 8592
assert len(validation) == 8784

assert validation[
    features + [target]
].notna().all().all()

assert train["Date"].max() < validation["Date"].min()

X_train = train[features]
y_train = train[target]

X_val = validation[features]
y_val = validation[target]

# --------------------------------------------------
# 5. Define and train gradient boosting
# --------------------------------------------------

model = HistGradientBoostingRegressor(
    max_iter=150,
    learning_rate=0.05,
    max_leaf_nodes=15,
    l2_regularization=1.0,
    random_state=42
)

model.fit(X_train, y_train)

# --------------------------------------------------
# 6. Make validation predictions
# --------------------------------------------------

predictions = model.predict(X_val)

# Previous-day baseline for direct comparison
baseline_predictions = validation[
    "demand_lag_24"
].to_numpy()

# --------------------------------------------------
# 7. Define reusable evaluation function
# --------------------------------------------------

def evaluate(actual, predicted):

    errors = np.asarray(actual) - np.asarray(predicted)

    return {
        "MAE_MW": np.abs(errors).mean(),
        "RMSE_MW": np.sqrt(np.mean(errors ** 2)),
        "Bias_MW": errors.mean()
    }

# --------------------------------------------------
# 8. Overall evaluation
# --------------------------------------------------

results = []

for name, pred in [
    ("Previous Day Baseline", baseline_predictions),
    ("Gradient Boosting", predictions)
]:

    metrics = evaluate(y_val, pred)

    results.append({
        "Model": name,
        **metrics
    })

print("\nGRIDPULSE - GRADIENT BOOSTING")
print("=" * 60)
print("Training observations:", len(train))
print("Validation observations:", len(validation))

print("\nOVERALL MODEL COMPARISON")
print(pd.DataFrame(results).round(2).to_string(index=False))

# --------------------------------------------------
# 9. High-demand evaluation
# --------------------------------------------------

threshold = y_train.quantile(0.95)

high_mask = (
    y_val.to_numpy() > threshold
)

print(
    f"\nTraining high-demand threshold: "
    f"{threshold:,.2f} MW"
)

print("High-demand validation hours:", high_mask.sum())

high_results = []

for name, pred in [
    ("Previous Day Baseline", baseline_predictions),
    ("Gradient Boosting", predictions)
]:

    metrics = evaluate(
        y_val.to_numpy()[high_mask],
        np.asarray(pred)[high_mask]
    )

    high_results.append({
        "Model": name,
        **metrics
    })

print("\nHIGH-DEMAND MODEL COMPARISON")
print(
    pd.DataFrame(high_results)
    .round(2)
    .to_string(index=False)
)

# --------------------------------------------------
# 10. Examine June 17, 2024
# --------------------------------------------------

comparison = validation[
    ["Date", "Hour", target]
].copy()

comparison["Prediction_MW"] = predictions

comparison["Error_MW"] = (
    comparison[target] - comparison["Prediction_MW"]
)

selected = comparison[
    (comparison["Date"] == "2024-06-17")
    & (comparison["Hour"].isin([18, 21, 22]))
]

print("\nJUNE 17, 2024 - GRADIENT BOOSTING")
print(
    selected.to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)

print("\nGradient boosting evaluation complete.")


# --------------------------------------------------
# 11. Investigate training and validation ranges
# --------------------------------------------------

print("\nGRIDPULSE - DEMAND RANGE DIAGNOSTIC")
print("=" * 60)

print("\nTRAINING DEMAND - 2023")
print(f"Mean: {y_train.mean():,.2f} MW")
print(f"Minimum: {y_train.min():,.2f} MW")
print(f"Maximum: {y_train.max():,.2f} MW")

print("\nVALIDATION DEMAND - 2024")
print(f"Mean: {y_val.mean():,.2f} MW")
print(f"Minimum: {y_val.min():,.2f} MW")
print(f"Maximum: {y_val.max():,.2f} MW")

print("\nGRADIENT BOOSTING PREDICTIONS")
print(f"Mean: {predictions.mean():,.2f} MW")
print(f"Minimum: {predictions.min():,.2f} MW")
print(f"Maximum: {predictions.max():,.2f} MW")

# --------------------------------------------------
# 12. Identify validation observations exceeding
#     the maximum training demand
# --------------------------------------------------

training_max = y_train.max()

above_training_max = (
    y_val.to_numpy() > training_max
)

count_above = int(above_training_max.sum())

percentage_above = (
    100 * count_above / len(y_val)
)

print("\nVALIDATION DEMAND ABOVE TRAINING MAXIMUM")
print("Number of observations:", count_above)
print(f"Percentage: {percentage_above:.2f}%")

if count_above > 0:

    actual_high = y_val.to_numpy()[above_training_max]
    predicted_high = predictions[above_training_max]

    errors_high = actual_high - predicted_high

    print("\nERRORS ABOVE TRAINING MAXIMUM")
    print(
        f"MAE: {np.abs(errors_high).mean():,.2f} MW"
    )
    print(
        f"Bias: {errors_high.mean():,.2f} MW"
    )

else:
    print("No validation demand exceeds training maximum.")

print("\nDemand range diagnostic complete.")

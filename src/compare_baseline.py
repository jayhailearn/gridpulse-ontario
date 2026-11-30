
# GridPulse - Stage 5A.3
# Compare previous-day and previous-week baselines

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ontario_demand_2023_2025.csv"
)

# --------------------------------------------------
# 1. Load data
# --------------------------------------------------

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["Date"]
)

# Restrict development work to 2023-2024
df = df[df["Date"].dt.year <= 2024].copy()

# --------------------------------------------------
# 2. Define forecasting functions
# --------------------------------------------------

def create_seasonal_forecast(data, lag_days):

    forecast = data.copy()

    forecast["Reference_Date"] = (
        forecast["Date"] - pd.Timedelta(days=lag_days)
    )

    history = data[
        ["Date", "Hour", "Ontario Demand"]
    ].rename(
        columns={
            "Date": "Reference_Date",
            "Ontario Demand": "Prediction_MW"
        }
    )

    return forecast.merge(
        history,
        on=["Reference_Date", "Hour"],
        how="left",
        validate="one_to_one"
    )


def evaluate_forecast(forecast):

    validation = forecast[
        forecast["Date"].dt.year == 2024
    ].copy()

    valid = validation.dropna(
        subset=["Ontario Demand", "Prediction_MW"]
    )

    errors = (
        valid["Ontario Demand"] - valid["Prediction_MW"]
    )

    mae = np.abs(errors).mean()
    rmse = np.sqrt(np.square(errors).mean())

    return {
        "MAE_MW": mae,
        "RMSE_MW": rmse,
        "Evaluated_Hours": len(valid),
        "Missing_Predictions": len(validation) - len(valid)
    }

# --------------------------------------------------
# 3. Evaluate both baselines
# --------------------------------------------------

results = []

for model_name, lag_days in [
    ("Previous Day", 1),
    ("Previous Week", 7)
]:

    forecast = create_seasonal_forecast(
        df,
        lag_days=lag_days
    )

    metrics = evaluate_forecast(forecast)

    results.append({
        "Model": model_name,
        **metrics
    })

summary = pd.DataFrame(results)

print("\nGRIDPULSE - BASELINE COMPARISON")
print("=" * 60)

print(
    summary.round(2).to_string(index=False)
)

# --------------------------------------------------
# 4. Identify the baseline with lower MAE
# --------------------------------------------------

best = summary.loc[summary["MAE_MW"].idxmin()]

print("\nLOWEST MAE BASELINE")
print("Model:", best["Model"])
print(f"MAE: {best['MAE_MW']:,.2f} MW")
print(f"RMSE: {best['RMSE_MW']:,.2f} MW")

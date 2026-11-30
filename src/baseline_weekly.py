
# GridPulse - Stage 5A.2
# Weekly seasonal naive baseline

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

# 1. Load the validated dataset
df = pd.read_csv(
    DATA_PATH,
    parse_dates=["Date"]
)

# 2. Restrict our experiment to 2023-2024
df = df[df["Date"].dt.year <= 2024].copy()

# 3. Create the date of the reference observation
df["Reference_Date"] = (
    df["Date"] - pd.Timedelta(days=7)
)

# 4. Build a lookup of observed historical demand
history = df[
    ["Date", "Hour", "Ontario Demand"]
].rename(
    columns={
        "Date": "Reference_Date",
        "Ontario Demand": "Prediction_MW"
    }
)

# 5. Match each target with its previous-week demand
forecast = df.merge(
    history,
    on=["Reference_Date", "Hour"],
    how="left",
    validate="one_to_one"
)

# 6. Evaluate only on the 2024 validation year
validation = forecast[
    forecast["Date"].dt.year == 2024
].copy()

# Keep only rows with actual and predicted values
valid = validation.dropna(
    subset=["Ontario Demand", "Prediction_MW"]
).copy()

# 7. Calculate forecast errors
errors = (
    valid["Ontario Demand"] - valid["Prediction_MW"]
)

mae = np.abs(errors).mean()
rmse = np.sqrt(np.square(errors).mean())

print("\nGRIDPULSE - WEEKLY BASELINE")
print("=" * 50)
print("Validation year: 2024")
print("Expected validation hours:", len(validation))
print("Evaluated hours:", len(valid))
print("Unavailable predictions:", len(validation) - len(valid))

print(f"\nMean Absolute Error: {mae:,.2f} MW")
print(f"Root Mean Squared Error: {rmse:,.2f} MW")

print("\nFIRST FIVE PREDICTIONS:")
print(
    valid[
        ["Date", "Hour", "Ontario Demand", "Prediction_MW"]
    ].head().to_string(index=False)
)

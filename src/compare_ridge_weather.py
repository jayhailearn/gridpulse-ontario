
# GridPulse - Stage 6D.1
# Controlled Ridge Regression experiment:
# Demand-only vs demand + archived GFS temperature

from pathlib import Path
import numpy as np
import pandas as pd
import holidays

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

# --------------------------------------------------
# 1. Load the validated modelling dataset
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "weather_model_features_2023_2024.csv"
)

df = pd.read_csv(DATA_PATH, parse_dates=["Date"])

assert len(df) == 17544

df = df.sort_values(
    ["Date", "Hour"]
).reset_index(drop=True)

# --------------------------------------------------
# 2. Reconstruct Ontario public holiday feature
# --------------------------------------------------

ontario_holidays = holidays.country_holidays(
    "CA",
    subdiv="ON",
    years=[2023, 2024]
)

df["is_holiday"] = (
    df["Date"].dt.date
    .map(lambda date: int(date in ontario_holidays))
)

# --------------------------------------------------
# 3. Select identical eligible observations
# --------------------------------------------------

eligible = (
    df["eligible_for_weather_model"]
    .astype(str).str.lower().eq("true")
)

data = df.loc[eligible].copy()

train = data[
    data["Date"].dt.year == 2023
].copy()

validation = data[
    data["Date"].dt.year == 2024
].copy()

assert len(train) == 8539
assert len(validation) == 8345

assert train["Date"].max() < validation["Date"].min()

TARGET = "Ontario Demand"

# --------------------------------------------------
# 4. Define controlled model feature sets
# --------------------------------------------------

categorical_features = [
    "Hour",
    "day_of_week",
    "month",
    "is_holiday"
]

numeric_demand_features = [
    "demand_lag_24",
    "demand_lag_48",
    "demand_lag_168",
    "previous_day_mean"
]

numeric_weather_features = [
    "gfs_heating_degree_hour_18",
    "gfs_cooling_degree_hour_18"
]

demand_features = (
    categorical_features + numeric_demand_features
)

weather_features = (
    demand_features + numeric_weather_features
)

assert train[weather_features + [TARGET]].notna().all().all()
assert validation[weather_features + [TARGET]].notna().all().all()

# --------------------------------------------------
# 5. Create a Ridge pipeline
# --------------------------------------------------

def build_pipeline(numeric_features):

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "calendar",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                categorical_features
            ),
            (
                "numerical",
                StandardScaler(),
                numeric_features
            )
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("regression", Ridge(alpha=1.0))
        ]
    )

demand_model = build_pipeline(
    numeric_demand_features
)

weather_model = build_pipeline(
    numeric_demand_features + numeric_weather_features
)

# --------------------------------------------------
# 6. Train only on 2023
# --------------------------------------------------

demand_model.fit(
    train[demand_features],
    train[TARGET]
)

weather_model.fit(
    train[weather_features],
    train[TARGET]
)

# --------------------------------------------------
# 7. Predict the same 2024 observations
# --------------------------------------------------

actual = validation[TARGET].to_numpy()

demand_predictions = demand_model.predict(
    validation[demand_features]
)

weather_predictions = weather_model.predict(
    validation[weather_features]
)

baseline_predictions = validation[
    "demand_lag_24"
].to_numpy()

# --------------------------------------------------
# 8. Define evaluation metrics
# --------------------------------------------------

def evaluate(actual_values, predicted_values):

    errors = (
        np.asarray(actual_values)
        - np.asarray(predicted_values)
    )

    return {
        "MAE_MW": mean_absolute_error(
            actual_values, predicted_values
        ),
        "RMSE_MW": np.sqrt(
            mean_squared_error(
                actual_values, predicted_values
            )
        ),
        "Bias_MW": errors.mean()
    }

predictions = {
    "Previous Day Baseline": baseline_predictions,
    "Ridge - Demand Only": demand_predictions,
    "Ridge - Demand + GFS": weather_predictions
}

# --------------------------------------------------
# 9. Overall model comparison
# --------------------------------------------------

print("\nGRIDPULSE - CONTROLLED WEATHER EXPERIMENT")
print("=" * 70)

print("Training observations:", len(train))
print("Validation observations:", len(validation))

overall_results = []

for name, pred in predictions.items():

    overall_results.append({
        "Model": name,
        **evaluate(actual, pred)
    })

overall = pd.DataFrame(overall_results)

print("\nOVERALL MODEL COMPARISON")
print("-" * 70)
print(overall.round(2).to_string(index=False))

demand_mae = mean_absolute_error(
    actual, demand_predictions
)

weather_mae = mean_absolute_error(
    actual, weather_predictions
)

improvement = (
    (demand_mae - weather_mae)
    / demand_mae * 100
)

print(
    f"\nWeather MAE improvement: "
    f"{improvement:+.2f}%"
)

# --------------------------------------------------
# 10. High-demand comparison
# --------------------------------------------------

# Preserve the training-derived threshold
# established in our earlier GridPulse analysis.
THRESHOLD = 19221.45

high_mask = actual > THRESHOLD

print(
    f"\nHigh-demand threshold: "
    f"{THRESHOLD:,.2f} MW"
)

print(
    "High-demand validation observations:",
    int(high_mask.sum())
)

high_results = []

for name, pred in predictions.items():

    high_results.append({
        "Model": name,
        **evaluate(
            actual[high_mask],
            pred[high_mask]
        )
    })

print("\nHIGH-DEMAND MODEL COMPARISON")
print("-" * 70)

print(
    pd.DataFrame(high_results)
    .round(2)
    .to_string(index=False)
)

# --------------------------------------------------
# 11. Examine June 17, 2024
# --------------------------------------------------

comparison = validation[
    ["Date", "Hour", TARGET]
].copy()

comparison["Demand_Only_Prediction"] = demand_predictions
comparison["Weather_Prediction"] = weather_predictions

comparison["Demand_Only_Error"] = (
    comparison[TARGET]
    - comparison["Demand_Only_Prediction"]
)

comparison["Weather_Error"] = (
    comparison[TARGET]
    - comparison["Weather_Prediction"]
)

june17 = comparison[
    (comparison["Date"] == "2024-06-17")
    & (comparison["Hour"].isin([18, 21, 22]))
]

assert len(june17) == 3

print("\nJUNE 17, 2024 - SELECTED HOURS")
print("-" * 70)

print(
    june17.to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)

print("\nControlled weather experiment complete.")


# --------------------------------------------------
# 12. Seasonal performance comparison
# --------------------------------------------------

print("\nGRIDPULSE - SEASONAL WEATHER BENEFIT")
print("=" * 70)

# Meteorological seasons based on IESO reporting dates
season_map = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Autumn", 10: "Autumn", 11: "Autumn"
}

season_labels = [
    "Winter", "Spring", "Summer", "Autumn"
]

# Attach predictions to the same validation records.
seasonal = validation[
    ["Date", "Hour", TARGET]
].copy()

seasonal["Season"] = (
    seasonal["Date"].dt.month.map(season_map)
)

seasonal["Baseline_Prediction"] = baseline_predictions
seasonal["Demand_Only_Prediction"] = demand_predictions
seasonal["Weather_Prediction"] = weather_predictions

# --------------------------------------------------
# 13. Calculate seasonal metrics
# --------------------------------------------------

seasonal_results = []

for season in season_labels:

    subset = seasonal[
        seasonal["Season"] == season
    ]

    actual_season = subset[TARGET].to_numpy()

    baseline_season = subset[
        "Baseline_Prediction"
    ].to_numpy()

    demand_season = subset[
        "Demand_Only_Prediction"
    ].to_numpy()

    weather_season = subset[
        "Weather_Prediction"
    ].to_numpy()

    baseline_metrics = evaluate(
        actual_season, baseline_season
    )

    demand_metrics = evaluate(
        actual_season, demand_season
    )

    weather_metrics = evaluate(
        actual_season, weather_season
    )

    improvement = (
        100
        * (
            demand_metrics["MAE_MW"]
            - weather_metrics["MAE_MW"]
        )
        / demand_metrics["MAE_MW"]
    )

    seasonal_results.append({
        "Season": season,
        "Observations": len(subset),
        "Baseline_MAE": baseline_metrics["MAE_MW"],
        "Demand_Only_MAE": demand_metrics["MAE_MW"],
        "Weather_MAE": weather_metrics["MAE_MW"],
        "Weather_RMSE": weather_metrics["RMSE_MW"],
        "Weather_Bias": weather_metrics["Bias_MW"],
        "MAE_Improvement_Percent": improvement
    })

seasonal_summary = pd.DataFrame(seasonal_results)

print("\nOVERALL PERFORMANCE BY SEASON")
print("-" * 70)

print(
    seasonal_summary.round(2).to_string(index=False)
)

# --------------------------------------------------
# 14. Compare high-demand errors by season
# --------------------------------------------------

print("\nHIGH-DEMAND PERFORMANCE BY SEASON")
print("-" * 70)

high_results = []

for season in season_labels:

    subset = seasonal[
        (seasonal["Season"] == season)
        & (seasonal[TARGET] > THRESHOLD)
    ]

    count = len(subset)

    if count == 0:
        print(f"{season}: No high-demand observations")
        continue

    actual_high = subset[TARGET].to_numpy()

    demand_metrics = evaluate(
        actual_high,
        subset["Demand_Only_Prediction"].to_numpy()
    )

    weather_metrics = evaluate(
        actual_high,
        subset["Weather_Prediction"].to_numpy()
    )

    high_results.append({
        "Season": season,
        "High_Demand_Hours": count,
        "Demand_Only_MAE": demand_metrics["MAE_MW"],
        "Weather_MAE": weather_metrics["MAE_MW"],
        "Weather_Bias": weather_metrics["Bias_MW"]
    })

print(
    pd.DataFrame(high_results)
    .round(2)
    .to_string(index=False)
)

# --------------------------------------------------
# 15. Confirm every observation was evaluated
# --------------------------------------------------

assert seasonal_summary["Observations"].sum() == 8345

print("\nSEASONAL EVALUATION VALIDATION: PASS")



# --------------------------------------------------
# Stage 6D.3
# Winter high-demand underprediction diagnostic
# --------------------------------------------------

print("\nGRIDPULSE - WINTER HIGH-DEMAND DIAGNOSTIC")
print("=" * 70)

# Select winter hours in the existing 2024 validation set.
winter_mask = validation["Date"].dt.month.isin(
    [12, 1, 2]
).to_numpy()

actual_all = validation[TARGET].to_numpy()

# High demand is defined using the existing
# training-derived threshold.
winter_high_mask = (
    winter_mask & (actual_all > THRESHOLD)
)

assert winter_high_mask.sum() == 163

winter_high_actual = actual_all[winter_high_mask]

models_to_check = {
    "Previous Day Baseline": baseline_predictions,
    "Ridge - Demand Only": demand_predictions,
    "Ridge - Demand + GFS": weather_predictions
}

results = []

for model_name, pred in models_to_check.items():

    errors = (
        winter_high_actual
        - pred[winter_high_mask]
    )

    results.append({
        "Model": model_name,
        "Observations": len(errors),
        "MAE_MW": np.abs(errors).mean(),
        "Bias_MW": errors.mean(),
        "Underpredicted_Hours": int((errors > 0).sum()),
        "Overpredicted_Hours": int((errors < 0).sum()),
        "Underprediction_Percent": (
            100 * (errors > 0).mean()
        )
    })

summary = pd.DataFrame(results)

print("\nWINTER HIGH-DEMAND ERROR DIRECTION")
print("-" * 70)

print(
    summary.round(2).to_string(index=False)
)

# --------------------------------------------------
# Compare winter high-demand errors by month
# --------------------------------------------------

winter_high = validation.loc[
    winter_high_mask,
    ["Date", "Hour", TARGET]
].copy()

winter_high["Month"] = winter_high["Date"].dt.month

winter_high["Demand_Only_Error"] = (
    winter_high[TARGET].to_numpy()
    - demand_predictions[winter_high_mask]
)

winter_high["Weather_Error"] = (
    winter_high[TARGET].to_numpy()
    - weather_predictions[winter_high_mask]
)

monthly = (
    winter_high.groupby("Month")
    .agg(
        Observations=("Hour", "size"),
        Demand_Only_MAE=(
            "Demand_Only_Error",
            lambda s: s.abs().mean()
        ),
        Weather_MAE=(
            "Weather_Error",
            lambda s: s.abs().mean()
        ),
        Weather_Bias=("Weather_Error", "mean")
    )
)

print("\nWINTER HIGH-DEMAND ERRORS BY MONTH")
print("-" * 70)

print(monthly.round(2).to_string())

# --------------------------------------------------
# Validate diagnostic coverage
# --------------------------------------------------

assert len(winter_high) == 163
assert summary["Observations"].eq(163).all()

print("\nWINTER HIGH-DEMAND DIAGNOSTIC: PASS")


# --------------------------------------------------
# Stage 6D.4
# Controlled winter-heating interaction experiment
# --------------------------------------------------

print("\nGRIDPULSE - WINTER HEATING INTERACTION")
print("=" * 70)

# --------------------------------------------------
# 1. Engineer the interaction feature
# --------------------------------------------------

INTERACTION = "winter_heating_degree_hour_18"

for dataset in [train, validation]:

    winter_indicator = (
        dataset["Date"].dt.month.isin([12, 1, 2])
        .astype(int)
    )

    dataset[INTERACTION] = (
        winter_indicator
        * dataset["gfs_heating_degree_hour_18"]
    )

assert train[INTERACTION].notna().all()
assert validation[INTERACTION].notna().all()

# --------------------------------------------------
# 2. Define new feature set
# --------------------------------------------------

interaction_numeric_features = (
    numeric_demand_features
    + numeric_weather_features
    + [INTERACTION]
)

interaction_features = (
    categorical_features
    + interaction_numeric_features
)

# Use the same Ridge architecture and alpha=1.0
interaction_model = build_pipeline(
    interaction_numeric_features
)

# --------------------------------------------------
# 3. Train on the same 2023 observations
# --------------------------------------------------

interaction_model.fit(
    train[interaction_features],
    train[TARGET]
)

# Predict the same 2024 observations
interaction_predictions = interaction_model.predict(
    validation[interaction_features]
)

assert len(interaction_predictions) == 8345

# --------------------------------------------------
# 4. Overall comparison
# --------------------------------------------------

print("\nOVERALL MODEL COMPARISON")
print("-" * 70)

overall_comparison = []

for name, pred in [
    ("Ridge + GFS", weather_predictions),
    ("Ridge + GFS + Winter Interaction",
     interaction_predictions)
]:

    overall_comparison.append({
        "Model": name,
        **evaluate(actual, pred)
    })

print(
    pd.DataFrame(overall_comparison)
    .round(2)
    .to_string(index=False)
)

# --------------------------------------------------
# 5. Winter high-demand comparison
# --------------------------------------------------

print("\nWINTER HIGH-DEMAND COMPARISON")
print("-" * 70)

winter_high_results = []

for name, pred in [
    ("Previous Day Baseline", baseline_predictions),
    ("Ridge + GFS", weather_predictions),
    ("Ridge + GFS + Winter Interaction",
     interaction_predictions)
]:

    subset_actual = actual[winter_high_mask]
    subset_pred = pred[winter_high_mask]
    errors = subset_actual - subset_pred

    winter_high_results.append({
        "Model": name,
        "Observations": len(errors),
        "MAE_MW": np.abs(errors).mean(),
        "RMSE_MW": np.sqrt(np.mean(errors ** 2)),
        "Bias_MW": errors.mean(),
        "Underpredicted_Hours": int((errors > 0).sum()),
        "Underprediction_Percent": 100 * (errors > 0).mean()
    })

print(
    pd.DataFrame(winter_high_results)
    .round(2)
    .to_string(index=False)
)

# --------------------------------------------------
# 6. Check whether summer performance changes
# --------------------------------------------------

summer_mask = validation[
    "Date"
].dt.month.isin([6, 7, 8]).to_numpy()

summer_high_mask = (
    summer_mask & (actual > THRESHOLD)
)

print("\nSUMMER HIGH-DEMAND COMPARISON")
print("-" * 70)

for name, pred in [
    ("Ridge + GFS", weather_predictions),
    ("Ridge + GFS + Winter Interaction",
     interaction_predictions)
]:

    metrics = evaluate(
        actual[summer_high_mask],
        pred[summer_high_mask]
    )

    print(
        f"{name}: "
        f"MAE = {metrics['MAE_MW']:,.2f} MW, "
        f"Bias = {metrics['Bias_MW']:+,.2f} MW"
    )

# --------------------------------------------------
# 7. Examine winter interaction coefficients
# --------------------------------------------------

preprocessor = interaction_model.named_steps[
    "preprocessing"
]

ridge = interaction_model.named_steps[
    "regression"
]

feature_names = preprocessor.get_feature_names_out()

coefficients = pd.Series(
    ridge.coef_,
    index=feature_names
)

print("\nSTANDARDIZED WEATHER COEFFICIENTS")
print("-" * 70)

for name in [
    "gfs_heating_degree_hour_18",
    "gfs_cooling_degree_hour_18",
    INTERACTION
]:

    key = f"numerical__{name}"

    print(
        f"{name}: {coefficients.loc[key]:+,.2f}"
    )

print(
    "\nCoefficient units: MW per one training "
    "standard deviation of each numeric feature."
)

print("\nWINTER INTERACTION EXPERIMENT: PASS")



# --------------------------------------------------
# Stage 6D.5
# Interaction trade-off and physical-unit coefficients
# --------------------------------------------------

print("\nGRIDPULSE - INTERACTION TRADE-OFF DIAGNOSTIC")
print("=" * 70)

# --------------------------------------------------
# 1. Compare all high-demand validation hours
# --------------------------------------------------

all_high_mask = actual > THRESHOLD

assert int(all_high_mask.sum()) == 731

print("\nALL HIGH-DEMAND HOURS")
print("-" * 70)

high_results = []

for name, pred in [
    ("Previous Day Baseline", baseline_predictions),
    ("Ridge + GFS", weather_predictions),
    ("Ridge + GFS + Winter Interaction",
     interaction_predictions)
]:

    high_actual = actual[all_high_mask]
    high_pred = pred[all_high_mask]

    errors = high_actual - high_pred

    high_results.append({
        "Model": name,
        "Observations": len(errors),
        "MAE_MW": np.abs(errors).mean(),
        "RMSE_MW": np.sqrt(np.mean(errors ** 2)),
        "Bias_MW": errors.mean(),
        "Underprediction_Percent": (
            100 * (errors > 0).mean()
        )
    })

print(
    pd.DataFrame(high_results)
    .round(2)
    .to_string(index=False)
)

# --------------------------------------------------
# 2. Compare overall winter performance
# --------------------------------------------------

print("\nALL WINTER HOURS")
print("-" * 70)

assert int(winter_mask.sum()) == 1745

winter_results = []

for name, pred in [
    ("Previous Day Baseline", baseline_predictions),
    ("Ridge + GFS", weather_predictions),
    ("Ridge + GFS + Winter Interaction",
     interaction_predictions)
]:

    metrics = evaluate(
        actual[winter_mask],
        pred[winter_mask]
    )

    winter_results.append({
        "Model": name,
        "Observations": int(winter_mask.sum()),
        **metrics
    })

print(
    pd.DataFrame(winter_results)
    .round(2)
    .to_string(index=False)
)

# --------------------------------------------------
# 3. Convert standardized coefficients
#    to original feature units
# --------------------------------------------------

print("\nWEATHER COEFFICIENTS IN ORIGINAL UNITS")
print("-" * 70)

# Retrieve the fitted StandardScaler.
scaler = (
    interaction_model
    .named_steps["preprocessing"]
    .named_transformers_["numerical"]
)

# The numeric columns were passed to the scaler
# in this exact order.
scales = dict(
    zip(
        interaction_numeric_features,
        scaler.scale_
    )
)

# Retrieve fitted Ridge coefficients.
ridge = interaction_model.named_steps[
    "regression"
]

feature_names = (
    interaction_model.named_steps["preprocessing"]
    .get_feature_names_out()
)

standardized_coefficients = pd.Series(
    ridge.coef_,
    index=feature_names
)

original_coefficients = {}

for feature in (
    numeric_weather_features + [INTERACTION]
):

    key = f"numerical__{feature}"

    original_coefficients[feature] = (
        standardized_coefficients.loc[key]
        / scales[feature]
    )

    print(
        f"{feature}: "
        f"{original_coefficients[feature]:+,.2f} MW"
        " per degree of feature exposure"
    )

# --------------------------------------------------
# 4. Interpret the model's heating slopes
# --------------------------------------------------

general_heating_slope = (
    original_coefficients[
        "gfs_heating_degree_hour_18"
    ]
)

winter_heating_slope = (
    general_heating_slope
    + original_coefficients[INTERACTION]
)

cooling_slope = (
    original_coefficients[
        "gfs_cooling_degree_hour_18"
    ]
)

print("\nINTERPRETED TEMPERATURE-EXPOSURE SLOPES")
print("-" * 70)

print(
    "Heating slope outside winter:",
    f"{general_heating_slope:+,.2f} MW"
    " per degree of heating exposure"
)

print(
    "Heating slope during winter:",
    f"{winter_heating_slope:+,.2f} MW"
    " per degree of heating exposure"
)

print(
    "Cooling slope:",
    f"{cooling_slope:+,.2f} MW"
    " per degree of cooling exposure"
)

print(
    "\nThese are conditional model slopes, "
    "not causal estimates."
)

print("\nINTERACTION TRADE-OFF DIAGNOSTIC: PASS")



# --------------------------------------------------
# Stage 6D.6
# Freeze the selected model and experiment metadata
# --------------------------------------------------

import json
import joblib
import sklearn
from datetime import datetime, timezone

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = (
    MODEL_DIR / "ridge_gfs_winter_interaction_v1.joblib"
)

METADATA_PATH = (
    MODEL_DIR / "ridge_gfs_winter_interaction_v1.json"
)

# --------------------------------------------------
# 1. Save the trained 2023-only model
# --------------------------------------------------

joblib.dump(interaction_model, MODEL_PATH)

# --------------------------------------------------
# 2. Document model configuration and evaluation
# --------------------------------------------------

overall_metrics = evaluate(
    actual,
    interaction_predictions
)

high_metrics = evaluate(
    actual[all_high_mask],
    interaction_predictions[all_high_mask]
)

winter_metrics = evaluate(
    actual[winter_mask],
    interaction_predictions[winter_mask]
)

winter_high_metrics = evaluate(
    actual[winter_high_mask],
    interaction_predictions[winter_high_mask]
)

metadata = {
    "model_name": "Ridge GFS Winter Interaction",
    "version": "1.0",
    "algorithm": "Ridge Regression",
    "ridge_alpha": 1.0,

    "training_year": 2023,
    "training_observations": len(train),

    "validation_year": 2024,
    "validation_observations": len(validation),

    "target": TARGET,

    "categorical_features": categorical_features,
    "numeric_features": interaction_numeric_features,
    "feature_order": interaction_features,

    "temperature_reference_celsius": 18.0,

    "high_demand_threshold_mw": THRESHOLD,

    "validation_results": {
        "overall": overall_metrics,
        "high_demand": high_metrics,
        "winter": winter_metrics,
        "winter_high_demand": winter_high_metrics
    },

    "weather_source": "Open-Meteo Previous Runs API",
    "weather_model": "ncep_gfs_global",
    "weather_variable": "temperature_2m_previous_day1",

    "forecast_design": (
        "Retrospective approximately 24-hour-lead "
        "weather forecast experiment"
    ),

    "limitations": [
        "2024 validation excludes 439 hours with unavailable GFS forecasts",
        "Weather input is not verified as one fixed daily forecast issuance",
        "Toronto weather represents only one location in Ontario",
        "2024 was used repeatedly for model development",
        "High-demand subgroup is identified using observed target values",
        "2025 independent test has not been performed"
    ],

    "scikit_learn_version": sklearn.__version__,
    "saved_at_utc": datetime.now(timezone.utc).isoformat()
}

with open(METADATA_PATH, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)

# --------------------------------------------------
# 3. Reload and validate the saved model
# --------------------------------------------------

reloaded_model = joblib.load(MODEL_PATH)

reloaded_predictions = reloaded_model.predict(
    validation[interaction_features]
)

assert np.allclose(
    reloaded_predictions,
    interaction_predictions
)

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    saved_metadata = json.load(file)

assert saved_metadata["training_year"] == 2023
assert saved_metadata["training_observations"] == 8539

assert saved_metadata["validation_year"] == 2024
assert saved_metadata["validation_observations"] == 8345

assert saved_metadata["feature_order"] == interaction_features

print("\nGRIDPULSE - MODEL FREEZE")
print("=" * 70)

print("Model:", metadata["model_name"])
print("Version:", metadata["version"])

print("\nTraining year:", metadata["training_year"])
print("Training rows:", metadata["training_observations"])

print("\nValidation year:", metadata["validation_year"])
print("Validation rows:", metadata["validation_observations"])

print("\nFrozen validation MAE:")
print(f"{overall_metrics['MAE_MW']:,.2f} MW")

print("\nFrozen high-demand MAE:")
print(f"{high_metrics['MAE_MW']:,.2f} MW")

print("\nModel saved to:")
print(MODEL_PATH)

print("\nMetadata saved to:")
print(METADATA_PATH)

print("\nMODEL RELOAD VALIDATION: PASS")
print("MODEL SPECIFICATION FROZEN")

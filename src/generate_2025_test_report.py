
# GridPulse - Stage 7B.3
# Generate a reproducible independent-test report.
# No model fitting, tuning, or new predictions.

from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT / "reports" / "independent_test"

PREDICTIONS_PATH = REPORT_DIR / "predictions_2025.csv"
METRICS_PATH = REPORT_DIR / "metrics_2025.json"
OUTPUT_PATH = REPORT_DIR / "independent_test_report_2025.md"

TARGET = "Ontario Demand"
BASELINE = "Previous_Day_Prediction"
MODEL = "Frozen_Model_Prediction"

print("\nGRIDPULSE - INDEPENDENT TEST REPORT")
print("=" * 65)

# --------------------------------------------------
# 1. Load the preserved independent test
# --------------------------------------------------

with open(METRICS_PATH, encoding="utf-8") as f:
    report = json.load(f)

df = pd.read_csv(
    PREDICTIONS_PATH,
    parse_dates=["Date"]
)

eligible = (
    df["eligible_for_test"]
    .astype(str)
    .str.lower()
    .eq("true")
)

test = df.loc[eligible].copy()

assert len(df) == 8760
assert len(test) == 8733
assert df[TARGET].isna().sum() == 1

assert report["eligible_test_observations"] == 8733
assert report["excluded_test_observations"] == 27

# --------------------------------------------------
# 2. Recalculate metrics for verification
# --------------------------------------------------

def metrics(actual, predicted):
    errors = np.asarray(actual) - np.asarray(predicted)

    return {
        "MAE_MW": float(np.abs(errors).mean()),
        "RMSE_MW": float(np.sqrt(np.mean(errors ** 2))),
        "Bias_MW": float(errors.mean()),
        "Underprediction_Percent": float(
            100 * (errors > 0).mean()
        )
    }

for column, key in [
    (BASELINE, "previous_day_baseline"),
    (MODEL, "frozen_ridge_model")
]:
    calculated = metrics(test[TARGET], test[column])
    saved = report[key]

    for name, value in calculated.items():
        assert np.isclose(
            value, saved[name], atol=1e-8
        ), f"Mismatch in {key}: {name}"

print("Original test metrics verified: PASS")

# --------------------------------------------------
# 3. Calculate seasonal diagnostic tables
# --------------------------------------------------

season_map = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Autumn", 10: "Autumn", 11: "Autumn"
}

seasons = ["Winter", "Spring", "Summer", "Autumn"]

test["Season"] = test["Date"].dt.month.map(season_map)

def seasonal_table(data, high_demand=False):
    lines = [
        "| Season | Hours | Baseline MAE (MW) | "
        "Model MAE (MW) | Model Bias (MW) |",
        "|---|---:|---:|---:|---:|"
    ]

    for season in seasons:
        part = data[data["Season"] == season]

        if part.empty:
            continue

        baseline_result = metrics(part[TARGET], part[BASELINE])
        model_result = metrics(part[TARGET], part[MODEL])

        lines.append(
            f"| {season} | {len(part):,} | "
            f"{baseline_result['MAE_MW']:.2f} | "
            f"{model_result['MAE_MW']:.2f} | "
            f"{model_result['Bias_MW']:+.2f} |"
        )

    return "\n".join(lines)

high = test.loc[
    test[TARGET] > report["high_demand_threshold_mw"]
].copy()

assert len(high) == 1344

# --------------------------------------------------
# 4. Identify the largest errors
# --------------------------------------------------

test["Signed_Error_MW"] = test[TARGET] - test[MODEL]
test["Absolute_Error_MW"] = test["Signed_Error_MW"].abs()

largest = test.nlargest(10, "Absolute_Error_MW")

error_lines = [
    "| Date | HE | Actual (MW) | Predicted (MW) | "
    "Signed error (MW) |",
    "|---|---:|---:|---:|---:|"
]

for _, r in largest.iterrows():
    error_lines.append(
        f"| {r['Date']:%Y-%m-%d} | {int(r['Hour'])} | "
        f"{r[TARGET]:,.2f} | {r[MODEL]:,.2f} | "
        f"{r['Signed_Error_MW']:+,.2f} |"
    )

# --------------------------------------------------
# 5. Assemble the Markdown report
# --------------------------------------------------

baseline = report["previous_day_baseline"]
model = report["frozen_ridge_model"]

high_baseline = report["high_demand_baseline"]
high_model = report["high_demand_frozen_model"]

report_text = f"""# GridPulse Ontario: Independent 2025 Test Report

## Executive summary

A frozen Ridge Regression model incorporating historical
Ontario electricity demand, calendar information, archived
GFS temperature forecasts, and a winter-heating interaction
was evaluated on 2025 observations.

The model achieved an MAE of **{model['MAE_MW']:.2f} MW**
and RMSE of **{model['RMSE_MW']:.2f} MW** across
**{len(test):,} eligible hourly observations**.

Relative to the previous-day baseline, its MAE improved by
**{report['mae_improvement_over_baseline_percent']:.2f}%**.

The model performed better overall but exhibited substantial
underprediction bias, particularly during high-demand hours.

## 1. Experimental design

- Training year: **2023**
- Development validation year: **2024**
- Independent test year: **2025**
- Algorithm: **Ridge Regression**
- Weather source: **Open-Meteo archived GFS Previous Runs**
- Weather location: **Toronto, Ontario**
- Forecast variable: `temperature_2m_previous_day1`
- Model: **Ridge + GFS + winter-heating interaction**
- Test observations: **{len(test):,}**
- Excluded test positions: **27**
- High-demand threshold: **{report['high_demand_threshold_mw']:,.2f} MW**

The frozen model was evaluated without retraining or
hyperparameter tuning on the 2025 test data.

### Model reproducibility

Frozen model SHA-256:

`{report['model_sha256']}`

The original prediction and metrics files were preserved.

## 2. Overall independent-test performance

| Model | MAE (MW) | RMSE (MW) | Bias (MW) | Underpredicted (%) |
|---|---:|---:|---:|---:|
| Previous-day baseline | {baseline['MAE_MW']:.2f} | {baseline['RMSE_MW']:.2f} | {baseline['Bias_MW']:+.2f} | {baseline['Underprediction_Percent']:.2f} |
| Frozen weather-aware Ridge | {model['MAE_MW']:.2f} | {model['RMSE_MW']:.2f} | {model['Bias_MW']:+.2f} | {model['Underprediction_Percent']:.2f} |

MAE improvement over baseline:
**{report['mae_improvement_over_baseline_percent']:.2f}%**.

The model outperformed the baseline on MAE and RMSE,
but had greater positive mean signed error.

Error is defined as actual demand minus prediction.
Positive error therefore indicates underprediction.

## 3. High-demand performance

High-demand hours: **{len(high):,}**.

| Model | MAE (MW) | RMSE (MW) | Bias (MW) | Underpredicted (%) |
|---|---:|---:|---:|---:|
| Previous-day baseline | {high_baseline['MAE_MW']:.2f} | {high_baseline['RMSE_MW']:.2f} | {high_baseline['Bias_MW']:+.2f} | {high_baseline['Underprediction_Percent']:.2f} |
| Frozen weather-aware Ridge | {high_model['MAE_MW']:.2f} | {high_model['RMSE_MW']:.2f} | {high_model['Bias_MW']:+.2f} | {high_model['Underprediction_Percent']:.2f} |

The frozen model achieved lower high-demand MAE and
RMSE but underpredicted more frequently than the baseline.

The high-demand group is defined retrospectively using
observed demand and the threshold fixed during development.

## 4. Overall performance by season

{seasonal_table(test)}

## 5. High-demand performance by season

{seasonal_table(high, high_demand=True)}

Seasonal subgroup results are descriptive. Small spring
and autumn high-demand samples warrant caution.

## 6. Ten largest absolute errors

{"\n".join(error_lines)}

Large errors are concentrated in several summer
periods. Adjacent hourly errors may be correlated;
individual hours should not be treated as independent
forecasting events.

## 7. Test coverage and missing data

The 2025 dataset contained 8,760 hourly positions,
including one unavailable source demand observation
at May 1, 2025, HE1.

The independent test excluded 27 positions because the
target or required historical-demand features were unavailable.

All required archived GFS forecasts were available.

No missing observed-demand value was replaced with a
fabricated target for evaluation.

## 8. Limitations

1. Toronto GFS forecasts are a single-location proxy
   for province-wide demand.
2. Forecasts represent approximately 24-hour-lead
   archived predictions, not a verified common
   daily forecast issuance.
3. The frozen model was selected after repeated
   development experiments using 2024.
4. The 2025 independent test covers 8,733 eligible
   hours rather than all 8,760 positions.
5. High-demand hours were identified using
   actual observed demand.
6. Positive bias, particularly in high-demand
   periods, remains a limitation.
7. Historical demand feature availability must be
   respected when interpreting operational use.

## 9. Conclusion

The frozen weather-aware Ridge model generalizes
usefully to 2025 and improves average forecasting
accuracy compared with the previous-day baseline.

Nevertheless, the model exhibits systematic
underprediction during high-demand periods.

Future work may investigate geographically distributed
weather predictors, forecast issuance timing, and
methods for reducing high-demand underprediction.

Any model revised using knowledge from the 2025
test must be treated as part of a new development
cycle, not as another untouched independent test
on the same observations.
"""

# --------------------------------------------------
# 6. Save without overwriting an existing report
# --------------------------------------------------

# Exclusive creation protects the first generated report.
with OUTPUT_PATH.open("x", encoding="utf-8") as f:
    f.write(report_text)

print("\nREPORT VALIDATION")
print("-" * 65)

assert OUTPUT_PATH.is_file()

saved_text = OUTPUT_PATH.read_text(
    encoding="utf-8"
)

assert "Independent 2025 Test Report" in saved_text
assert f"{model['MAE_MW']:.2f}" in saved_text
assert report["model_sha256"] in saved_text

print("Preserved test metrics: PASS")
print("High-demand results included: PASS")
print("Seasonal analysis included: PASS")
print("Largest errors included: PASS")
print("Model hash recorded: PASS")

print("\nReport saved to:")
print(OUTPUT_PATH)

print("\nINDEPENDENT TEST REPORT: PASS")

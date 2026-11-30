# GridPulse Ontario: Independent 2025 Test Report

## Executive summary

A frozen Ridge Regression model incorporating historical
Ontario electricity demand, calendar information, archived
GFS temperature forecasts, and a winter-heating interaction
was evaluated on 2025 observations.

The model achieved an MAE of **566.13 MW**
and RMSE of **731.79 MW** across
**8,733 eligible hourly observations**.

Relative to the previous-day baseline, its MAE improved by
**25.42%**.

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
- Test observations: **8,733**
- Excluded test positions: **27**
- High-demand threshold: **19,221.45 MW**

The frozen model was evaluated without retraining or
hyperparameter tuning on the 2025 test data.

### Model reproducibility

Frozen model SHA-256:

`ad2e9e518ebdba9da4943d0368cfe1b8a6aea5ec2d4f127979fba580fde67469`

The original prediction and metrics files were preserved.

## 2. Overall independent-test performance

| Model | MAE (MW) | RMSE (MW) | Bias (MW) | Underpredicted (%) |
|---|---:|---:|---:|---:|
| Previous-day baseline | 759.11 | 1031.49 | +7.05 | 49.54 |
| Frozen weather-aware Ridge | 566.13 | 731.79 | +279.67 | 67.46 |

MAE improvement over baseline:
**25.42%**.

The model outperformed the baseline on MAE and RMSE,
but had greater positive mean signed error.

Error is defined as actual demand minus prediction.
Positive error therefore indicates underprediction.

## 3. High-demand performance

High-demand hours: **1,344**.

| Model | MAE (MW) | RMSE (MW) | Bias (MW) | Underpredicted (%) |
|---|---:|---:|---:|---:|
| Previous-day baseline | 862.59 | 1169.78 | +416.07 | 65.92 |
| Frozen weather-aware Ridge | 823.58 | 1017.72 | +728.05 | 86.01 |

The frozen model achieved lower high-demand MAE and
RMSE but underpredicted more frequently than the baseline.

The high-demand group is defined retrospectively using
observed demand and the threshold fixed during development.

## 4. Overall performance by season

| Season | Hours | Baseline MAE (MW) | Model MAE (MW) | Model Bias (MW) |
|---|---:|---:|---:|---:|
| Winter | 2,160 | 651.55 | 499.39 | +300.86 |
| Spring | 2,181 | 749.81 | 539.84 | +219.82 |
| Summer | 2,208 | 1009.13 | 741.31 | +295.99 |
| Autumn | 2,184 | 622.01 | 481.29 | +302.00 |

## 5. High-demand performance by season

| Season | Hours | Baseline MAE (MW) | Model MAE (MW) | Model Bias (MW) |
|---|---:|---:|---:|---:|
| Winter | 674 | 647.20 | 606.97 | +554.94 |
| Spring | 16 | 1068.12 | 1324.91 | +1295.85 |
| Summer | 622 | 1103.93 | 1050.47 | +901.61 |
| Autumn | 32 | 605.53 | 724.87 | +716.74 |

Seasonal subgroup results are descriptive. Small spring
and autumn high-demand samples warrant caution.

## 6. Ten largest absolute errors

| Date | HE | Actual (MW) | Predicted (MW) | Signed error (MW) |
|---|---:|---:|---:|---:|
| 2025-06-22 | 22 | 21,668.00 | 18,217.83 | +3,450.17 |
| 2025-06-22 | 23 | 20,384.00 | 16,958.34 | +3,425.66 |
| 2025-07-24 | 21 | 22,428.00 | 19,145.05 | +3,282.95 |
| 2025-06-22 | 21 | 22,656.00 | 19,419.93 | +3,236.07 |
| 2025-06-22 | 24 | 19,276.00 | 16,061.58 | +3,214.42 |
| 2025-07-24 | 22 | 21,183.00 | 17,989.22 | +3,193.78 |
| 2025-04-02 | 17 | 19,492.00 | 16,455.42 | +3,036.58 |
| 2025-07-05 | 22 | 19,892.00 | 16,915.64 | +2,976.36 |
| 2025-07-05 | 21 | 20,818.00 | 17,844.21 | +2,973.79 |
| 2025-07-31 | 15 | 17,364.00 | 20,336.61 | -2,972.61 |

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

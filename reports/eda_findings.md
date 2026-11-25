# Exploratory Data Analysis Findings | GridPulse

**Project:** Weather-Aware Electricity Demand Forecasting and Peak-Demand Risk Assessment for Ontario

**Dataset:** IESO Hourly Demand, 2023–2025

## 1. Data Overview

The processed dataset contains 26,304 expected date-hour records, of which 26,303 contain observed demand measurements.

One original observation is unavailable: May 1, 2025, Hour Ending 01. This observation is retained as a flagged missing record rather than imputed.

## 2. Overall Demand Distribution

Across all observed records:

- Mean demand: 16,086.96 MW
- Median demand: 15,901.00 MW
- Standard deviation: 2,330.11 MW
- Minimum demand: 10,859 MW
- Maximum demand: 24,862 MW
- Skewness: 0.4203

The demand distribution exhibits moderate positive skewness. The mean exceeds the median, indicating that higher-demand observations influence the overall average.

**Modelling implication:** Evaluate prediction errors across the entire demand distribution and separately during high-demand periods.

## 3. Daily Demand Patterns

Average demand varies considerably across the 24-hour reporting cycle.

- Both weekday and weekend profiles reach their maximum average demand at Hour Ending (HE) 18.
- Weekday HE18 mean: 18,389.03 MW.
- Weekend HE18 mean: 17,525.30 MW.
- Weekday minimum average demand occurs at HE03.
- Weekend minimum average demand occurs at HE04.

**Modelling implication:** Investigate hour of day, day of week, and interactions between calendar features.

## 4. Seasonal and Annual Patterns

Monthly mean electricity demand is generally elevated during summer and winter, with lower values during spring and autumn.

The highest monthly mean in the analyzed period occurred in July 2025 at 18,599.63 MW.

The lowest monthly mean occurred in May 2023 at 13,920.36 MW.

**Modelling implication:** Investigate seasonal features, historical demand trends, and weather variables.

## 5. High-Demand Event Analysis

Using 2023–2024 development data:

- Observations: 17,544
- Exploratory threshold: 19,624.85 MW (95th percentile)
- High-demand observations: 878
- Overall high-demand frequency: approximately 5%
- July high-demand frequency: 22.58%
- High-demand observations during June–August: 619 of 878 (70.5%)

High-demand events are concentrated in summer, particularly July. However, most July observations remain below the high-demand threshold.

**Modelling implication:** Consider classification models incorporating weather, time-of-day, calendar and historical-demand features. Evaluate class imbalance using recall, precision, PR-AUC and other suitable metrics.

## 6. Methodological Limitations

- EDA demonstrates patterns and associations, not causality.
- Weather has not yet been incorporated.
- Full-period descriptive EDA includes the proposed 2025 test period; these descriptive findings must not be used to tune models or select thresholds based on test outcomes.
- The classification threshold is a statistical definition, not an official grid-emergency threshold.
- Operational forecasting will require features available at prediction time, including appropriately issued weather forecasts.

## 7. Next Steps

1. Finalize forecasting horizon and evaluation protocol.
2. Engineer leakage-safe calendar and historical-demand features.
3. Build simple forecasting baselines.
4. Integrate historical weather data with appropriate temporal alignment.
5. Train and evaluate more advanced regression and classification models.

**Status:** Initial demand-only EDA completed.
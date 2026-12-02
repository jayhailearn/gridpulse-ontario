
# GridPulse

## Weather-Aware Electricity Demand Forecasting for Ontario



**[Explore the Live Dashboard](https://gridpulse-ontario.streamlit.app/)**

The interactive dashboard presents the preserved independent 2025 forecasting evaluation through four analytical views:

- **Overview:** Overall forecasting accuracy and comparison with the previous-day baseline.
- **Forecast Explorer:** Hourly observed demand and model predictions for selected dates.
- **High-Demand Analysis:** Forecasting accuracy, error distribution, and underprediction during high-demand periods.
- **Seasonal Analysis:** Monthly high-demand observations, underprediction rates, and supporting results.

The dashboard displays historical evaluation results and does not generate live electricity demand forecasts.


### Dashboard Preview

![GridPulse dashboard showing the independent 2025 Ontario electricity demand forecasting evaluation](reports/figures/dashboard_overview.png)

*GridPulse Overview dashboard displaying the independent 2025 evaluation results.*


GridPulse is a machine learning project focused on forecasting hourly electricity demand in Ontario and examining periods of unusually high demand.

The project combines historical electricity demand, archived weather forecasts, and calendar information to investigate how weather and demand patterns can improve short-term forecasting accuracy.

The project evaluates a weather-aware Ridge Regression model against historical-demand baselines and presents the independent 2025 evaluation results through an interactive Streamlit dashboard.


## Key Results

The weather-aware Ridge Regression model was evaluated against a previous-day baseline using 8,733 eligible hourly observations from the independent 2025 test period.

| Metric | Previous-Day Baseline | Weather-Aware Ridge |
|---|---:|---:|
| Mean absolute error (MAE) | 759.11 MW | **566.13 MW** |
| Root mean squared error (RMSE) | 1,031.49 MW | **731.79 MW** |

The Ridge model reduced overall MAE by **25.42%** relative to the previous-day baseline.

During high-demand periods, the model achieved a lower MAE than the baseline (823.58 MW versus 862.59 MW), but it underestimated actual demand in **86.01%** of those observations.

These results demonstrate improved average forecasting accuracy alongside a persistent underprediction limitation. The full evaluation methodology, supporting evidence, and limitations are documented below.


## Project Objectives

1. Forecast Ontario's hourly electricity demand using historical demand, weather, and calendar features.
2. Identify periods of unusually high electricity demand and evaluate forecasting performance during those periods.
3. Compare machine learning models with simple forecasting baselines.
4. Examine the relationship between weather conditions, seasonal patterns, and electricity demand.
5. Develop an interactive dashboard for exploring demand patterns and forecasting results.

## Data Sources

**Electricity demand**

Historical hourly electricity demand data were obtained from the [Independent Electricity System Operator (IESO)](https://www.ieso.ca/).

The analysis covers 2023 through 2025.

**Weather data**

Historical weather information and archived Global Forecast System (GFS) forecasts were accessed through [Open-Meteo](https://open-meteo.com/).

Toronto weather observations and forecasts were used as a proxy for weather conditions affecting Ontario's electricity demand.


## Tools and Technologies

GridPulse was developed using Python 3.13 and the following technologies:

| Technology | Application |
|---|---|
| Python | Data processing, feature engineering, modelling, and evaluation |
| pandas and NumPy | Data preparation, manipulation, and numerical calculations |
| scikit-learn | Ridge Regression modelling and forecasting evaluation |
| Matplotlib | Exploratory analysis and static visualizations |
| Plotly | Interactive forecasting and high-demand visualizations |
| Streamlit | Interactive multipage analytics dashboard |
| holidays | Ontario public holiday features |
| Git and GitHub | Version control and source code management |

The forecasting workflow includes scripts for data preparation, exploratory analysis, feature engineering, model development, and independent evaluation.

The Streamlit dashboard provides an interactive interface for examining the preserved 2025 evaluation results. It is deployed through Streamlit Community Cloud.

## Forecasting Methodology

The forecasting workflow was developed in stages, beginning with historical-demand baselines and progressing to models incorporating calendar and weather information.

The final selected model is a Ridge Regression model that uses archived GFS temperature forecasts and an interaction feature representing winter heating demand.

The dataset was divided chronologically:

| Period | Purpose |
|---|---|
| 2023 | Model training |
| 2024 | Model development and validation |
| 2025 | Independent evaluation |

Model selection was completed before the 2025 test results were examined. The selected model was then evaluated on the 2025 data without retraining.

### Model Features

The selected model uses:

- Historical electricity demand at 24, 48, and 168-hour lags
- Previous calendar-day mean demand
- Hour of day, day of week, and month
- Ontario public holidays
- Heating and cooling degree-hours derived from forecast temperature
- An interaction feature representing winter heating demand

These features capture recurring demand patterns while allowing temperature forecasts to contribute to the prediction.

## Independent 2025 Evaluation

The selected model was evaluated against a previous-day demand baseline using 8,733 eligible hourly observations from 2025.

### Overall Forecasting Performance

| Metric | Previous-Day Baseline | Weather-Aware Ridge |
|---|---:|---:|
| MAE (MW) | 759.11 | **566.13** |
| RMSE (MW) | 1,031.49 | **731.79** |
| Mean signed error (MW) | +7.05 | +279.67 |

The weather-aware Ridge model achieved a **25.42% reduction in mean absolute error (MAE)** compared with the previous-day baseline.

The improvement was also reflected in RMSE, indicating a reduction in larger forecasting errors.

However, the positive mean signed error shows that the model tended to underestimate actual demand. This is an important limitation, particularly during high-demand periods.

### Performance During High-Demand Hours

High-demand hours were defined using a threshold of 19,221.45 MW, established from the development data before the independent evaluation.

The 2025 test period contained 1,344 observations above this threshold.

| Metric | Previous-Day Baseline | Weather-Aware Ridge |
|---|---:|---:|
| High-demand MAE (MW) | 862.59 | **823.58** |
| High-demand RMSE (MW) | 1,169.78 | **1,017.72** |
| High-demand bias (MW) | +416.07 | +728.05 |

The weather-aware model reduced both MAE and RMSE during high-demand periods, although the improvement in MAE was smaller than that observed across the full test set.

The model underestimated actual demand in **86.01% of high-demand hours**.

This suggests that while the selected features improve overall forecasting accuracy, the model remains less reliable when demand is unusually high.

## Data Quality and Evaluation

Data quality checks were performed before model development and evaluation.

The original IESO demand data for 2025 contained one missing hourly observation:

**May 1, 2025, Hour Ending 1 (HE1).**

Rather than replacing the missing demand value with an estimated measurement, the dataset retains a placeholder record identifying the missing observation.

Since lag-based features require historical demand values, this missing observation also affects subsequent feature calculations.

A total of 27 hourly positions were excluded from the independent evaluation, leaving 8,733 eligible observations.

The selected model was frozen before examining the 2025 prediction errors. The original independent-test predictions and evaluation metrics were preserved for reference.

## Limitations

The results should be interpreted in the context of several limitations.

**Geographic representation:** Toronto weather data are used as a proxy for conditions across Ontario. This does not fully represent regional weather differences or their effects on electricity demand.

**Weather forecast timing:** The archived GFS inputs represent approximately 24-hour-lead forecasts. They do not establish a verified single daily forecast issuance schedule.

**High-demand forecasting:** Despite improvements in overall accuracy, the model systematically underpredicts many high-demand observations.

**Operational readiness:** The evaluation is retrospective. Additional work would be required to verify data availability at forecast issuance time and establish a reliable operational forecasting process.

The project therefore demonstrates a weather-aware forecasting approach rather than a deployed electricity demand forecasting system.

## Results and Supporting Files

The repository includes the original independent-test results and supporting analyses.

- [Independent 2025 Test Report](reports/independent_test/independent_test_report_2025.md)
- [Original Test Metrics](reports/independent_test/metrics_2025.json)
- [Independent Test Predictions](reports/independent_test/predictions_2025.csv)

Figures illustrating the relationship between temperature and electricity demand, including seasonal effects, are available in [`reports/figures/`](reports/figures/).

Source scripts for data preparation, model development, and evaluation are available in [`src/`](src/).


## Running the Dashboard Locally

The interactive dashboard can be run using the preserved independent 2025 evaluation results included in this repository. Running the dashboard does not require retraining the forecasting model or downloading the original demand and weather datasets.

### Requirements

- Python 3.13
- Git
- The Python packages listed in `requirements.txt`

### Installation

Clone the repository and navigate to the project directory:

```bash
git clone https://github.com/jayhailearn/gridpulse-ontario.git
cd gridpulse-ontario
```

Create and activate a virtual environment:

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS/Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

### Launch the Dashboard

From the repository root, run:

```bash
python -m streamlit run app/dashboard.py
```

Streamlit will display a local address, typically `http://localhost:8501`, where the dashboard can be opened in a web browser.

The application provides four analytical pages: Overview, Forecast Explorer, High-Demand Analysis, and Seasonal Analysis.

The dashboard reads the preserved predictions from `reports/independent_test/predictions_2025.csv`. These are historical evaluation outputs, not live electricity demand forecasts.

Reproducing the complete modelling workflow requires additional source data and preprocessing steps, as described in the following section.


## Reproducibility

The analysis was developed using Python 3.13. The Python dependencies used by the source scripts are specified in [`requirements.txt`](requirements.txt).

The repository includes the code for data preparation, feature engineering, exploratory analysis, model development, and evaluation. Raw and processed datasets, intermediate data products, and serialized models are excluded from version control.

The analysis uses publicly available IESO electricity demand data and archived GFS forecasts accessed through Open-Meteo.

Reproducing the complete analysis requires obtaining the source datasets, preparing the historical demand and weather features, and fitting the selected model using the development data.

The original 2025 independent-test predictions, metrics, and evaluation report are retained in [`reports/independent_test/`](reports/independent_test/). These provide a record of the reported results without requiring access to the serialized model.

Reproduction may be affected by changes in external data availability, archived forecast coverage, or software dependencies.

The reported performance reflects a retrospective forecasting experiment and should not be interpreted as verified operational day-ahead forecasting performance.

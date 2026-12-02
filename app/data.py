
"""Shared data loading and evaluation functions for GridPulse."""

from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PREDICTIONS_FILE = (
    PROJECT_ROOT
    / "reports"
    / "independent_test"
    / "predictions_2025.csv"
)

HIGH_DEMAND_THRESHOLD = 19221.45

REQUIRED_COLUMNS = [
    "Date",
    "Hour",
    "Ontario Demand",
    "eligible_for_test",
    "Previous_Day_Prediction",
    "Frozen_Model_Prediction",
]


@st.cache_data
def load_predictions():
    """Load the preserved 2025 independent-test predictions."""
    return pd.read_csv(PREDICTIONS_FILE)


def get_test_data():
    """Return observations eligible for independent evaluation."""

    predictions = load_predictions()

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in predictions.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if not pd.api.types.is_bool_dtype(
        predictions["eligible_for_test"]
    ):
        raise ValueError(
            "eligible_for_test must contain Boolean values."
        )

    test_data = predictions.loc[
        predictions["eligible_for_test"]
    ].copy()

    forecast_columns = [
        "Ontario Demand",
        "Previous_Day_Prediction",
        "Frozen_Model_Prediction",
    ]

    if test_data[forecast_columns].isna().any().any():
        raise ValueError(
            "Eligible evaluation records contain missing values."
        )

    return test_data


def calculate_overall_metrics(test_data):
    """Calculate MAE and improvement from eligible observations."""

    actual = test_data["Ontario Demand"]
    baseline = test_data["Previous_Day_Prediction"]
    ridge = test_data["Frozen_Model_Prediction"]

    baseline_mae = (actual - baseline).abs().mean()
    ridge_mae = (actual - ridge).abs().mean()

    mae_improvement = (
        (baseline_mae - ridge_mae) / baseline_mae
    ) * 100

    return {
        "eligible_hours": len(test_data),
        "baseline_mae": float(baseline_mae),
        "ridge_mae": float(ridge_mae),
        "mae_improvement": float(mae_improvement),
    }


def get_high_demand_data(test_data):
    """Return eligible high-demand observations and errors."""

    high_demand_data = test_data.loc[
        test_data["Ontario Demand"] > HIGH_DEMAND_THRESHOLD
    ].copy()

    high_demand_data["Ridge_Error"] = (
        high_demand_data["Ontario Demand"]
        - high_demand_data["Frozen_Model_Prediction"]
    )

    high_demand_data["Baseline_Error"] = (
        high_demand_data["Ontario Demand"]
        - high_demand_data["Previous_Day_Prediction"]
    )

    return high_demand_data


def calculate_high_demand_metrics(high_demand_data):
    """Calculate forecasting metrics during high-demand hours."""

    if high_demand_data.empty:
        raise ValueError(
            "No eligible high-demand observations were found."
        )

    ridge_errors = high_demand_data["Ridge_Error"]
    baseline_errors = high_demand_data["Baseline_Error"]

    ridge_mae = ridge_errors.abs().mean()
    baseline_mae = baseline_errors.abs().mean()

    underprediction_percentage = (
        (ridge_errors > 0).mean() * 100
    )

    return {
        "high_demand_hours": len(high_demand_data),
        "baseline_mae": float(baseline_mae),
        "ridge_mae": float(ridge_mae),
        "underprediction_percentage": float(
            underprediction_percentage
        ),
    }


"""GridPulse Ontario electricity demand analytics dashboard."""

import streamlit as st

from data import (
    load_predictions,
    get_test_data,
    calculate_overall_metrics,
    get_high_demand_data,
    calculate_high_demand_metrics,
)

from overview import render_overview
from forecast_explorer import render_forecast_explorer
from high_demand import render_high_demand
from seasonal import render_seasonal_analysis


# ---------------------------------------------------------
# Application configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="GridPulse | Ontario Demand Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# Application-wide layout refinement
# ---------------------------------------------------------

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# Load shared evaluation data
# ---------------------------------------------------------

try:
    test_data = get_test_data()

    overall_metrics = calculate_overall_metrics(test_data)

    high_demand_data = get_high_demand_data(test_data)

    high_demand_metrics = calculate_high_demand_metrics(
        high_demand_data
    )

except (FileNotFoundError, ValueError, KeyError) as error:
    st.error(f"Unable to load GridPulse data: {error}")
    st.stop()


# ---------------------------------------------------------
# Individual pages
# ---------------------------------------------------------

def overview_page():
    render_overview(test_data, overall_metrics)


def forecast_page():
    render_forecast_explorer(test_data)


def high_demand_page():
    render_high_demand(
        high_demand_data,
        high_demand_metrics,
    )


def seasonal_page():
    render_seasonal_analysis(high_demand_data)


# ---------------------------------------------------------
# Navigation
# ---------------------------------------------------------

pages = [
    st.Page(
        overview_page,
        title="Overview",
        icon=":material/dashboard:",
        default=True,
    ),
    st.Page(
        forecast_page,
        title="Forecast Explorer",
        icon=":material/show_chart:",
    ),
    st.Page(
        high_demand_page,
        title="High-Demand Analysis",
        icon=":material/monitoring:",
    ),
    st.Page(
        seasonal_page,
        title="Seasonal Analysis",
        icon=":material/calendar_month:",
    ),
]

selected_page = st.navigation(
    pages,
    position="sidebar",
)



# ---------------------------------------------------------
# Sidebar project identity and evaluation context
# ---------------------------------------------------------

with st.sidebar:
    st.markdown("### ⚡ GridPulse")

    st.caption("Ontario Electricity Demand Analytics")

    st.divider()

    st.markdown("**EVALUATION CONTEXT**")

    st.caption("Evaluation period: 2025")
    st.caption("Forecasting model: Ridge Regression")
    st.caption("Comparison: Previous-day baseline")


    st.markdown("**DATA COVERAGE**")

    total_hours = len(load_predictions())
    eligible_hours = overall_metrics["eligible_hours"]
    excluded_hours = total_hours - eligible_hours

    coverage_percentage = (
        eligible_hours / total_hours * 100
    )

    st.progress(
        eligible_hours / total_hours,
        text=f"{coverage_percentage:.2f}% eligible",
    )

    st.caption(
        f"{eligible_hours:,} of {total_hours:,} "
        "2025 hours evaluated"
    )

    st.caption(
        f"{excluded_hours:,} hours excluded due to "
        "missing demand or unavailable model inputs."
    )


    st.divider()

    st.caption(
        "Forecasting performance is based on preserved "
        "independent-test predictions."
    )


# ---------------------------------------------------------
# Shared application header
# ---------------------------------------------------------

st.title("GridPulse")

st.caption(
    "Ontario Electricity Demand Analytics | "
    "Independent 2025 Evaluation"
)


# ---------------------------------------------------------
# Render selected page
# ---------------------------------------------------------

selected_page.run()

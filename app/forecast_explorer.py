
"""Interactive exploration of Ontario demand forecasts."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


ACTUAL_COLOR = "#19352A"
BASELINE_COLOR = "#087F5B"
RIDGE_COLOR = "#C6A348"


def render_forecast_explorer(test_data):
    """Display hourly forecasts and daily evaluation metrics."""

    st.divider()
    st.header("Forecast Explorer")

    st.write(
        "Compare actual Ontario electricity demand with "
        "the previous-day baseline and weather-aware "
        "Ridge forecasts for any selected day in 2025."
    )

    # Prepare eligible observations.
    explorer_data = test_data.copy()

    explorer_data["Date"] = pd.to_datetime(
        explorer_data["Date"]
    )

    explorer_data = explorer_data.sort_values(
        ["Date", "Hour"]
    )

    available_dates = sorted(
        explorer_data["Date"].dt.date.unique()
    )

    selected_date = st.selectbox(
        "Select a date",
        options=available_dates,
        index=0,
        format_func=lambda date: date.strftime("%B %d, %Y"),
    )

    daily_data = explorer_data.loc[
        explorer_data["Date"].dt.date == selected_date
    ].copy()

    # Forecast visualization
    fig_forecast = go.Figure()

    fig_forecast.add_trace(
        go.Scatter(
            x=daily_data["Hour"],
            y=daily_data["Ontario Demand"],
            mode="lines+markers",
            name="Actual Demand",
            line=dict(
                color=ACTUAL_COLOR,
                width=3,
            ),
            marker=dict(size=5),
            hovertemplate=(
                "Hour ending %{x}<br>"
                "Actual: %{y:,.0f} MW"
                "<extra></extra>"
            ),
        )
    )

    fig_forecast.add_trace(
        go.Scatter(
            x=daily_data["Hour"],
            y=daily_data["Previous_Day_Prediction"],
            mode="lines+markers",
            name="Previous-Day Baseline",
            line=dict(
                color=BASELINE_COLOR,
                width=2,
                dash="dash",
            ),
            marker=dict(size=4),
            hovertemplate=(
                "Hour ending %{x}<br>"
                "Baseline: %{y:,.0f} MW"
                "<extra></extra>"
            ),
        )
    )

    fig_forecast.add_trace(
        go.Scatter(
            x=daily_data["Hour"],
            y=daily_data["Frozen_Model_Prediction"],
            mode="lines+markers",
            name="Weather-Aware Ridge",
            line=dict(
                color=RIDGE_COLOR,
                width=2.5,
            ),
            marker=dict(size=4),
            hovertemplate=(
                "Hour ending %{x}<br>"
                "Ridge: %{y:,.0f} MW"
                "<extra></extra>"
            ),
        )
    )

    fig_forecast.update_layout(
        height=440,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(
            family="Arial, sans-serif",
            color=ACTUAL_COLOR,
            size=12,
        ),
        margin=dict(
            l=35,
            r=25,
            t=25,
            b=40,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
        ),
        hovermode="x unified",
    )

    fig_forecast.update_xaxes(
        title_text="Hour Ending",
        tickmode="linear",
        tick0=1,
        dtick=2,
        range=[1, 24],
        showgrid=False,
        zeroline=False,
    )

    fig_forecast.update_yaxes(
        title_text="Electricity Demand (MW)",
        tickformat=",",
        gridcolor="#E6ECE8",
        zeroline=False,
    )

    st.plotly_chart(
        fig_forecast,
        use_container_width=True,
    )

    # Daily evaluation metrics
    daily_actual = daily_data["Ontario Demand"]

    daily_baseline_mae = (
        daily_actual
        - daily_data["Previous_Day_Prediction"]
    ).abs().mean()

    daily_ridge_mae = (
        daily_actual
        - daily_data["Frozen_Model_Prediction"]
    ).abs().mean()

    metric_col1, metric_col2, metric_col3 = st.columns(3)

    metric_col1.metric(
        "Evaluated Hours",
        f"{len(daily_data)}",
    )

    metric_col2.metric(
        "Daily Baseline MAE",
        f"{daily_baseline_mae:,.2f} MW",
    )

    metric_col3.metric(
        "Daily Ridge MAE",
        f"{daily_ridge_mae:,.2f} MW",
    )


    # -----------------------------------------------------
    # Daily Forecast Performance Interpretation
    # -----------------------------------------------------

    st.markdown("#### Daily Performance Interpretation")

    if daily_baseline_mae == 0:
        if daily_ridge_mae == 0:
            st.write(
                "Both forecasting approaches achieved zero "
                "mean absolute error on this date."
            )
        else:
            st.write(
                "The previous-day baseline achieved zero "
                "mean absolute error on this date, while "
                "the Ridge model recorded a nonzero error."
            )

    else:
        daily_improvement = (
            (daily_baseline_mae - daily_ridge_mae)
            / daily_baseline_mae
            * 100
        )

        if daily_improvement > 0:
            st.write(
                f"The weather-aware Ridge model outperformed "
                f"the previous-day baseline on this date, "
                f"reducing daily MAE by "
                f"{daily_improvement:.2f}%."
            )

        elif daily_improvement < 0:
            st.write(
                f"The previous-day baseline performed better "
                f"than the weather-aware Ridge model on this "
                f"date. Ridge's daily MAE was "
                f"{abs(daily_improvement):.2f}% higher "
                f"than the baseline."
            )

        else:
            st.write(
                "Both forecasting approaches achieved the "
                "same daily mean absolute error."
            )


    st.caption(
        "Only observations eligible for the original "
        "independent evaluation are displayed. "
        "Hour Ending (HE) follows the IESO hourly convention."
    )

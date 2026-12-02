
"""High-demand forecasting performance and error distribution."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from data import HIGH_DEMAND_THRESHOLD


EMERALD = "#087F5B"
GOLD = "#C6A348"
DARK_GREEN = "#19352A"


def render_high_demand(high_demand_data, high_demand_metrics):
    """Display high-demand metrics and forecast-error distribution."""

    st.divider()
    st.header("High-Demand Performance")

    st.write(
        "Forecasting performance during periods when Ontario "
        "electricity demand exceeded the high-demand threshold "
        "established during model development."
    )

    baseline_mae = high_demand_metrics["baseline_mae"]
    ridge_mae = high_demand_metrics["ridge_mae"]

    underprediction_percentage = (
        high_demand_metrics["underprediction_percentage"]
    )

    # High-demand summary metrics
    hd_col1, hd_col2, hd_col3, hd_col4 = st.columns(4)

    hd_col1.metric(
        "High-Demand Hours",
        f"{len(high_demand_data):,}",
    )

    hd_col2.metric(
        "Baseline MAE",
        f"{baseline_mae:,.2f} MW",
    )

    hd_col3.metric(
        "Ridge MAE",
        f"{ridge_mae:,.2f} MW",
    )

    hd_col4.metric(
        "Hours Underpredicted",
        f"{underprediction_percentage:.2f}%",
    )

    st.caption(
        f"High demand is defined as observed Ontario demand "
        f"exceeding {HIGH_DEMAND_THRESHOLD:,.2f} MW. "
        "The threshold was fixed before independent testing."
    )

    st.markdown(
        "**Interpretation:** The Ridge model improves average "
        "forecasting accuracy during high-demand periods, "
        "but frequently predicts less demand than was observed."
    )

    # Forecast-error distribution
    st.subheader("High-Demand Forecast Error Distribution")

    st.write(
        "Positive errors indicate that the Ridge model "
        "underestimated actual demand. Negative errors "
        "indicate overprediction."
    )


    # Explain the histogram colours.
    st.markdown(
        """
        <div style="
            display: flex;
            flex-wrap: wrap;
            gap: 24px;
            align-items: center;
            margin: 8px 0 12px 0;
            font-size: 14px;
        ">
            <span>
                <span style="color: #C6A348;">&#9632;</span>
                Overprediction (negative error)
            </span>
            <span>
                <span style="color: #087F5B;">&#9632;</span>
                Underprediction (positive error)
            </span>
            <span>
                <span style="color: #19352A;">&#9474;</span>
                Zero-error reference
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


    ridge_errors = high_demand_data["Ridge_Error"]

    BIN_WIDTH = 200

    minimum_error = (
        np.floor(ridge_errors.min() / BIN_WIDTH) * BIN_WIDTH
    )

    maximum_error = (
        np.ceil(ridge_errors.max() / BIN_WIDTH) * BIN_WIDTH
    )

    bin_edges = np.arange(
        minimum_error,
        maximum_error + BIN_WIDTH,
        BIN_WIDTH,
    )

    counts, edges = np.histogram(
        ridge_errors,
        bins=bin_edges,
    )

    bin_centres = (edges[:-1] + edges[1:]) / 2

    # Emerald represents underprediction.
    # Gold represents overprediction.
    bar_colors = [
        EMERALD if centre > 0 else GOLD
        for centre in bin_centres
    ]

    fig_errors = go.Figure()

    fig_errors.add_trace(
        go.Bar(
            x=bin_centres,
            y=counts,
            width=BIN_WIDTH * 0.92,
            marker_color=bar_colors,
            customdata=np.column_stack(
                [edges[:-1], edges[1:]]
            ),
            hovertemplate=(
                "Error interval: %{customdata[0]:,.0f} "
                "to %{customdata[1]:,.0f} MW<br>"
                "Hours: %{y:,}"
                "<extra></extra>"
            ),
            name="High-Demand Hours",
        )
    )

    # Zero-error reference
    fig_errors.add_vline(
        x=0,
        line_width=2,
        line_dash="dash",
        line_color=DARK_GREEN,
    )

    fig_errors.update_layout(
        height=400,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(
            family="Arial, sans-serif",
            color=DARK_GREEN,
            size=12,
        ),
        margin=dict(
            l=35,
            r=25,
            t=30,
            b=45,
        ),
        showlegend=False,
        bargap=0.08,
    )

    fig_errors.update_xaxes(
        title_text="Forecast Error (MW)",
        tickformat=",",
        showgrid=False,
        zeroline=False,
    )

    fig_errors.update_yaxes(
        title_text="Number of High-Demand Hours",
        gridcolor="#E6ECE8",
        zeroline=False,
    )

    st.plotly_chart(
        fig_errors,
        use_container_width=True,
    )

    st.caption(
        "Forecast error = actual demand minus predicted demand. "
        "The distribution includes only eligible 2025 "
        "high-demand observations."
    )


"""Monthly high-demand patterns and forecast performance."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# GridPulse visual identity
EMERALD = "#087F5B"
GOLD = "#C6A348"
DARK_GREEN = "#19352A"
GRID_COLOR = "#E6ECE8"

MONTH_NAMES = [
    "Jan", "Feb", "Mar", "Apr",
    "May", "Jun", "Jul", "Aug",
    "Sep", "Oct", "Nov", "Dec",
]


def calculate_monthly_summary(high_demand_data):
    """Aggregate high-demand observations by calendar month."""

    monthly_hd = high_demand_data.copy()

    monthly_hd["Month"] = pd.to_datetime(
        monthly_hd["Date"]
    ).dt.month

    monthly_hd["Underpredicted"] = (
        monthly_hd["Ridge_Error"] > 0
    )

    # Count observations and underpredictions directly.
    monthly_summary = (
        monthly_hd.groupby("Month")
        .agg(
            High_Demand_Hours=(
                "Underpredicted", "size"
            ),
            Underpredicted_Hours=(
                "Underpredicted", "sum"
            ),
        )
    )

    # Verify that monthly aggregation preserves all records.
    monthly_total = int(
        monthly_summary["High_Demand_Hours"].sum()
    )

    expected_total = len(high_demand_data)

    if monthly_total != expected_total:
        raise ValueError(
            "Monthly aggregation does not match the "
            "high-demand evaluation population."
        )

    # Include all 12 months.
    monthly_summary = monthly_summary.reindex(
        range(1, 13),
        fill_value=0,
    )

    monthly_summary.index.name = "Month"

    # Undefined rates remain missing when the count is zero.
    monthly_summary["Underprediction_Rate"] = (
        monthly_summary["Underpredicted_Hours"]
        / monthly_summary["High_Demand_Hours"].replace(
            0, float("nan")
        )
        * 100
    )

    monthly_summary["Month_Name"] = MONTH_NAMES

    return monthly_summary.reset_index()


def render_seasonal_analysis(high_demand_data):
    """Display monthly high-demand charts and evidence table."""

    st.divider()
    st.header("Seasonal High-Demand Analysis")

    st.write(
        "Monthly distribution of high-demand observations "
        "and the frequency of Ridge model underprediction "
        "during the independent 2025 evaluation."
    )

    try:
        monthly_summary = calculate_monthly_summary(
            high_demand_data
        )

    except ValueError as error:
        st.error(str(error))
        st.stop()

    monthly_total = int(
        monthly_summary["High_Demand_Hours"].sum()
    )

    st.caption(
        f"Monthly coverage verified: "
        f"{monthly_total:,} of {len(high_demand_data):,} "
        "high-demand observations accounted for."
    )

    # -----------------------------------------------------
    # Monthly High-Demand Hours
    # -----------------------------------------------------

    fig_monthly = go.Figure()

    fig_monthly.add_trace(
        go.Bar(
            x=monthly_summary["Month_Name"],
            y=monthly_summary["High_Demand_Hours"],
            marker_color=EMERALD,
            hovertemplate=(
                "%{x}<br>"
                "High-demand hours: %{y:,}"
                "<extra></extra>"
            ),
            name="High-Demand Hours",
        )
    )

    # -----------------------------------------------------
    # Monthly Underprediction Rate
    # -----------------------------------------------------

    fig_underprediction = go.Figure()

    fig_underprediction.add_trace(
        go.Bar(
            x=monthly_summary["Month_Name"],
            y=monthly_summary["Underprediction_Rate"],
            marker_color=GOLD,
            customdata=monthly_summary["High_Demand_Hours"],
            hovertemplate=(
                "%{x}<br>"
                "Underpredicted: %{y:.2f}%<br>"
                "High-demand hours: %{customdata:,}"
                "<extra></extra>"
            ),
            name="Underprediction Rate",
        )
    )

    # -----------------------------------------------------
    # Common Chart Appearance
    # -----------------------------------------------------

    for figure in [fig_monthly, fig_underprediction]:
        figure.update_layout(
            height=320,
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(
                family="Arial, sans-serif",
                color=DARK_GREEN,
                size=12,
            ),
            margin=dict(
                l=35,
                r=15,
                t=20,
                b=35,
            ),
            showlegend=False,
        )

        figure.update_xaxes(
            title_text="Month",
            categoryorder="array",
            categoryarray=MONTH_NAMES,
            showgrid=False,
        )

    fig_monthly.update_yaxes(
        title_text="Number of High-Demand Hours",
        gridcolor=GRID_COLOR,
        zeroline=False,
    )

    fig_underprediction.update_yaxes(
        title_text="High-Demand Hours Underpredicted (%)",
        range=[0, 100],
        ticksuffix="%",
        gridcolor=GRID_COLOR,
        zeroline=False,
    )

    # -----------------------------------------------------
    # Side-by-Side Chart Layout
    # -----------------------------------------------------

    seasonal_col1, seasonal_col2 = st.columns(
        2,
        gap="large",
    )

    with seasonal_col1:
        st.subheader("High-Demand Hours")

        st.plotly_chart(
            fig_monthly,
            use_container_width=True,
        )

    with seasonal_col2:
        st.subheader("Underprediction Rate")

        st.plotly_chart(
            fig_underprediction,
            use_container_width=True,
        )

    st.caption(
        "All 12 months are displayed. Underprediction "
        "rates are undefined for months without eligible "
        "high-demand observations."
    )

    # -----------------------------------------------------
    # Monthly Evidence Table
    # -----------------------------------------------------

    with st.expander("View monthly data"):
        monthly_table = monthly_summary[
            [
                "Month_Name",
                "High_Demand_Hours",
                "Underpredicted_Hours",
                "Underprediction_Rate",
            ]
        ].copy()

        monthly_table = monthly_table.rename(
            columns={
                "Month_Name": "Month",
                "High_Demand_Hours": "High-Demand Hours",
                "Underpredicted_Hours": "Underpredicted Hours",
                "Underprediction_Rate":
                    "Underprediction Rate (%)",
            }
        )
        # Preserve observed event counts as integers.
        # Zero high-demand hours means zero underpredicted hours.
        # The corresponding underprediction rate remains undefined.
        monthly_table["Underpredicted Hours"] = (
            monthly_table["Underpredicted Hours"]
            .astype("Int64")
        )

        st.dataframe(
            monthly_table,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Underprediction Rate (%)":
                    st.column_config.NumberColumn(
                        "Underprediction Rate (%)",
                        format="%.2f%%",
                    ),
            },
        )
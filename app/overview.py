
"""Overview of GridPulse's independent 2025 evaluation."""

import matplotlib.pyplot as plt
import streamlit as st


# GridPulse colour palette
EMERALD = "#087F5B"
GOLD = "#C6A348"
DARK_GREEN = "#19352A"
MUTED_GREEN = "#61756B"


def render_overview(test_data, metrics):
    """Display the independent-test performance summary."""

    baseline_mae = metrics["baseline_mae"]
    ridge_mae = metrics["ridge_mae"]
    mae_improvement = metrics["mae_improvement"]

    st.divider()
    st.header("Independent Test Performance")

    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Eligible Test Hours",
        f"{len(test_data):,}",
    )

    col2.metric(
        "Previous-Day MAE",
        f"{baseline_mae:,.2f} MW",
    )

    col3.metric(
        "Weather-Aware Ridge MAE",
        f"{ridge_mae:,.2f} MW",
    )

    col4.metric(
        "MAE Improvement",
        f"{mae_improvement:.2f}%",
    )

    # Forecast comparison
    st.subheader("Forecast Error Comparison")

    models = [
        "Previous-Day Baseline",
        "Weather-Aware Ridge",
    ]

    values = [
        baseline_mae,
        ridge_mae,
    ]

    fig, ax = plt.subplots(figsize=(9, 2.4))

    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    bars = ax.barh(
        models,
        values,
        color=[EMERALD, GOLD],
        height=0.35,
    )

    ax.invert_yaxis()
    ax.set_xlim(0, 950)

    for bar, value in zip(bars, values):
        ax.text(
            value + 15,
            bar.get_y() + bar.get_height() / 2,
            f"{value:,.2f} MW",
            va="center",
            fontsize=10,
            fontweight="semibold",
            color=DARK_GREEN,
        )

    ax.set_xlabel(
        "Mean Absolute Error (MW)",
        fontsize=9,
        color=MUTED_GREEN,
        labelpad=8,
    )

    ax.tick_params(
        axis="x",
        labelsize=9,
        colors=MUTED_GREEN,
        length=0,
    )

    ax.tick_params(
        axis="y",
        labelsize=10,
        colors=DARK_GREEN,
        length=0,
    )

    ax.set_xticks([0, 200, 400, 600, 800])

    ax.grid(
        axis="x",
        color="#E6ECE8",
        linewidth=0.8,
    )

    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.tight_layout(pad=1)

    st.pyplot(fig, use_container_width=True)

    plt.close(fig)

    # Interpretation
    st.subheader("Key Finding")

    st.write(
        f"The weather-aware Ridge model reduced mean "
        f"absolute error by {mae_improvement:.2f}% "
        f"relative to the previous-day baseline "
        f"during the independent 2025 evaluation."
    )

    st.markdown(
        "**Model limitation:** Despite improving overall "
        "forecasting accuracy, the Ridge model systematically "
        "underpredicts many high-demand observations."
    )

    st.caption(
        "Source: GridPulse independent 2025 test results."
    )

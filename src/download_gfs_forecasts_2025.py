
# GridPulse - Stage 7A.3
# Download archived GFS 24-hour-ahead temperature
# forecasts for the independent 2025 test period.
#
# This script does NOT load electricity-demand
# targets, train models, or evaluate predictions.

from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
import calendar
import json
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "gfs_temperature_forecasts_2025.csv"
)

BASE_URL = (
    "https://previous-runs-api.open-meteo.com/v1/forecast"
)

VARIABLE = "temperature_2m_previous_day1"

OUTPUT_COLUMN = "gfs_temperature_24h_ahead"

# --------------------------------------------------
# 1. Construct monthly request periods
# --------------------------------------------------

periods = []

for month in range(1, 13):

    last_day = calendar.monthrange(
        2025, month
    )[1]

    start_date = f"2025-{month:02d}-01"

    end_date = (
        f"2025-{month:02d}-{last_day:02d}"
    )

    periods.append((start_date, end_date))

# Include the UTC boundary day.
periods.append(
    ("2026-01-01", "2026-01-01")
)

print("\nGRIDPULSE - 2025 ARCHIVED GFS DATASET")
print("=" * 68)

# --------------------------------------------------
# 2. Download each period
# --------------------------------------------------

frames = []

for start_date, end_date in periods:

    params = {
        "latitude": 43.6532,
        "longitude": -79.3832,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": VARIABLE,
        "models": "ncep_gfs_global",
        "timezone": "GMT"
    }

    url = BASE_URL + "?" + urlencode(params)

    with urlopen(url, timeout=90) as response:
        data = json.load(response)

    if data.get("error"):
        raise ValueError(
            data.get("reason", "API returned an error")
        )

    hourly = data["hourly"]

    times = hourly["time"]
    values = hourly[VARIABLE]

    if len(times) != len(values):
        raise ValueError(
            f"Timestamp/value mismatch: {start_date}"
        )

    frame = pd.DataFrame({
        "time_utc": pd.to_datetime(
            times,
            utc=True
        ),
        OUTPUT_COLUMN: pd.to_numeric(
            values,
            errors="coerce"
        )
    })

    # Validate exact hourly timestamps in each
    # API response, not just the number of rows.
    expected_times = pd.date_range(
        start=start_date,
        end=(
            pd.Timestamp(end_date)
            + pd.Timedelta(hours=23)
        ),
        freq="h",
        tz="UTC"
    )

    assert frame["time_utc"].equals(
        pd.Series(
            expected_times,
            name="time_utc"
        )
    ), f"Unexpected timestamps: {start_date}"

    frames.append(frame)

    valid = int(
        frame[OUTPUT_COLUMN].notna().sum()
    )

    print(
        f"{start_date} to {end_date}: "
        f"{valid}/{len(frame)} valid forecasts"
    )

# --------------------------------------------------
# 3. Combine all monthly datasets
# --------------------------------------------------

forecast = pd.concat(
    frames,
    ignore_index=True
)

forecast = forecast.sort_values(
    "time_utc"
).reset_index(drop=True)

# --------------------------------------------------
# 4. Validate full UTC coverage
# --------------------------------------------------

expected_times = pd.date_range(
    start="2025-01-01 00:00",
    end="2026-01-01 23:00",
    freq="h",
    tz="UTC"
)

expected_rows = len(expected_times)

assert expected_rows == 8784

assert len(forecast) == expected_rows

assert forecast["time_utc"].is_unique

assert forecast["time_utc"].equals(
    pd.Series(
        expected_times,
        name="time_utc"
    )
)

available = int(
    forecast[OUTPUT_COLUMN].notna().sum()
)

missing = int(
    forecast[OUTPUT_COLUMN].isna().sum()
)

print("\nFINAL DATASET VALIDATION")
print("-" * 68)

print("Expected UTC timestamps:", expected_rows)
print("Actual UTC timestamps:", len(forecast))
print("Available forecasts:", available)
print("Missing forecasts:", missing)
print(
    "First UTC timestamp:",
    forecast["time_utc"].min()
)
print(
    "Last UTC timestamp:",
    forecast["time_utc"].max()
)

# The prior audit reported complete availability.
# Stop if this fresh download disagrees.
# Never silently fill unavailable forecasts.

assert available == 8784, (
    "Forecast availability differs from the "
    "earlier audit. Investigate before proceeding."
)

assert missing == 0

print("\nHOURLY COVERAGE VALIDATION: PASS")
print("FORECAST COMPLETENESS VALIDATION: PASS")

# --------------------------------------------------
# 5. Save the forecast dataset
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

forecast.to_csv(
    OUTPUT_PATH,
    index=False
)

# --------------------------------------------------
# 6. Reload and verify the saved file
# --------------------------------------------------

reloaded = pd.read_csv(OUTPUT_PATH)

reloaded["time_utc"] = pd.to_datetime(
    reloaded["time_utc"],
    utc=True
)

assert len(reloaded) == 8784

assert reloaded["time_utc"].equals(
    forecast["time_utc"]
)

pd.testing.assert_series_equal(
    reloaded[OUTPUT_COLUMN],
    forecast[OUTPUT_COLUMN],
    check_names=True
)

print("\nSAVED DATASET VALIDATION: PASS")

print("\nFIRST FIVE FORECAST RECORDS")
print(
    forecast.head().to_string(index=False)
)

print("\nLAST FIVE FORECAST RECORDS")
print(
    forecast.tail().to_string(index=False)
)

print("\nOutput file:")
print(OUTPUT_PATH)

print("\n2025 GFS forecast dataset complete.")

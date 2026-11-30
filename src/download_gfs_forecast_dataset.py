
# GridPulse - Stage 6C.7
# Build archived GFS temperature dataset
# for 2023-2024 IESO demand alignment

from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
import calendar
import json
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "raw"
    / "gfs_temperature_forecasts_2023_2024.csv"
)

BASE_URL = (
    "https://previous-runs-api.open-meteo.com/v1/forecast"
)

VARIABLE = "temperature_2m_previous_day1"

# --------------------------------------------------
# 1. Define the download periods
# --------------------------------------------------

periods = []

for year in [2023, 2024]:
    for month in range(1, 13):

        last_day = calendar.monthrange(year, month)[1]

        periods.append((
            f"{year}-{month:02d}-01",
            f"{year}-{month:02d}-{last_day:02d}"
        ))

# Additional UTC coverage for IESO 2024 HE20-HE24
periods.append(("2025-01-01", "2025-01-01"))

# --------------------------------------------------
# 2. Download monthly archived forecasts
# --------------------------------------------------

frames = []

print("\nGRIDPULSE - ARCHIVED GFS TEMPERATURE DATASET")
print("=" * 65)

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
        raise ValueError(data.get("reason"))

    hourly = data["hourly"]

    times = hourly["time"]
    values = hourly[VARIABLE]

    if len(times) != len(values):
        raise ValueError(
            f"Timestamp/value mismatch: {start_date}"
        )

    frame = pd.DataFrame({
        "time_utc": pd.to_datetime(
            times, utc=True
        ),
        "gfs_temperature_24h_ahead": pd.to_numeric(
            values, errors="coerce"
        )
    })

    expected = pd.date_range(
        start=start_date,
        end=(
            pd.Timestamp(end_date)
            + pd.Timedelta(hours=23)
        ),
        freq="h",
        tz="UTC"
    )

    assert frame["time_utc"].equals(
        pd.Series(expected, name="time_utc")
    ), f"Timestamp coverage failed: {start_date}"

    frames.append(frame)

    print(
        f"{start_date} to {end_date}: "
        f"{frame['gfs_temperature_24h_ahead'].notna().sum()}"
        f"/{len(frame)} valid temperatures"
    )

# --------------------------------------------------
# 3. Combine and validate
# --------------------------------------------------

forecast = pd.concat(
    frames,
    ignore_index=True
)

forecast = forecast.sort_values(
    "time_utc"
).reset_index(drop=True)

expected_times = pd.date_range(
    "2023-01-01 00:00",
    "2025-01-01 23:00",
    freq="h",
    tz="UTC"
)

assert len(forecast) == 17568
assert forecast["time_utc"].is_unique

assert forecast["time_utc"].equals(
    pd.Series(expected_times, name="time_utc")
)

# Missing forecasts are intentionally preserved.
missing = forecast[
    "gfs_temperature_24h_ahead"
].isna()

print("\nFINAL DATASET VALIDATION")
print("-" * 65)

print("Total UTC timestamps:", len(forecast))
print("Available forecasts:", int((~missing).sum()))
print("Missing forecasts:", int(missing.sum()))

# --------------------------------------------------
# 4. Inspect missing forecast blocks
# --------------------------------------------------

forecast["block_id"] = (
    missing.ne(missing.shift()).cumsum()
)

missing_blocks = (
    forecast[missing]
    .groupby("block_id")
    .agg(
        Start_UTC=("time_utc", "min"),
        End_UTC=("time_utc", "max"),
        Missing_Hours=("time_utc", "size")
    )
)

print("\nMISSING FORECAST BLOCKS")

if missing_blocks.empty:
    print("None")
else:
    print(missing_blocks.to_string())

# --------------------------------------------------
# 5. Save the dataset
# --------------------------------------------------

forecast = forecast.drop(columns=["block_id"])

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

forecast.to_csv(OUTPUT_PATH, index=False)

# --------------------------------------------------
# 6. Validate saved output
# --------------------------------------------------

reloaded = pd.read_csv(OUTPUT_PATH)

assert len(reloaded) == 17568
assert reloaded["time_utc"].is_unique

assert (
    reloaded["gfs_temperature_24h_ahead"]
    .isna()
    .sum()
    == missing.sum()
)

print("\nSAVED DATASET VALIDATION: PASS")
print("\nOutput file:")
print(OUTPUT_PATH)

print("\nArchived GFS dataset construction complete.")

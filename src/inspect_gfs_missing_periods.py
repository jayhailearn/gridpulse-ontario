
# GridPulse - Stage 6C.4
# Identify exact gaps in archived GFS temperatures

from urllib.parse import urlencode
from urllib.request import urlopen
import json
import pandas as pd

BASE_URL = (
    "https://previous-runs-api.open-meteo.com/v1/forecast"
)

VARIABLE = "temperature_2m_previous_day1"

# Request the two incomplete months together.
params = {
    "latitude": 43.6532,
    "longitude": -79.3832,
    "start_date": "2023-12-01",
    "end_date": "2024-01-31",
    "hourly": VARIABLE,
    "models": "ncep_gfs_global",
    "timezone": "GMT"
}

url = BASE_URL + "?" + urlencode(params)

print("\nGRIDPULSE - MISSING FORECAST INVESTIGATION")
print("=" * 65)

with urlopen(url, timeout=90) as response:
    data = json.load(response)

if data.get("error"):
    raise ValueError(data.get("reason"))

hourly = data["hourly"]

df = pd.DataFrame({
    "time_utc": pd.to_datetime(
        hourly["time"], utc=True
    ),
    "forecast_temperature": pd.to_numeric(
        hourly[VARIABLE], errors="coerce"
    )
})

# --------------------------------------------------
# 1. Check hourly timestamp continuity
# --------------------------------------------------

expected_times = pd.date_range(
    "2023-12-01 00:00",
    "2024-01-31 23:00",
    freq="h",
    tz="UTC"
)

assert len(df) == len(expected_times)

assert df["time_utc"].equals(
    pd.Series(expected_times, name="time_utc")
)

print("Total timestamps:", len(df))

missing = df["forecast_temperature"].isna()

print("Available forecasts:", int((~missing).sum()))
print("Missing forecasts:", int(missing.sum()))

# --------------------------------------------------
# 2. Identify consecutive missing blocks
# --------------------------------------------------

# The block number changes when missing status
# changes between consecutive hourly records.

df["is_missing"] = missing

df["block_id"] = (
    df["is_missing"]
    .ne(df["is_missing"].shift())
    .cumsum()
)

missing_blocks = (
    df[df["is_missing"]]
    .groupby("block_id")
    .agg(
        Start_UTC=("time_utc", "min"),
        End_UTC=("time_utc", "max"),
        Missing_Hours=("time_utc", "size")
    )
    .reset_index(drop=True)
)

print("\nCONSECUTIVE MISSING FORECAST BLOCKS")
print("-" * 65)

if missing_blocks.empty:
    print("No missing forecast values found.")
else:
    print(missing_blocks.to_string(index=False))

print("\nNUMBER OF MISSING BLOCKS:", len(missing_blocks))

# --------------------------------------------------
# 3. Verify missing counts by calendar month
# --------------------------------------------------

df["month"] = df["time_utc"].dt.strftime("%Y-%m")

monthly_missing = (
    df.groupby("month")["is_missing"]
    .agg(
        Expected_Hours="size",
        Missing_Hours="sum"
    )
)

print("\nMISSING HOURS BY MONTH")
print("-" * 65)

print(monthly_missing.to_string())

# --------------------------------------------------
# 4. Display the first and last missing hours
# --------------------------------------------------

missing_records = df[df["is_missing"]]

print("\nFIRST FIVE MISSING TIMESTAMPS")
print(
    missing_records["time_utc"]
    .head(5)
    .to_string(index=False)
)

print("\nLAST FIVE MISSING TIMESTAMPS")
print(
    missing_records["time_utc"]
    .tail(5)
    .to_string(index=False)
)

print("\nMissing forecast investigation complete.")

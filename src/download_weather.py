
# GridPulse - Stage 6A.1
# Download historical Toronto weather for exploration

from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
import json
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = (
    OUTPUT_DIR / "toronto_weather_2023_2025_boundary.csv"
)

# Toronto geographic coordinates
parameters = {
    "latitude": 43.6532,
    "longitude": -79.3832,
    "start_date": "2023-01-01",
    "end_date": "2025-01-01",
    "hourly": "temperature_2m,relative_humidity_2m",
    "timezone": "GMT"
}

base_url = (
    "https://archive-api.open-meteo.com/v1/archive"
)

url = base_url + "?" + urlencode(parameters)

# Retrieve JSON from Open-Meteo
with urlopen(url, timeout=60) as response:
    data = json.load(response)

# Extract hourly observations
hourly = data["hourly"]

weather = pd.DataFrame({
    "time_utc": pd.to_datetime(
        hourly["time"], utc=True
    ),
    "temperature_2m": hourly["temperature_2m"],
    "relative_humidity_2m": hourly["relative_humidity_2m"]
})

# Basic quality checks
assert len(weather) == 17568

assert weather["time_utc"].is_unique

assert weather["time_utc"].is_monotonic_increasing

expected_times = pd.date_range(
    start="2023-01-01",
    end="2025-01-01 23:00",
    freq="h",
    tz="UTC"
)

assert weather["time_utc"].equals(
    pd.Series(expected_times, name="time_utc")
)

weather.to_csv(OUTPUT_PATH, index=False)

print("\nGRIDPULSE - TORONTO WEATHER DATA")
print("=" * 55)

print("Observations:", len(weather))

print("\nFIRST FIVE RECORDS")
print(weather.head().to_string(index=False))

print("\nMISSING VALUES")
print(weather.isna().sum())

print("\nTEMPERATURE SUMMARY")
print(weather["temperature_2m"].describe().round(2))

print("\nWEATHER SOURCE")
print("Open-Meteo Historical Weather API")
print("Location: Toronto, Ontario")
print("Timestamp convention: UTC")

print("\nSaved to:")
print(OUTPUT_PATH)

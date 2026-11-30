
# GridPulse - Stage 6C.1
# Investigate archived weather forecast availability

from urllib.parse import urlencode
from urllib.request import urlopen
from urllib.error import HTTPError, URLError
import json
import pandas as pd

BASE_URL = (
    "https://previous-runs-api.open-meteo.com/v1/forecast"
)

parameters = {
    "latitude": 43.6532,
    "longitude": -79.3832,
    "start_date": "2024-06-15",
    "end_date": "2024-06-18",
    "hourly": (
        "temperature_2m_previous_day1,"
        "relative_humidity_2m_previous_day1"
    ),
    "timezone": "GMT"
}

url = BASE_URL + "?" + urlencode(parameters)

print("\nGRIDPULSE - ARCHIVED FORECAST TEST")
print("=" * 60)
print("Location: Toronto")
print("Requested dates: June 15-18, 2024")
print("Forecast lead time: 24 hours")

try:
    with urlopen(url, timeout=60) as response:
        data = json.load(response)

except HTTPError as exc:
    print("\nHTTP error:", exc.code)
    print(exc.read().decode("utf-8"))
    raise SystemExit(1)

except URLError as exc:
    print("\nConnection error:", exc.reason)
    raise SystemExit(1)

if data.get("error"):
    print("API error:", data.get("reason"))
    raise SystemExit(1)

hourly = data["hourly"]

forecast = pd.DataFrame({
    "time_utc": pd.to_datetime(
        hourly["time"], utc=True
    )
})

variables = [
    "temperature_2m_previous_day1",
    "relative_humidity_2m_previous_day1"
]

print("\nAVAILABLE HOURLY FIELDS:")
print(list(hourly.keys()))

for variable in variables:
    if variable in hourly:
        forecast[variable] = pd.to_numeric(
            hourly[variable], errors="coerce"
        )
    else:
        print("Missing API field:", variable)

print("\nRETURNED RECORDS:", len(forecast))

print("\nFIRST FIVE RECORDS:")
print(forecast.head().to_string(index=False))

print("\nNON-MISSING VALUES:")
print(forecast.count().to_string())

print("\nMISSING VALUES:")
print(forecast.isna().sum().to_string())

print("\nJUNE 17, 2024 - SAMPLE FORECASTS")

sample = forecast[
    (forecast["time_utc"] >= "2024-06-17 00:00:00+00:00")
    & (forecast["time_utc"] < "2024-06-18 00:00:00+00:00")
]

print(sample.head(8).to_string(index=False))

print("\nArchived forecast availability check complete.")

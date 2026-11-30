
# GridPulse - Stage 6C.2
# Check historical GFS forecast coverage for 2023 and 2024

from urllib.parse import urlencode
from urllib.request import urlopen
from urllib.error import HTTPError, URLError

import json
import pandas as pd

BASE_URL = (
    "https://previous-runs-api.open-meteo.com/v1/forecast"
)

PERIODS = [
    ("Winter 2023", "2023-01-10", "2023-01-11"),
    ("Summer 2023", "2023-07-10", "2023-07-11"),
    ("Summer 2024", "2024-06-17", "2024-06-18"),
]

VARIABLES = [
    "temperature_2m_previous_day1",
    "relative_humidity_2m_previous_day1"
]

for label, start_date, end_date in PERIODS:

    print("\n" + "=" * 60)
    print("PERIOD:", label)
    print("=" * 60)

    params = {
        "latitude": 43.6532,
        "longitude": -79.3832,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(VARIABLES),
        "models": "ncep_gfs_global",
        "timezone": "GMT"
    }

    url = BASE_URL + "?" + urlencode(params)

    try:
        with urlopen(url, timeout=60) as response:
            data = json.load(response)

    except HTTPError as exc:
        print("HTTP error:", exc.code)
        print(exc.read().decode("utf-8"))
        continue

    except URLError as exc:
        print("Network error:", exc.reason)
        continue

    if data.get("error"):
        print("API error:", data.get("reason"))
        continue

    hourly = data.get("hourly", {})

    if "time" not in hourly:
        print("No hourly timestamps returned")
        continue

    df = pd.DataFrame({
        "time_utc": pd.to_datetime(
            hourly["time"],
            utc=True
        )
    })

    for variable in VARIABLES:
        values = hourly.get(variable)

        if values is None:
            df[variable] = float("nan")
        else:
            df[variable] = pd.to_numeric(
                values,
                errors="coerce"
            )

    print("Model requested: ncep_gfs_global")
    print("Returned hourly records:", len(df))

    print("\nNON-MISSING FORECAST COUNTS")
    print(df[VARIABLES].count().to_string())

    print("\nMISSING FORECAST COUNTS")
    print(df[VARIABLES].isna().sum().to_string())

    print("\nFIRST THREE RECORDS")
    print(df.head(3).to_string(index=False))

    print("\nLAST THREE RECORDS")
    print(df.tail(3).to_string(index=False))

    complete = df[VARIABLES].notna().all(axis=1)

    print("\nHOURS WITH BOTH VARIABLES:", int(complete.sum()))

    if complete.all():
        print("PERIOD STATUS: COMPLETE")
    elif complete.any():
        print("PERIOD STATUS: PARTIAL COVERAGE")
    else:
        print("PERIOD STATUS: NO USABLE PAIRED VALUES")

print("\nHistorical forecast coverage test complete.")

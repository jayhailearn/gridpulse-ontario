
# GridPulse - Stage 6C.3
# Audit archived GFS 24-hour-ahead temperature coverage

from urllib.parse import urlencode
from urllib.request import urlopen
from urllib.error import HTTPError, URLError
from pathlib import Path
import calendar
import json
import pandas as pd

BASE_URL = (
    "https://previous-runs-api.open-meteo.com/v1/forecast"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REPORT_PATH = (
    PROJECT_ROOT / "reports"
    / "gfs_temperature_coverage_audit.csv"
)

reports = []

print("\nGRIDPULSE - GFS TEMPERATURE COVERAGE AUDIT")
print("=" * 68)

for year in [2023, 2024]:
    for month in range(1, 13):

        last_day = calendar.monthrange(year, month)[1]

        start_date = f"{year}-{month:02d}-01"
        end_date = f"{year}-{month:02d}-{last_day:02d}"

        expected = last_day * 24

        params = {
            "latitude": 43.6532,
            "longitude": -79.3832,
            "start_date": start_date,
            "end_date": end_date,
            "hourly": "temperature_2m_previous_day1",
            "models": "ncep_gfs_global",
            "timezone": "GMT"
        }

        url = BASE_URL + "?" + urlencode(params)

        status = "COMPLETE"
        returned = 0
        non_missing = 0

        try:
            with urlopen(url, timeout=90) as response:
                data = json.load(response)

            if data.get("error"):
                raise ValueError(data.get("reason"))

            hourly = data.get("hourly", {})
            times = hourly.get("time", [])
            values = hourly.get(
                "temperature_2m_previous_day1"
            )

            if values is None:
                values = [None] * len(times)

            if len(times) != len(values):
                raise ValueError(
                    "Timestamp and value counts differ"
                )

            df = pd.DataFrame({
                "time": pd.to_datetime(
                    times, utc=True
                ),
                "temperature": pd.to_numeric(
                    values, errors="coerce"
                )
            })

            returned = len(df)
            non_missing = int(
                df["temperature"].notna().sum()
            )

            expected_times = pd.date_range(
                start=start_date,
                periods=expected,
                freq="h",
                tz="UTC"
            )

            valid_timestamps = (
                returned == expected
                and df["time"].is_unique
                and df["time"].equals(
                    pd.Series(
                        expected_times,
                        name="time"
                    )
                )
            )

            if not valid_timestamps:
                status = "TIMESTAMP ISSUE"
            elif non_missing < expected:
                status = "MISSING VALUES"

        except (
            HTTPError, URLError,
            ValueError, TimeoutError, OSError
        ) as exc:
            status = f"REQUEST ERROR: {str(exc)[:80]}"

        reports.append({
            "Year": year,
            "Month": month,
            "Expected_Hours": expected,
            "Returned_Hours": returned,
            "Available_Temperatures": non_missing,
            "Status": status
        })

        print(
            f"{year}-{month:02d}: "
            f"{non_missing}/{expected} values | {status}"
        )

# --------------------------------------------------
# Summarize annual coverage
# --------------------------------------------------

audit = pd.DataFrame(reports)

print("\nANNUAL COVERAGE")
print("-" * 68)

summary = audit.groupby("Year")[
    [
        "Expected_Hours",
        "Available_Temperatures"
    ]
].sum()

summary["Coverage_Percent"] = (
    100
    * summary["Available_Temperatures"]
    / summary["Expected_Hours"]
)

print(summary.round(2).to_string())

print("\nMONTHS NOT FULLY VALIDATED")

problems = audit[
    audit["Status"] != "COMPLETE"
]

if problems.empty:
    print("None")
    print("\nCOVERAGE AUDIT: PASS")
else:
    print(problems.to_string(index=False))
    print("\nCOVERAGE AUDIT: INCOMPLETE")

REPORT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

audit.to_csv(REPORT_PATH, index=False)

print("\nAudit saved to:")
print(REPORT_PATH)

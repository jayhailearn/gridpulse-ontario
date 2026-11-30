
# GridPulse - Stage 7A.1
# Audit archived GFS temperature coverage for 2025.
# No test targets, model fitting, or predictions.

from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from urllib.error import HTTPError, URLError
import calendar
import json
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REPORT_PATH = (
    PROJECT_ROOT / "reports"
    / "gfs_temperature_coverage_2025.csv"
)

MODEL_PATH = (
    PROJECT_ROOT / "models"
    / "ridge_gfs_winter_interaction_v1.joblib"
)

METADATA_PATH = (
    PROJECT_ROOT / "models"
    / "ridge_gfs_winter_interaction_v1.json"
)

BASE_URL = (
    "https://previous-runs-api.open-meteo.com/v1/forecast"
)

VARIABLE = "temperature_2m_previous_day1"

# --------------------------------------------------
# 1. Check frozen-model file existence
# --------------------------------------------------

print("\nGRIDPULSE - 2025 GFS COVERAGE AUDIT")
print("=" * 68)

print("\nMODEL FREEZE PREFLIGHT")

print("Model file exists:", MODEL_PATH.is_file())
print("Metadata file exists:", METADATA_PATH.is_file())

if MODEL_PATH.is_file() and METADATA_PATH.is_file():

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    assert metadata["training_year"] == 2023
    assert metadata["training_observations"] == 8539
    assert metadata["validation_year"] == 2024
    assert metadata["validation_observations"] == 8345

    print("Metadata consistency: PASS")

else:
    print(
        "WARNING: Frozen model files are not both present."
    )
    print(
        "Complete the model freeze before running "
        "the independent test."
    )

# --------------------------------------------------
# 2. Set monthly audit windows
# --------------------------------------------------

periods = []

for month in range(1, 13):

    last_day = calendar.monthrange(2025, month)[1]

    periods.append((
        f"2025-{month:02d}-01",
        f"2025-{month:02d}-{last_day:02d}"
    ))

# Boundary day for 2025 HE20-HE24
periods.append(("2026-01-01", "2026-01-01"))

# --------------------------------------------------
# 3. Query archive and validate time coverage
# --------------------------------------------------

records = []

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

    expected_times = pd.date_range(
        start=start_date,
        end=(
            pd.Timestamp(end_date)
            + pd.Timedelta(hours=23)
        ),
        freq="h",
        tz="UTC"
    )

    expected = len(expected_times)

    status = "COMPLETE"
    returned = 0
    available = 0

    try:
        with urlopen(url, timeout=90) as response:
            data = json.load(response)

        if data.get("error"):
            raise ValueError(data.get("reason"))

        hourly = data["hourly"]

        times = pd.to_datetime(
            hourly["time"],
            utc=True
        )

        values = pd.to_numeric(
            hourly[VARIABLE],
            errors="coerce"
        )

        frame = pd.DataFrame({
            "time_utc": times,
            "temperature": values
        })

        returned = len(frame)
        available = int(frame["temperature"].notna().sum())

        valid_times = (
            returned == expected
            and frame["time_utc"].is_unique
            and frame["time_utc"].equals(
                pd.Series(
                    expected_times,
                    name="time_utc"
                )
            )
        )

        if not valid_times:
            status = "TIMESTAMP ISSUE"
        elif available < expected:
            status = "MISSING VALUES"

    except (
        HTTPError,
        URLError,
        ValueError,
        KeyError,
        TimeoutError,
        OSError
    ) as exc:

        status = f"REQUEST ERROR: {str(exc)[:80]}"

    records.append({
        "Period": start_date,
        "Expected_Hours": expected,
        "Returned_Hours": returned,
        "Available_Forecasts": available,
        "Missing_Forecasts": expected - available,
        "Status": status
    })

    print(
        f"{start_date}: "
        f"{available}/{expected} available | {status}"
    )

# --------------------------------------------------
# 4. Summarize results
# --------------------------------------------------

audit = pd.DataFrame(records)

print("\n2025 COVERAGE SUMMARY")
print("-" * 68)

regular = audit[
    audit["Period"] != "2026-01-01"
]

boundary = audit[
    audit["Period"] == "2026-01-01"
]

print(
    "2025 expected UTC hours:",
    int(regular["Expected_Hours"].sum())
)

print(
    "2025 available forecasts:",
    int(regular["Available_Forecasts"].sum())
)

print(
    "2025 missing forecasts:",
    int(regular["Missing_Forecasts"].sum())
)

print(
    "Boundary day available:",
    int(boundary["Available_Forecasts"].sum()),
    "/ 24"
)

print("\nINCOMPLETE PERIODS")
print("-" * 68)

incomplete = audit[audit["Status"] != "COMPLETE"]

if incomplete.empty:
    print("None")
    print("\n2025 GFS COVERAGE AUDIT: PASS")
else:
    print(incomplete.to_string(index=False))
    print("\n2025 GFS COVERAGE AUDIT: INCOMPLETE")

# --------------------------------------------------
# 5. Save audit report
# --------------------------------------------------

REPORT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

audit.to_csv(REPORT_PATH, index=False)

print("\nAudit saved to:")
print(REPORT_PATH)

print("\n2025 weather coverage investigation complete.")

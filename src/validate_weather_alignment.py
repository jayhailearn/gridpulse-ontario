
# GridPulse - Stage 6A.2
# Validate IESO market-time to UTC weather alignment

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEMAND_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "ontario_demand_2023_2025.csv"
)

WEATHER_PATH = (
    PROJECT_ROOT / "data" / "raw"
    / "toronto_weather_2023_2025_boundary.csv"
)

# --------------------------------------------------
# 1. Load electricity demand and weather data
# --------------------------------------------------

demand = pd.read_csv(
    DEMAND_PATH,
    parse_dates=["Date"]
)

demand = demand[
    demand["Date"].dt.year.isin([2023, 2024])
].copy()

weather = pd.read_csv(WEATHER_PATH)

weather["time_utc"] = pd.to_datetime(
    weather["time_utc"],
    utc=True
)

# --------------------------------------------------
# 2. Convert IESO hour-ending labels to UTC
# --------------------------------------------------

# IESO market time is fixed EST (UTC-5).
#
# HE1: 00:00-01:00 EST
# HE18: 17:00-18:00 EST
# HE24: 23:00-00:00 EST
#
# Match weather at the START of the interval.

assert demand["Hour"].between(1, 24).all()

interval_start_est = (
    demand["Date"]
    + pd.to_timedelta(demand["Hour"] - 1, unit="h")
)

# EST -> UTC: add five hours.
# Result is explicitly timezone-aware UTC.
demand["time_utc"] = (
    interval_start_est
    + pd.Timedelta(hours=5)
).dt.tz_localize("UTC")

# --------------------------------------------------
# 3. Validate timestamp uniqueness
# --------------------------------------------------

assert len(demand) == 17544

assert demand["time_utc"].is_unique
assert weather["time_utc"].is_unique

assert demand["time_utc"].is_monotonic_increasing

# --------------------------------------------------
# 4. Check known date-hour conversions
# --------------------------------------------------

def check_timestamp(date, hour, expected_utc):

    record = demand.loc[
        (demand["Date"] == date)
        & (demand["Hour"] == hour),
        "time_utc"
    ]

    assert len(record) == 1
    actual = record.iloc[0]

    assert actual == pd.Timestamp(expected_utc)

    print(
        f"{date}, HE{hour:02d} -> {actual}"
    )


print("\nIESO TO UTC CONVERSION CHECKS")
print("=" * 60)

check_timestamp(
    "2024-01-10", 18, "2024-01-10 22:00:00+00:00"
)

check_timestamp(
    "2024-07-10", 18, "2024-07-10 22:00:00+00:00"
)

check_timestamp(
    "2024-12-31", 24, "2025-01-01 04:00:00+00:00"
)

# --------------------------------------------------
# 5. Check weather timestamp coverage
# --------------------------------------------------

matched = demand.merge(
    weather[["time_utc"]],
    on="time_utc",
    how="left",
    indicator=True,
    validate="one_to_one"
)

missing = matched[
    matched["_merge"] == "left_only"
].copy()

matched_count = int(
    (matched["_merge"] == "both").sum()
)

print("\nALIGNMENT COVERAGE")
print("=" * 60)

print("Demand records:", len(demand))
print("Weather records:", len(weather))
print("Matched hours:", matched_count)
print("Unmatched demand hours:", len(missing))

print("\nUNMATCHED DEMAND RECORDS")

print(
    missing[["Date", "Hour", "time_utc"]]
    .to_string(index=False)
)


# --------------------------------------------------
# 6. Validate complete weather coverage
# --------------------------------------------------

assert len(weather) == 17568

assert len(demand) == 17544

assert matched_count == 17544

assert len(missing) == 0

assert (
    matched["_merge"] == "both"
).all()

print("\nCOMPLETE ALIGNMENT VALIDATION: PASS")

print(
    "All 17,544 IESO demand intervals have "
    "matching UTC weather timestamps."
)

# Confirm the UTC coverage of the weather data
print("\nWEATHER UTC COVERAGE")
print("First timestamp:", weather["time_utc"].min())
print("Last timestamp:", weather["time_utc"].max())

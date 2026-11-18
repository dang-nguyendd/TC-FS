
import cdsapi
import xarray as xr
import pandas as pd
from pathlib import Path
import time

# ============================================================
# 1. CONFIGURATION
# ============================================================

IBTRACS_FILE = "./v04r01/IBTrACS.WP.filterd.nc"

OUTPUT_DIR = Path("./ERA5_TC_Annual")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATASET = "reanalysis-era5-pressure-levels"

# North, West, South, East
AREA = [50, 100, 0, 180]

# Six-hourly UTC data
TIMES = ["00:00", "06:00", "12:00", "18:00"]

# Select ONE group to download
# Options: temperature, humidity, vorticity, wind, geopotential
GROUP_TO_DOWNLOAD = "humidity"

# ============================================================
# 2. VARIABLE CONFIGURATION
# ============================================================

REQUEST_GROUPS = {
    "temperature": {
        "variable": ["temperature"],
        "pressure_level": ["850", "500", "250"]
    },

    "humidity": {
        "variable": ["specific_humidity"],
        "pressure_level": ["925", "850", "500", "250"]
    },

    "vorticity": {
        "variable": ["vorticity"],
        "pressure_level": ["850"]
    },

    "wind": {
        "variable": [
            "u_component_of_wind",
            "v_component_of_wind"
        ],
        "pressure_level": ["200", "850"]
    },

    "geopotential": {
        "variable": ["geopotential"],
        "pressure_level": ["850"]
    }
}

if GROUP_TO_DOWNLOAD not in REQUEST_GROUPS:
    raise ValueError(
        f"Unknown group: {GROUP_TO_DOWNLOAD}"
    )

settings = REQUEST_GROUPS[GROUP_TO_DOWNLOAD]

# ============================================================
# 3. EXTRACT YEARS FROM IBTRACS
# ============================================================

print("Reading IBTrACS dataset...")

ds_tc = xr.open_dataset(IBTRACS_FILE)

timestamps = ds_tc["time"].values.ravel()
dates = pd.to_datetime(timestamps, errors="coerce")
dates = dates[~dates.isna()]

# years = sorted(pd.DatetimeIndex(dates).year.unique())
years = [1981]

ds_tc.close()

print(f"Years found: {years}")

# ============================================================
# 4. CDS API CLIENT
# ============================================================

client = cdsapi.Client()

# ============================================================
# 5. DOWNLOAD ONE FULL YEAR PER REQUEST
# ============================================================

for year in years:

    year = str(year)

    output_file = (
        OUTPUT_DIR /
        f"ERA5_{year}_{GROUP_TO_DOWNLOAD}.nc"
    )

    print("\n" + "=" * 65)
    print(f"YEAR: {year}")
    print(f"VARIABLE GROUP: {GROUP_TO_DOWNLOAD}")
    print("=" * 65)

    # Skip existing files
    if output_file.exists() and output_file.stat().st_size > 0:
        print(f"Already exists: {output_file.name}")
        continue

    request = {
        "product_type": ["reanalysis"],

        "variable": settings["variable"],

        "pressure_level": settings["pressure_level"],

        "year": [year],

        # All 12 months
        "month": [
            f"{month:02d}"
            for month in range(1, 13)
        ],

        # All possible calendar days
        "day": [
            f"{day:02d}"
            for day in range(1, 32)
        ],

        "time": TIMES,

        "area": AREA,

        "data_format": "netcdf",

        "download_format": "zip"
    }

    print(f"Variables: {settings['variable']}")
    print(f"Pressure levels: {settings['pressure_level']}")
    print("Months: January - December")
    print(f"Times: {TIMES}")
    print(f"Output: {output_file}")

    try:

        client.retrieve(
            DATASET,
            request,
            str(output_file)
        )

        print(f"Completed: {output_file.name}")

    except Exception as e:

        print(f"ERROR downloading {output_file.name}")
        print(e)

        continue

    time.sleep(3)

print("\nAll annual download requests processed.")

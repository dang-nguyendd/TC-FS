import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import netCDF4

from pathlib import Path

# ============================================================
# 1. CONFIGURATION
# ============================================================
YEAR = 1981
INPUT_DIR = Path("./.data/ERA5_TC/pressure_levels")
OUTPUT_FILE = INPUT_DIR / f"ERA5_{YEAR}_mste.nc"

FILES = {
    "temperature": INPUT_DIR / f"ERA5_{YEAR}_temperature.nc",
    "humidity": INPUT_DIR / f"ERA5_{YEAR}_humidity.nc",
    "vorticity": INPUT_DIR / f"ERA5_{YEAR}_vorticity.nc",
    "wind": INPUT_DIR / f"ERA5_{YEAR}_wind.nc",
    "geopotential": INPUT_DIR / f"ERA5_{YEAR}_geopotential.nc",
}

# Physical constants
CP = 1004.0       # J kg-1 K-1
LV = 2.5e6        # J kg-1
PLEV = 850        # hPa

# ============================================================
# 2. OPEN DATASETS
# ============================================================

print("Opening ERA5 datasets...")

ds_temp = xr.open_dataset(FILES["temperature"])
ds_hum = xr.open_dataset(FILES["humidity"])
ds_geo = xr.open_dataset(FILES["geopotential"])

# ============================================================
# 3. EXTRACT VARIABLES AT 850 hPa
# ============================================================

print("Extracting 850 hPa variables...")

# Temperature (K)
T850 = ds_temp["t"].sel(pressure_level=PLEV)

# Specific humidity (kg/kg)
q850 = ds_hum["q"].sel(pressure_level=PLEV)

# Geopotential (m2/s2)
phi850 = ds_geo["z"].sel(pressure_level=PLEV)

# ============================================================
# 4. ALIGN DATASETS
# ============================================================

print("Aligning coordinates...")

T850, q850, phi850 = xr.align(
    T850, q850, phi850,
    join="exact"
)

# ============================================================
# 5. CALCULATE MSTE
# ============================================================

print("Calculating MStE...")

mste = CP * T850 + LV * q850 + phi850

mste.name = "mste"
mste.attrs = {
    "long_name": "Moist static energy at 850 hPa",
    "units": "J kg-1",
    "formula": "Cp*T850 + Lv*q850 + geopotential850",
    "Cp": CP,
    "Lv": LV,
    "pressure_level": PLEV,
    "description": (
        "Moist static energy calculated from ERA5 "
        "temperature, specific humidity and geopotential."
    )
}

# ============================================================
# 6. CREATE OUTPUT DATASET
# ============================================================

output_ds = mste.to_dataset()

output_ds.attrs = {
    "title": "ERA5 Moist Static Energy",
    "year": f"{YEAR}",
    "source": "ERA5",
    "pressure_level": "850 hPa",
    "spatial_resolution": "0.25 degree",
    "temporal_resolution": "6-hourly"
}

# ============================================================
# 7. EXPORT COMPRESSED NETCDF4
# ============================================================

encoding = {
    "mste": {
        "zlib": True,
        "complevel": 4,
        "dtype": "float32"
    }
}

print(f"Saving to {OUTPUT_FILE}...")

output_ds.to_netcdf(
    OUTPUT_FILE,
    engine="netcdf4",
    encoding=encoding
)

# ============================================================
# 8. CLOSE DATASETS
# ============================================================

ds_temp.close()
ds_hum.close()
ds_geo.close()
output_ds.close()

print("\nMStE calculation completed!")
print(f"Output: {OUTPUT_FILE}")

# ============================================================
# 9. VERIFY OUTPUT
# ============================================================

with xr.open_dataset(OUTPUT_FILE) as check:
    print("\nOutput dataset:")
    print(check)
    print("\nMStE statistics:")
    print(check["mste"].mean().values)
    print(check["mste"].min().values)
    print(check["mste"].max().values)

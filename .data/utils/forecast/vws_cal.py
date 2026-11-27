
import xarray as xr
import numpy as np
from pathlib import Path
from dask.diagnostics import ProgressBar
import dask

# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = Path("./.data/ERA5_TC/pressure_levels")
YEAR = 1984
INPUT_FILE = DATA_DIR / f"ERA5_{YEAR}_wind.nc"
OUTPUT_FILE = DATA_DIR / f"ERA5_{YEAR}_vws.nc"

UPPER_LEVEL = 200
LOWER_LEVEL = 850

# Compression:
# 0 = no compression (fastest)
# 1 = light compression (recommended)
# 4 = stronger compression (slower)

COMPRESSION_LEVEL = 1

# ============================================================
# 1. OPEN DATASET USING ORIGINAL STORAGE CHUNKS
# ============================================================

print("Opening ERA5 wind dataset...")

ds = xr.open_dataset(
    INPUT_FILE,
    engine="netcdf4",
    chunks={}   # Use original NetCDF storage chunks
)

try:

    # ========================================================
    # 2. SELECT YEAR
    # ========================================================

    print(f"\nSelecting data for {YEAR}...")

    ds = ds.sel(
        valid_time=slice(
            f"{YEAR}-01-01",
            f"{YEAR}-12-31T23:59:59"
        )
    )

    print("Time steps:", ds.sizes["valid_time"])

    # ========================================================
    # 3. EXTRACT WIND COMPONENTS
    # ========================================================

    print("\nExtracting wind components...")

    u200 = ds["u"].sel(
        pressure_level=UPPER_LEVEL,
        drop=True
    )

    u850 = ds["u"].sel(
        pressure_level=LOWER_LEVEL,
        drop=True
    )

    v200 = ds["v"].sel(
        pressure_level=UPPER_LEVEL,
        drop=True
    )

    v850 = ds["v"].sel(
        pressure_level=LOWER_LEVEL,
        drop=True
    )

    # ========================================================
    # 4. CALCULATE VERTICAL WIND SHEAR
    # ========================================================

    print("Building vertical wind shear calculation...")

    vws = np.sqrt(
        (u200 - u850)**2 +
        (v200 - v850)**2
    )

    vws = vws.astype("float32")

    # ========================================================
    # 5. CREATE OUTPUT DATASET
    # ========================================================

    output_ds = xr.Dataset({
        "vertical_wind_shear": vws
    })

    output_ds["vertical_wind_shear"].attrs = {
        "long_name": "200-850 hPa vertical wind shear",
        "units": "m s-1",
        "formula": "sqrt((u200-u850)^2 + (v200-v850)^2)",
        "upper_pressure_level": UPPER_LEVEL,
        "lower_pressure_level": LOWER_LEVEL
    }

    output_ds.attrs = {
        "title": f"ERA5 {YEAR} Vertical Wind Shear",
        "source": "ERA5 pressure-level reanalysis",
        "year": YEAR
    }

    # ========================================================
    # 6. MATCH OUTPUT CHUNKS TO DASK CHUNKS
    # ========================================================

    print("\nPreparing output chunks...")

    # Dimensions are:
    # valid_time, latitude, longitude

    chunksizes = tuple(
        int(dim_chunks[0])
        for dim_chunks in vws.data.chunks
    )

    print("Output chunks:", chunksizes)
    print("Output dimensions:", vws.shape)

    encoding = {
        "vertical_wind_shear": {
            "dtype": "float32",
            "zlib": COMPRESSION_LEVEL > 0,
            "complevel": COMPRESSION_LEVEL,
            "shuffle": True,
            "chunksizes": chunksizes
        }
    }

    # ========================================================
    # 7. EXPORT WITH PROGRESS BAR
    # ========================================================

    print("\nExporting vertical wind shear...")
    print("This may take some time for the first computation.")

    dask.config.set(scheduler="threads")

    with ProgressBar():

        output_ds.to_netcdf(
            OUTPUT_FILE,
            engine="netcdf4",
            format="NETCDF4",
            encoding=encoding
        )

    print("\n========================================")
    print("VERTICAL WIND SHEAR COMPLETED")
    print("========================================")
    print("Output:", OUTPUT_FILE)
    print("Year:", YEAR)
    print("Pressure levels:", f"{UPPER_LEVEL}-{LOWER_LEVEL} hPa")
    print("Dimensions:", vws.shape)
    print("Chunks:", chunksizes)
    print("Compression level:", COMPRESSION_LEVEL)
    print("Units: m/s")
    print("========================================")

finally:
    ds.close()



import xarray as xr
import numpy as np
import pandas as pd
import os
import netCDF4

from pathlib import Path

# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_DIR = Path("./.data/ERA5_TC/pressure_levels")

# Input files
TC_FILE = Path("./.data/v04r01/IBTrACS.WP.19801984.nc")
VARIABLE_NAME = "vws"
ERA5_VARIABLE = "vertical_wind_shear"
ERA5_FILE = DATA_DIR / f"ERA5_19801984_{VARIABLE_NAME}.nc"

# Variable name to add to IBTrACS
OUTPUT_VARIABLE = f"era5_{VARIABLE_NAME}"

PRESSURE = f"{VARIABLE_NAME}_pressure_level"

# ERA5 coordinate names
ERA5_TIME = "valid_time"
ERA5_LAT = "latitude"
ERA5_LON = "longitude"

# IBTrACS variable names
TC_TIME = "time"
TC_LAT = "lat"
TC_LON = "lon"

# Interpolation method: linear or nearest
INTERPOLATION_METHOD = "linear"


# ============================================================
# 2. LOAD IBTRACS DATA
# ============================================================

print("Reading IBTrACS dataset...")

# Load only the coordinates needed for interpolation
with xr.open_dataset(TC_FILE) as ds:
    tc_time = pd.to_datetime(
        ds[TC_TIME].values.ravel(),
        errors="coerce"
    ).to_numpy(dtype="datetime64[ns]")

    tc_lat = ds[TC_LAT].values.ravel().astype(float)
    tc_lon = ds[TC_LON].values.ravel().astype(float)

    original_shape = ds[TC_TIME].shape
    tc_dims = ds[TC_TIME].dims

    if ds[TC_LAT].dims != tc_dims or ds[TC_LON].dims != tc_dims:
        raise ValueError("IBTrACS coordinates have inconsistent dimensions.")

n_records = len(tc_time)

print("Number of TC records:", n_records)
print("TC dimensions:", original_shape)

# ============================================================
# 3. IDENTIFY VALID TC RECORDS
# ============================================================

valid = (
    ~pd.isna(tc_time)
    & np.isfinite(tc_lat)
    & np.isfinite(tc_lon)
)

print("Valid TC records:", valid.sum())
print("Invalid TC records:", (~valid).sum())

# ============================================================
# 4. OPEN ERA5 DATASET
# ============================================================

print("\nOpening ERA5 dataset...")

# Dask chunks reduce memory usage
ds_era5 = xr.open_dataset(
    ERA5_FILE,
    engine="netcdf4",
    chunks={ERA5_TIME: 24}
)

if ERA5_VARIABLE not in ds_era5:
    raise KeyError(
        f"Variable '{ERA5_VARIABLE}' not found. "
        f"Available variables: {list(ds_era5.data_vars)}"
    )

# Sort coordinates for interpolation
ds_era5 = ds_era5.sortby(ERA5_TIME)
ds_era5 = ds_era5.sortby(ERA5_LAT)
ds_era5 = ds_era5.sortby(ERA5_LON)

era5_var = ds_era5[ERA5_VARIABLE]

# ============================================================
# 5. MATCH LONGITUDE CONVENTION
# ============================================================

era5_lon = ds_era5[ERA5_LON].values

if era5_lon.min() >= 0:
    # ERA5 longitude: 0 to 360
    tc_lon_adjusted = tc_lon % 360
else:
    # ERA5 longitude: -180 to 180
    tc_lon_adjusted = ((tc_lon + 180) % 360) - 180

# ============================================================
# 6. EXTRACT ERA5 VALUES AT TC POSITIONS
# ============================================================

print("\nInterpolating ERA5 values at TC positions...")

# Only interpolate valid TC records
query_time = xr.DataArray(
    tc_time[valid],
    dims="record"
)

query_lat = xr.DataArray(
    tc_lat[valid],
    dims="record"
)

query_lon = xr.DataArray(
    tc_lon_adjusted[valid],
    dims="record"
)

# Identify additional dimensions (e.g. pressure_level)
extra_dims = [
    dim for dim in era5_var.dims
    if dim not in (ERA5_TIME, ERA5_LAT, ERA5_LON)
]

# Interpolate at each TC record
sampled = era5_var.interp(
    {
        ERA5_TIME: query_time,
        ERA5_LAT: query_lat,
        ERA5_LON: query_lon
    },
    method=INTERPOLATION_METHOD
)

# Compute the sampled values
sampled = sampled.compute()

# Arrange dimensions as:
# record, pressure_level (if available)
sampled = sampled.transpose("record", *extra_dims)

sampled_values = sampled.values

# ============================================================
# 7. RESTORE ORIGINAL TC ARRAY SHAPE
# ============================================================

print("\nMapping values to TC records...")

extra_shape = tuple(
    ds_era5.sizes[dim] for dim in extra_dims
)

mapped = np.full(
    (n_records, *extra_shape),
    np.nan,
    dtype=np.float32
)

mapped[valid] = sampled_values.astype(np.float32)

mapped = mapped.reshape(
    *original_shape,
    *extra_shape
)

# Output dimensions
if extra_dims:
    output_extra_dims = tuple(
        f"{OUTPUT_VARIABLE}_{dim}"
        for dim in extra_dims
    )
    output_dims = (*tc_dims, *output_extra_dims)
else:
    output_dims = tc_dims

print("Output dimensions:", output_dims)
print("Mapped shape:", mapped.shape)

# ============================================================
# 8. PREPARE OUTPUT VARIABLE AND CACHE ERA5 COORDINATES
# ============================================================

output_attrs = dict(era5_var.attrs)

output_attrs.update({
    "long_name": f"ERA5 {ERA5_VARIABLE} interpolated at TC positions",
    "source": ERA5_FILE.name,
    "interpolation_method": INTERPOLATION_METHOD,
    "spatial_coordinates": "IBTrACS longitude and latitude",
    "temporal_coordinate": "IBTrACS time"
})

# Cache dimension information BEFORE closing ERA5
extra_sizes = {
    dim: ds_era5.sizes[dim]
    for dim in extra_dims
}

extra_coords = {
    dim: ds_era5[dim].values.copy()
    for dim in extra_dims
}

# Close ERA5 after all required information is cached
ds_era5.close()

# ============================================================
# 9. WRITE DIRECTLY TO EXISTING IBTRACS FILE
# ============================================================

print("\nWriting directly to IBTRACS file...")

with netCDF4.Dataset(TC_FILE, "a") as nc:

    # --------------------------------------------------------
    # 9.1 Create additional dimensions if required
    # --------------------------------------------------------

    if extra_dims:

        for dim in extra_dims:

            output_dim = f"{OUTPUT_VARIABLE}_{dim}"

            if output_dim not in nc.dimensions:

                nc.createDimension(
                    output_dim,
                    extra_sizes[dim]
                )

            elif len(nc.dimensions[output_dim]) != extra_sizes[dim]:

                raise ValueError(
                    f"Dimension mismatch for {output_dim}"
                )

            # Create coordinate variable
            if output_dim not in nc.variables:

                coord = nc.createVariable(
                    output_dim,
                    "f4",
                    (output_dim,)
                )

                coord[:] = extra_coords[dim]

            else:

                existing = nc.variables[output_dim][:]

                if not np.allclose(
                    existing,
                    extra_coords[dim],
                    equal_nan=True
                ):
                    raise ValueError(
                        f"Coordinate mismatch: {output_dim}"
                    )

    # --------------------------------------------------------
    # 9.2 Create or reuse output variable
    # --------------------------------------------------------

    if OUTPUT_VARIABLE in nc.variables:

        print("Existing variable found:", OUTPUT_VARIABLE)

        nc_var = nc.variables[OUTPUT_VARIABLE]

        if tuple(nc_var.dimensions) != output_dims:
            raise ValueError(
                f"Existing dimensions {nc_var.dimensions} "
                f"do not match {output_dims}"
            )

        if nc_var.shape != mapped.shape:
            raise ValueError(
                f"Existing shape {nc_var.shape} "
                f"does not match {mapped.shape}"
            )

    else:

        print("Creating new variable:", OUTPUT_VARIABLE)

        # Chunk sizes for all dimensions
        chunksizes = tuple(
            min(64, len(nc.dimensions[d]))
            for d in output_dims
        )

        nc_var = nc.createVariable(
            OUTPUT_VARIABLE,
            "f4",
            output_dims,
            zlib=True,
            complevel=4,
            chunksizes=chunksizes
        )

    # --------------------------------------------------------
    # 9.3 Write data and attributes
    # --------------------------------------------------------

    nc_var[:] = mapped

    for key, value in output_attrs.items():

        if value is not None:
            nc_var.setncattr(key, value)

    nc.sync()

print("\nSuccessfully updated:")
print(TC_FILE)

# ============================================================
# 10. VERIFY OUTPUT
# ============================================================

with xr.open_dataset(TC_FILE, engine="netcdf4") as check:

    print("\nNew variable:")
    print(check[OUTPUT_VARIABLE])

    values = check[OUTPUT_VARIABLE].values

    print("\nStatistics:")
    print("Valid values:", np.isfinite(values).sum())
    print("Missing values:", np.isnan(values).sum())

    if np.isfinite(values).any():
        print("Minimum:", np.nanmin(values))
        print("Maximum:", np.nanmax(values))
        print("Mean:", np.nanmean(values))

print("\nCompleted!")

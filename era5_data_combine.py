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

INPUT_DIR = Path("./.data/ERA5_TC/pressure_levels")

START_YEAR = 1980
END_YEAR = 1984

# Choose: temperature, humidity, vorticity,
#         wind, geopotential, mste, vws

VARIABLE = "vws"

TIME_DIM = "valid_time"

# Number of time records copied per iteration
CHUNK_TIME = 24

# NetCDF4 compression
COMPLEVEL = 4

OUTPUT_FILE = (
    INPUT_DIR / f"ERA5_{START_YEAR}{END_YEAR}_{VARIABLE}.nc"
)

# ============================================================
# 2. COLLECT INPUT FILES
# ============================================================

input_files = [
    INPUT_DIR / f"ERA5_{year}_{VARIABLE}.nc"
    for year in range(START_YEAR, END_YEAR + 1)
]

for file_path in input_files:
    if not file_path.exists():
        raise FileNotFoundError(f"Missing file: {file_path}")

print("Input files:")
for file_path in input_files:
    print(f"  {file_path.name}")

# ============================================================
# 3. INSPECT INPUT FILES
# ============================================================

print("\nChecking input dimensions...")

total_time = 0
first_file = input_files[0]

with netCDF4.Dataset(first_file, "r") as src:
    if TIME_DIM not in src.dimensions:
        raise ValueError(f"Missing dimension: {TIME_DIM}")

    reference_dims = {
        name: len(dim)
        for name, dim in src.dimensions.items()
    }

    reference_vars = {
        name: (var.dimensions, var.dtype)
        for name, var in src.variables.items()
    }

for file_path in input_files:
    with netCDF4.Dataset(file_path, "r") as src:

        if TIME_DIM not in src.dimensions:
            raise ValueError(f"{TIME_DIM} missing in {file_path}")

        # Check all non-time dimensions
        for dim_name, dim_size in reference_dims.items():
            if dim_name == TIME_DIM:
                continue

            if dim_name not in src.dimensions:
                raise ValueError(
                    f"Dimension {dim_name} missing in {file_path}"
                )

            if len(src.dimensions[dim_name]) != dim_size:
                raise ValueError(
                    f"Dimension mismatch: {dim_name} in {file_path}"
                )

        # Check variables
        if set(src.variables) != set(reference_vars):
            raise ValueError(
                f"Variable mismatch in {file_path}"
            )

        for name, var in src.variables.items():
            if (
                var.dimensions != reference_vars[name][0]
                or var.dtype != reference_vars[name][1]
            ):
                raise ValueError(
                    f"Variable structure mismatch: {name} in {file_path}"
                )

        n_time = len(src.dimensions[TIME_DIM])
        total_time += n_time

        print(f"{file_path.name}: {n_time} records")

print(f"\nTotal records: {total_time}")

# ============================================================
# 4. CREATE OUTPUT FILE
# ============================================================

print("\nCreating output NetCDF4 file...")

with netCDF4.Dataset(
    OUTPUT_FILE,
    "w",
    format="NETCDF4"
) as dst:

    # --------------------------------------------------------
    # 4.1 Create dimensions
    # --------------------------------------------------------

    with netCDF4.Dataset(first_file, "r") as src:

        for dim_name, dim in src.dimensions.items():

            if dim_name == TIME_DIM:
                dst.createDimension(dim_name, total_time)
            else:
                dst.createDimension(dim_name, len(dim))

        # ----------------------------------------------------
        # 4.2 Copy global attributes
        # ----------------------------------------------------

        dst.setncatts(src.__dict__)

        # ----------------------------------------------------
        # 4.3 Create output variables
        # ----------------------------------------------------

        for name, src_var in src.variables.items():

            kwargs = {}

            # Preserve fill value
            if "_FillValue" in src_var.ncattrs():
                kwargs["fill_value"] = src_var.getncattr("_FillValue")

            # Apply compression only to numeric variables
            dtype = np.dtype(src_var.dtype)

            if dtype.kind in "iufc":
                kwargs.update({
                    "zlib": True,
                    "complevel": COMPLEVEL,
                    "shuffle": True
                })

            # Choose manageable chunk sizes
            if src_var.dimensions:
                chunk_sizes = []

                for dim_name in src_var.dimensions:
                    dim_size = (
                        total_time if dim_name == TIME_DIM
                        else len(dst.dimensions[dim_name])
                    )

                    if dim_name == TIME_DIM:
                        chunk_sizes.append(min(CHUNK_TIME, dim_size))
                    else:
                        chunk_sizes.append(min(64, dim_size))

                kwargs["chunksizes"] = tuple(chunk_sizes)

            dst_var = dst.createVariable(
                name,
                src_var.datatype,
                src_var.dimensions,
                **kwargs
            )

            # Copy variable attributes
            attrs = {
                attr: src_var.getncattr(attr)
                for attr in src_var.ncattrs()
                if attr != "_FillValue"
            }

            dst_var.setncatts(attrs)

    # ========================================================
    # 5. COPY DATA IN SMALL TIME CHUNKS
    # ========================================================

    print("\nCopying data...")

    time_offset = 0

    for file_path in input_files:

        print(f"\nProcessing: {file_path.name}")

        with netCDF4.Dataset(file_path, "r") as src:

            n_time = len(src.dimensions[TIME_DIM])

            # Copy each variable
            for name, src_var in src.variables.items():

                dst_var = dst.variables[name]

                # Variables without time dimension:
                # Copy only once (e.g. latitude, longitude,
                # pressure_level).
                if TIME_DIM not in src_var.dimensions:

                    if time_offset == 0:
                        dst_var[:] = src_var[:]

                    continue

                # Position of time dimension
                time_axis = src_var.dimensions.index(TIME_DIM)

                # Copy in small chunks
                for start in range(0, n_time, CHUNK_TIME):

                    end = min(start + CHUNK_TIME, n_time)

                    src_slices = [slice(None)] * src_var.ndim
                    dst_slices = [slice(None)] * src_var.ndim

                    src_slices[time_axis] = slice(start, end)
                    dst_slices[time_axis] = slice(
                        time_offset + start,
                        time_offset + end
                    )

                    dst_var[tuple(dst_slices)] = (
                        src_var[tuple(src_slices)]
                    )

        time_offset += n_time

        print(
            f"Completed: {file_path.name} "
            f"({time_offset}/{total_time} records)"
        )

# ============================================================
# 6. VERIFY OUTPUT
# ============================================================

print("\nCombination completed!")

with netCDF4.Dataset(OUTPUT_FILE, "r") as check:

    print("\nOutput file:")
    print(OUTPUT_FILE)

    print("\nDimensions:")

    for name, dim in check.dimensions.items():
        print(f"  {name}: {len(dim)}")

    print("\nVariables:")

    for name, var in check.variables.items():
        print(
            f"  {name}: {var.dimensions}, "
            f"{var.dtype}, "
            f"compression={var.filters()}"
        )

    time_values = check.variables[TIME_DIM]

    print("\nFirst timestamp:", time_values[0])
    print("Last timestamp:", time_values[-1])

print(
    f"\nOutput size: "
    f"{OUTPUT_FILE.stat().st_size / (1024**3):.3f} GB"
)

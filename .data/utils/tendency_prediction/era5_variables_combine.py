"""
Append ERA5 NetCDF Variables into an Existing Dataset
======================================================

Purpose:
    Append the data variables from a second ERA5 NetCDF file (file2)
    directly into the first ERA5 NetCDF file (file1), without creating
    a separate combined output file.

Workflow:
    1. Open file1 in read/write mode.
    2. Open file2 in read-only mode.
    3. Check that shared coordinates (time, latitude, longitude)
       match between the two datasets.
    4. Rename pressure-level dimensions to keep different variables'
       pressure levels independent.
    5. Create the required dimensions and coordinate variables
       in file1.
    6. Append data variables from file2 into file1 in chunks to
       reduce memory usage.
    7. Preserve variable attributes and apply compression.
    8. Save changes directly to file1.

Example:
    Input file1:
        ERA5_19801984_temperature.nc
        - t(valid_time, pressure_level, latitude, longitude)

    Input file2:
        ERA5_19801984_humidity.nc
        - q(valid_time, pressure_level, latitude, longitude)

    Result in file1:
        - t(valid_time, temperature_pressure_level, latitude, longitude)
        - q(valid_time, humidity_pressure_level, latitude, longitude)

Important:
    - file1 is modified directly.
    - file2 remains unchanged.
    - Back up file1 before execution.
    - Both datasets must have matching shared coordinates.
    - Data are copied in chunks to reduce memory consumption.
    - Do not interrupt the process during writing.

Author: ERA5 Data Preprocessing
"""
import argparse
import re
from pathlib import Path

import numpy as np
from netCDF4 import Dataset


def infer_variable_prefix(file_path):
    stem = Path(file_path).stem

    if stem.startswith("ERA5_"):
        stem = stem[5:]

    # Remove year prefix, e.g. 19801984_temperature -> temperature
    stem = re.sub(r"^\d{4}(\d{4})?_", "", stem)

    # Also support trailing year ranges
    stem = re.sub(r"_\d{4}(\d{4})?$", "", stem)

    return re.sub(r"[^a-zA-Z0-9_]", "_", stem).strip("_").lower()


def append_netcdf(file1, file2, chunk_size=24):
    file1 = Path(file1)
    file2 = Path(file2)

    if not file1.exists():
        raise FileNotFoundError(file1)

    if not file2.exists():
        raise FileNotFoundError(file2)

    if file1.resolve() == file2.resolve():
        raise ValueError("Input files must be different.")

    prefix = infer_variable_prefix(file2)

    print("=" * 70)
    print("APPENDING ERA5 DATA")
    print("=" * 70)
    print(f"Destination: {file1}")
    print(f"Source:      {file2}")
    print(f"New prefix:  {prefix}")

    with Dataset(file2, "r") as src, Dataset(file1, "r+") as dst:

        # --------------------------------------------------
        # 1. Check shared dimensions and coordinates
        # --------------------------------------------------

        print("\nChecking shared dimensions...")

        dimension_mapping = {}

        for dim, size in src.dimensions.items():

            # Give pressure levels an independent dimension
            if "pressure" in dim.lower() or dim.lower() in {
                "plev", "isobaricinpa", "isobarichpa"
            }:
                new_dim = f"{prefix}_pressure_level"
            else:
                new_dim = dim

            dimension_mapping[dim] = new_dim

            if new_dim in dst.dimensions:
                if len(dst.dimensions[new_dim]) != len(size):
                    raise ValueError(
                        f"Dimension mismatch: {new_dim}"
                    )

                # Check matching coordinate values
                if dim in src.variables and new_dim in dst.variables:
                    a = src.variables[dim][:]
                    b = dst.variables[new_dim][:]

                    if not np.array_equal(a, b):
                        raise ValueError(
                            f"Coordinate mismatch: {dim}"
                        )

            else:
                print(f"  Creating dimension: {new_dim}")
                dst.createDimension(new_dim, len(size))

                # Copy the dimension coordinate variable
                if dim in src.variables:
                    source_coord = src.variables[dim]

                    # Preserve _FillValue during variable creation.
                    fill_value = (
                        source_coord.getncattr("_FillValue")
                        if "_FillValue" in source_coord.ncattrs()
                        else None
                    )

                    target_coord = dst.createVariable(
                        new_dim,
                        source_coord.datatype,
                        (new_dim,),
                        fill_value=fill_value
                    )

                    # Copy remaining attributes.
                    for attr in source_coord.ncattrs():
                        if attr != "_FillValue":
                            target_coord.setncattr(
                                attr, source_coord.getncattr(attr)
                            )

                    target_coord[:] = source_coord[:]

        # --------------------------------------------------
        # 2. Check shared auxiliary coordinates
        # --------------------------------------------------

        for name in ("valid_time", "latitude", "longitude",
                     "expver", "number"):

            if name in src.variables and name in dst.variables:
                if not np.array_equal(
                    src.variables[name][:],
                    dst.variables[name][:]
                ):
                    raise ValueError(
                        f"Shared coordinate mismatch: {name}"
                    )

        # --------------------------------------------------
        # 3. Append data variables
        # --------------------------------------------------

        source_data_vars = [
            name for name in src.variables
            if name not in src.dimensions
            and name not in dst.variables
        ]

        print("\nVariables to append:", source_data_vars)

        for name in source_data_vars:

            if name in dst.variables:
                raise ValueError(
                    f"Variable '{name}' already exists in destination."
                )

            source_var = src.variables[name]

            new_dimensions = tuple(
                dimension_mapping[d]
                for d in source_var.dimensions
            )

            print(f"\nAppending: {name}")
            print(f"  Dimensions: {new_dimensions}")
            print(f"  Shape: {source_var.shape}")

            # Preserve fill value if present
            fill_value = (
                source_var.getncattr("_FillValue")
                if "_FillValue" in source_var.ncattrs()
                else None
            )

            target_var = dst.createVariable(
                name,
                source_var.datatype,
                new_dimensions,
                zlib=True,
                complevel=1,
                shuffle=True,
                fill_value=fill_value
            )

            # Copy variable attributes
            for attr in source_var.ncattrs():
                if attr != "_FillValue":
                    target_var.setncattr(
                        attr, source_var.getncattr(attr)
                    )

            # Copy data in chunks along the first dimension
            if source_var.ndim == 0:
                target_var.assignValue(source_var.getValue())

            else:
                total = source_var.shape[0]

                for start in range(0, total, chunk_size):
                    end = min(start + chunk_size, total)

                    target_var[start:end, ...] = (
                        source_var[start:end, ...]
                    )

                    print(
                        f"  Written: {end}/{total}",
                        end="\r"
                    )

                print()

        # --------------------------------------------------
        # 4. Update global metadata
        # --------------------------------------------------

        dst.setncattr(
            "combined_variables",
            ", ".join(source_data_vars)
        )

        dst.setncattr(
            "appended_source",
            file2.name
        )

        dst.sync()

    print("\n" + "=" * 70)
    print("APPENDING COMPLETED SUCCESSFULLY")
    print("=" * 70)
    print(f"Updated file: {file1}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Append one ERA5 NetCDF file into another."
    )

    parser.add_argument(
        "file1",
        nargs="?",
        default="../../ERA5_TC/pressure_levels/19801984/ERA5_19801984_temperature.nc"
    )

    parser.add_argument(
        "file2",
        nargs="?",
        default="../../ERA5_TC/pressure_levels/19801984/ERA5_19801984_humidity.nc"
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=24,
        help="Number of time steps written per chunk."
    )

    args = parser.parse_args()

    append_netcdf(
        args.file1,
        args.file2,
        chunk_size=args.chunk_size
    )

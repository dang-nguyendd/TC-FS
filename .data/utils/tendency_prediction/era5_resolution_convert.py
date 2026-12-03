
import argparse
import gc
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import xarray as xr


# ============================================================
# DEFAULT TARGET GRID: MATCH YOUR TC DATA
# ============================================================

SOUTH = 0.0
NORTH = 50.0
WEST = 100.0
EAST = 180.0

TARGET_RESOLUTION = 1.0

# Windows replacement retry settings
MAX_REPLACE_ATTEMPTS = 10
REPLACE_RETRY_DELAY = 3


# ============================================================
# COORDINATE UTILITIES
# ============================================================

def find_coordinate(ds, candidates):
    """Find a coordinate or dimension using possible names."""

    for name in candidates:
        if name in ds.coords or name in ds.dims:
            return name

    raise ValueError(
        f"Could not find coordinate. Tried: {candidates}"
    )


def get_grid_resolution(coord):
    """Estimate regular grid resolution from coordinate spacing."""

    values = np.asarray(coord.values, dtype=float)

    if len(values) < 2:
        return None

    differences = np.abs(np.diff(values))
    return float(np.median(differences))


def create_target_grid():
    """
    Create target grid using cell-centre coordinates.

    Latitude:  0.5, 1.5, ..., 49.5
    Longitude: 100.5, 101.5, ..., 179.5
    """

    target_lat = np.arange(
        SOUTH + TARGET_RESOLUTION / 2,
        NORTH,
        TARGET_RESOLUTION
    )

    target_lon = np.arange(
        WEST + TARGET_RESOLUTION / 2,
        EAST,
        TARGET_RESOLUTION
    )

    return target_lat, target_lon


def create_temp_path(input_file):
    """
    Create a unique temporary filename in the same directory.

    Keeping the temporary file on the same filesystem allows
    os.replace() to perform an atomic replacement when possible.
    """

    fd, temp_path = tempfile.mkstemp(
        prefix=input_file.stem + "_regridding_",
        suffix=".nc",
        dir=input_file.parent
    )

    os.close(fd)

    # NetCDF needs to create the file itself.
    os.remove(temp_path)

    return Path(temp_path)


# ============================================================
# VALIDATE TEMPORARY OUTPUT
# ============================================================

def validate_regridded_file(
    temp_file,
    lat_name,
    lon_name,
    target_lat,
    target_lon
):
    """
    Independently reopen and validate the written NetCDF file.

    This ensures that the temporary file is readable and has
    the expected spatial dimensions before replacing the original.
    """

    print("\nValidating temporary NetCDF file...")

    check_ds = xr.open_dataset(
        temp_file,
        engine="netcdf4"
    )

    try:
        if check_ds.sizes[lat_name] != len(target_lat):
            raise ValueError(
                f"Unexpected latitude size: "
                f"{check_ds.sizes[lat_name]}"
            )

        if check_ds.sizes[lon_name] != len(target_lon):
            raise ValueError(
                f"Unexpected longitude size: "
                f"{check_ds.sizes[lon_name]}"
            )

        if not np.allclose(
            check_ds[lat_name].values,
            target_lat
        ):
            raise ValueError("Latitude coordinate validation failed.")

        if not np.allclose(
            check_ds[lon_name].values,
            target_lon
        ):
            raise ValueError("Longitude coordinate validation failed.")

        print("Temporary file validation successful.")
        print(f"Dimensions: {check_ds.sizes}")

    finally:
        check_ds.close()

    del check_ds
    gc.collect()


# ============================================================
# SAFE FILE REPLACEMENT
# ============================================================

def replace_original_file(temp_file, input_file):
    """
    Replace the original file with the validated temporary file.

    Retry because Windows may temporarily lock files.
    If replacement fails, the temporary file is preserved.
    """

    print("\nReplacing original file...")

    for attempt in range(MAX_REPLACE_ATTEMPTS):

        try:
            os.replace(temp_file, input_file)

            print("\n" + "=" * 70)
            print("ORIGINAL FILE SUCCESSFULLY REPLACED")
            print("=" * 70)

            return

        except PermissionError:

            if attempt == MAX_REPLACE_ATTEMPTS - 1:

                print("\nERROR: Windows could not replace the original file.")
                print(
                    "The validated temporary file has been preserved:"
                )
                print(temp_file)

                print(
                    "\nClose applications that may be accessing the "
                    "original NetCDF file, then retry the replacement."
                )

                raise

            print(
                f"File access denied. "
                f"Retrying ({attempt + 1}/{MAX_REPLACE_ATTEMPTS})..."
            )

            time.sleep(REPLACE_RETRY_DELAY)


# ============================================================
# MAIN REGRIDDING FUNCTION
# ============================================================

def regrid_dataset(input_file, method="linear"):

    input_file = Path(input_file).resolve()

    if not input_file.exists():
        raise FileNotFoundError(input_file)

    temp_file = create_temp_path(input_file)

    # Keep references separate so that every dataset can be closed.
    source_ds = None
    working_ds = None
    regridded = None

    write_completed = False

    print("=" * 70)
    print("ERA5 IN-PLACE REGRIDDING")
    print("=" * 70)

    print(f"\nInput file: {input_file}")
    print(f"Temporary file: {temp_file}")

    try:

        # ----------------------------------------------------
        # 1. OPEN ORIGINAL DATASET
        # ----------------------------------------------------

        print("\nOpening dataset...")

        source_ds = xr.open_dataset(
            input_file,
            engine="netcdf4"
        )

        print(source_ds)

        lat_name = find_coordinate(
            source_ds,
            ["latitude", "lat"]
        )

        lon_name = find_coordinate(
            source_ds,
            ["longitude", "lon"]
        )

        original_lat_res = get_grid_resolution(
            source_ds[lat_name]
        )

        original_lon_res = get_grid_resolution(
            source_ds[lon_name]
        )

        print("\nOriginal resolution:")
        print(f"Latitude: {original_lat_res}")
        print(f"Longitude: {original_lon_res}")

        # ----------------------------------------------------
        # 2. CREATE TARGET GRID
        # ----------------------------------------------------

        target_lat, target_lon = create_target_grid()

        print("\nTarget grid:")
        print(f"Latitude points: {len(target_lat)}")
        print(f"Longitude points: {len(target_lon)}")

        # ----------------------------------------------------
        # 3. SORT COORDINATES
        # ----------------------------------------------------

        print("\nSorting coordinates...")

        working_ds = source_ds.sortby(lat_name)
        working_ds = working_ds.sortby(lon_name)

        # Remove duplicate longitudes if present.
        lon_values = np.asarray(
            working_ds[lon_name].values
        )

        if len(np.unique(lon_values)) != len(lon_values):

            print("Duplicate longitudes detected. Removing duplicates.")

            _, unique_indices = np.unique(
                lon_values,
                return_index=True
            )

            working_ds = working_ds.isel(
                {lon_name: np.sort(unique_indices)}
            )

        # ----------------------------------------------------
        # 4. CHECK SPATIAL COVERAGE
        # ----------------------------------------------------

        print("\nChecking spatial coverage...")

        source_lat_min = float(working_ds[lat_name].min())
        source_lat_max = float(working_ds[lat_name].max())

        source_lon_min = float(working_ds[lon_name].min())
        source_lon_max = float(working_ds[lon_name].max())

        print(
            f"Source latitude: {source_lat_min} to {source_lat_max}"
        )

        print(
            f"Source longitude: {source_lon_min} to {source_lon_max}"
        )

        if (
            target_lat.min() < source_lat_min
            or target_lat.max() > source_lat_max
            or target_lon.min() < source_lon_min
            or target_lon.max() > source_lon_max
        ):
            raise ValueError(
                "Source dataset does not fully cover target grid."
            )

        # ----------------------------------------------------
        # 5. CHECK IF ALREADY REGRIDDED
        # ----------------------------------------------------

        already_target = (
            working_ds.sizes[lat_name] == len(target_lat)
            and working_ds.sizes[lon_name] == len(target_lon)
            and np.allclose(
                working_ds[lat_name].values,
                target_lat
            )
            and np.allclose(
                working_ds[lon_name].values,
                target_lon
            )
        )

        if already_target:

            print("\nDataset already uses the target grid.")
            print("No interpolation required.")

            regridded = working_ds

        else:

            print(
                f"\nRegridding using {method} interpolation..."
            )

            regridded = working_ds.interp(
                {
                    lat_name: target_lat,
                    lon_name: target_lon
                },
                method=method
            )

        # ----------------------------------------------------
        # 6. PRESERVE FLOATING-POINT PRECISION
        # ----------------------------------------------------

        # xarray interpolation may promote float32 data to float64.
        # Convert floating-point variables back to their original
        # precision to reduce output file size.

        print("\nChecking variable data types...")

        for var in regridded.data_vars:

            original_dtype = source_ds[var].dtype

            if np.issubdtype(original_dtype, np.floating):

                if regridded[var].dtype != original_dtype:

                    print(
                        f"  {var}: "
                        f"{regridded[var].dtype} -> {original_dtype}"
                    )

                    regridded[var] = regridded[var].astype(
                        original_dtype
                    )

        # ----------------------------------------------------
        # 7. ADD METADATA
        # ----------------------------------------------------

        regridded.attrs["target_grid_resolution"] = (
            f"{TARGET_RESOLUTION} degree x "
            f"{TARGET_RESOLUTION} degree"
        )

        regridded.attrs["target_latitude_range"] = (
            f"{SOUTH} to {NORTH} degrees North"
        )

        regridded.attrs["target_longitude_range"] = (
            f"{WEST} to {EAST} degrees East"
        )

        regridded.attrs["regridding_method"] = (
            "No interpolation required"
            if already_target
            else method
        )

        regridded.attrs["regridding_description"] = (
            "ERA5 data interpolated to 1-degree grid-cell "
            "centre coordinates."
        )

        # ----------------------------------------------------
        # 8. VALIDATE OUTPUT DIMENSIONS
        # ----------------------------------------------------

        if (
            regridded.sizes[lat_name] != len(target_lat)
            or regridded.sizes[lon_name] != len(target_lon)
        ):
            raise ValueError(
                "Unexpected dimensions. Expected 50 x 80."
            )

        print("\nRegridded dataset:")
        print(regridded)

        # ----------------------------------------------------
        # 9. PREPARE COMPRESSION
        # ----------------------------------------------------

        encoding = {}

        for var in regridded.data_vars:

            if regridded[var].dtype.kind in "iuf":

                encoding[var] = {
                    "zlib": True,
                    "complevel": 1,
                    "shuffle": True
                }

        # ----------------------------------------------------
        # 10. WRITE TEMPORARY FILE
        # ----------------------------------------------------

        print("\nWriting temporary file:")
        print(temp_file)

        regridded.to_netcdf(
            temp_file,
            engine="netcdf4",
            encoding=encoding
        )

        write_completed = True

        print("\nTemporary file successfully written.")

        # ----------------------------------------------------
        # 11. CLOSE ALL DATASETS
        # ----------------------------------------------------

        print("\nClosing datasets and releasing file handles...")

        if regridded is not None:
            regridded.close()

        if working_ds is not None:
            working_ds.close()

        if source_ds is not None:
            source_ds.close()

        # Release Python references.
        regridded = None
        working_ds = None
        source_ds = None

        gc.collect()

        # ----------------------------------------------------
        # 12. VALIDATE TEMPORARY FILE INDEPENDENTLY
        # ----------------------------------------------------

        validate_regridded_file(
            temp_file=temp_file,
            lat_name=lat_name,
            lon_name=lon_name,
            target_lat=target_lat,
            target_lon=target_lon
        )

        # ----------------------------------------------------
        # 13. REPLACE ORIGINAL FILE
        # ----------------------------------------------------

        replace_original_file(
            temp_file=temp_file,
            input_file=input_file
        )

        # ----------------------------------------------------
        # 14. FINAL INFORMATION
        # ----------------------------------------------------

        final_size_mb = input_file.stat().st_size / (1024 ** 2)

        print(f"\nUpdated original file: {input_file}")
        print(f"Final file size: {final_size_mb:.2f} MB")
        print(f"Final resolution: {TARGET_RESOLUTION} x {TARGET_RESOLUTION} degree")
        print(f"Final dimensions: {len(target_lat)} x {len(target_lon)}")

        print("\n" + "=" * 70)
        print("REGRIDDING COMPLETED SUCCESSFULLY")
        print("=" * 70)

    except Exception:

        # Release all open datasets.
        for dataset in (regridded, working_ds, source_ds):

            if dataset is not None:
                try:
                    dataset.close()
                except Exception:
                    pass

        regridded = None
        working_ds = None
        source_ds = None

        gc.collect()

        # Delete only an incomplete output.
        # Preserve a completed temporary file if replacement failed.
        if temp_file.exists() and not write_completed:

            try:
                temp_file.unlink()
                print("\nIncomplete temporary file removed.")

            except OSError:
                print(
                    "\nWarning: Could not remove incomplete temporary file:"
                )
                print(temp_file)

        elif temp_file.exists() and write_completed:

            print("\nThe completed temporary file has been preserved:")
            print(temp_file)

        raise


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Safely regrid an ERA5 NetCDF file in place "
            "to 1-degree resolution."
        )
    )

    parser.add_argument(
        "input",
        type=str,
        nargs="?",
        default=(
            "../../ERA5_TC/pressure_levels/19801984/"
            "ERA5_19801984_mste.nc"
        ),
        help="ERA5 NetCDF file to regrid directly."
    )

    parser.add_argument(
        "--method",
        type=str,
        choices=["linear", "nearest"],
        default="linear",
        help="Interpolation method. Default: linear."
    )

    args = parser.parse_args()

    regrid_dataset(
        input_file=args.input,
        method=args.method
    )

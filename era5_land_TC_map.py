
import xarray as xr
import numpy as np
import pandas as pd
import netCDF4
from pathlib import Path
from collections import OrderedDict

# ============================================================
# CONFIGURATION
# ============================================================

TC_FILE = Path("./.data/v04r01/IBTrACS.WP.19801984.nc")

# Folder containing cl.nc, dl.nc, lcc.nc, etc.
LAND_DATA_DIR = Path("./.data/ERA5_TC/land_invariants")

RADIUS_DEG = 1.5

# If geo.nc contains geopotential in m2/s2, set True.
# If it already contains elevation in metres, set False.
GEO_IS_GEOPOTENTIAL = True

# If geo.nc is a global topography/bathymetry grid such as GEBCO,
# exclude negative ocean depths when calculating mean elevation.
TH_LAND_ONLY = False

GRAVITY = 9.80665

# ERA5-Land and other source files
# Set a variable name explicitly if a file contains multiple
# candidate data variables. None = automatically detect.

SOURCE_VARIABLES = {
    "th": None,
    "lsm": None,
    "cl": None,
    "dl": None,
    "cvh": None,
    "cvl": None,
    "tvh": None,
    "tvl": None,
    "slt": None,
}

# Input filename and output variable name
VARIABLE_CONFIG = OrderedDict({

    "th_mean": {
        "file": "geo.nc",
        "source": "th",
        "method": "mean",
        "units": "m",
        "description": "Mean topographic elevation within 1.5 degree radius"
    },

    "lsm_mean": {
        "file": "lsm.nc",
        "source": "lsm",
        "method": "mean",
        "units": "1",
        "description": "Mean land-sea mask within 1.5 degree radius"
    },

    "cl_mean": {
        "file": "cl.nc",
        "source": "cl",
        "method": "mean",
        "units": "1",
        "description": "Mean lake cover within 1.5 degree radius"
    },

    "dl_mean": {
        "file": "dl.nc",
        "source": "dl",
        "method": "mean",
        "units": "m",
        "description": "Mean lake total depth within 1.5 degree radius"
    },

    "cvh_mean": {
        "file": "cvh.nc",
        "source": "cvh",
        "method": "mean",
        "units": "1",
        "description": "Mean high vegetation cover within 1.5 degree radius"
    },

    "cvl_mean": {
        "file": "cvl.nc",
        "source": "cvl",
        "method": "mean",
        "units": "1",
        "description": "Mean low vegetation cover within 1.5 degree radius"
    },

    "tvh_mode": {
        "file": "tvh.nc",
        "source": "tvh",
        "method": "mode",
        "units": "1",
        "description": "Mode of high vegetation type within 1.5 degree radius"
    },

    "tvl_mode": {
        "file": "tvl.nc",
        "source": "tvl",
        "method": "mode",
        "units": "1",
        "description": "Mode of low vegetation type within 1.5 degree radius"
    },

    "slt_mode": {
        "file": "slt.nc",
        "source": "slt",
        "method": "mode",
        "units": "1",
        "description": "Mode of soil type within 1.5 degree radius"
    },
})

# ============================================================
# 1. HELPER FUNCTIONS
# ============================================================

def find_coordinate(ds, candidates):

    for name in candidates:
        if name in ds.coords:
            return name

        if name in ds.variables:
            return name

    raise ValueError(
        f"Cannot identify coordinate from {candidates}. "
        f"Available coordinates: {list(ds.coords)}"
    )


def find_data_variable(ds, preferred=None):

    if preferred is not None:

        if preferred not in ds.data_vars:
            raise KeyError(
                f"Variable '{preferred}' not found. "
                f"Available: {list(ds.data_vars)}"
            )

        return preferred

    candidates = []

    for name, da in ds.data_vars.items():

        if LAT_NAME in da.dims and LON_NAME in da.dims:
            candidates.append(name)

    if len(candidates) == 1:
        return candidates[0]

    if len(candidates) == 0:
        raise ValueError(
            "No data variable found with latitude and longitude dimensions."
        )

    raise ValueError(
        f"Multiple data variables found: {candidates}. "
        "Set SOURCE_VARIABLES explicitly."
    )


def select_year(da, ds, year=None):

    extra_dims = [
        dim for dim in da.dims
        if dim not in (LAT_NAME, LON_NAME)
    ]

    for dim in extra_dims:

        if da.sizes[dim] == 1:
            da = da.isel({dim: 0})

        else:
            raise ValueError(
                f"Unexpected dimension '{dim}' in {da.name}. "
                "Expected only latitude and longitude dimensions."
            )

    return da.squeeze(drop=True)


def calculate_mode(values):

    values = np.asarray(values).ravel()

    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan

    unique_values, counts = np.unique(
        values,
        return_counts=True
    )

    # In case of ties, np.unique returns the smallest category first.
    return unique_values[np.argmax(counts)]


def calculate_statistic(values, method):

    values = np.asarray(values).ravel()

    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan

    if method == "mean":
        return float(np.mean(values))

    elif method == "mode":
        return float(calculate_mode(values))

    raise ValueError(f"Unknown aggregation method: {method}")


# ============================================================
# 2. EXTRACT 1.5 DEGREE NEIGHBOURHOOD
# ============================================================

def extract_neighbourhood(
    da,
    tc_lat,
    tc_lon,
    method,
    year=None
):

    if da is None:
        return np.nan

    da = select_year(
        da,
        current_ds,
        year
    )

    if da is None:
        return np.nan

    # Check spatial dimensions
    if set(da.dims) != {LAT_NAME, LON_NAME}:
        raise ValueError(
            f"Unexpected dimensions for {da.name}: {da.dims}"
        )

    lat_values = current_ds[LAT_NAME].values
    lon_values = current_ds[LON_NAME].values

    if lat_values.ndim != 1 or lon_values.ndim != 1:
        raise ValueError(
            "This script requires one-dimensional latitude "
            "and longitude coordinates."
        )

    # Select local bounding box
    lat_indices = np.where(
        np.abs(lat_values - tc_lat) <= RADIUS_DEG
    )[0]

    lon_difference = (
        (lon_values - tc_lon + 180) % 360
    ) - 180

    lon_indices = np.where(
        np.abs(lon_difference) <= RADIUS_DEG
    )[0]

    if len(lat_indices) == 0 or len(lon_indices) == 0:
        return np.nan

    # Read local data
    local = da.isel({
        LAT_NAME: lat_indices,
        LON_NAME: lon_indices
    }).values

    local_lat = lat_values[lat_indices]
    local_lon = lon_values[lon_indices]

    lon_grid, lat_grid = np.meshgrid(
        local_lon,
        local_lat
    )

    # Calculate great-circle distance
    lat1 = np.radians(tc_lat)
    lat2 = np.radians(lat_grid)

    dlat = lat2 - lat1

    dlon = np.radians(
        (lon_grid - tc_lon + 180) % 360 - 180
    )

    a = (
        np.sin(dlat / 2)**2
        + np.cos(lat1) * np.cos(lat2)
        * np.sin(dlon / 2)**2
    )

    a = np.clip(a, 0, 1)

    angular_distance = 2 * np.arcsin(np.sqrt(a))

    inside_radius = (
        angular_distance <= np.radians(RADIUS_DEG)
    )

    values = np.asarray(local, dtype=np.float64)

    selected = values[inside_radius]

    # Exclude ocean depths for topographic elevation
    if is_topography and TH_LAND_ONLY:
        selected = selected[selected > 0]

    # Convert geopotential to elevation in metres
    if is_topography and GEO_IS_GEOPOTENTIAL:
        selected = selected / GRAVITY

    return calculate_statistic(selected, method)

# ============================================================
# 3. READ IBTRACS DATA
# ============================================================

print("Reading IBTrACS dataset...")

with xr.open_dataset(
    TC_FILE,
    engine="netcdf4"
) as tc_ds:

    time = tc_ds["time"].values
    lat = tc_ds["lat"].values
    lon = tc_ds["lon"].values

    tc_dims = tc_ds["time"].dims
    original_shape = time.shape

    if tc_dims != ("storm", "date_time"):
        print("TC dimensions:", tc_dims)

    valid_tc = (
        ~np.isnat(time)
        & np.isfinite(lat)
        & np.isfinite(lon)
    )

    storm_idx, date_idx = np.where(valid_tc)

    n_valid = len(storm_idx)

    print("TC dimensions:", original_shape)
    print("Valid TC observations:", n_valid)
    print("Invalid TC observations:", valid_tc.size - n_valid)

    # Copy TC information before closing file
    tc_lat = lat[storm_idx, date_idx]
    tc_lon = lon[storm_idx, date_idx]

    tc_year = np.array([
        pd.Timestamp(t).year
        for t in time[storm_idx, date_idx]
    ])

# ============================================================
# 4. PROCESS EACH LAND-SURFACE VARIABLE
# ============================================================

results = {}

for output_name, config in VARIABLE_CONFIG.items():

    print("\n" + "=" * 60)
    print("Processing:", output_name)
    print("Input file:", config["file"])
    print("Aggregation:", config["method"])

    input_file = LAND_DATA_DIR / config["file"]

    if not input_file.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_file}"
        )

    source_name = SOURCE_VARIABLES[config["source"]]

    # Allocate output array
    mapped = np.full(
        original_shape,
        np.nan,
        dtype=np.float32
    )

    is_topography = output_name == "th_mean"

    print("Opening source dataset...")

    with xr.open_dataset(
        input_file,
        engine="netcdf4"
    ) as source_ds:

        # Set coordinate names for current dataset
        LAT_NAME = find_coordinate(
            source_ds,
            ["latitude", "lat", "y"]
        )

        LON_NAME = find_coordinate(
            source_ds,
            ["longitude", "lon", "x"]
        )

        var_name = find_data_variable(
            source_ds,
            source_name
        )

        da = source_ds[var_name]

        print("Source variable:", var_name)
        print("Dimensions:", da.dims)
        print("Shape:", da.shape)
        print("Latitude:", LAT_NAME)
        print("Longitude:", LON_NAME)

        # Make current dataset accessible to extraction function
        current_ds = source_ds

        # Process each TC position
        for i in range(n_valid):

            value = extract_neighbourhood(
                da=da,
                tc_lat=tc_lat[i],
                tc_lon=tc_lon[i],
                method=config["method"],
                year=tc_year[i]
            )

            mapped[
                storm_idx[i],
                date_idx[i]
            ] = value

            if (i + 1) % 100 == 0 or i + 1 == n_valid:
                print(
                    f"\rProcessed {i + 1}/{n_valid} TC observations",
                    end="",
                    flush=True
                )

        print()

    results[output_name] = mapped

    successful = np.sum(
        valid_tc & np.isfinite(mapped)
    )

    print("Successfully mapped:", successful)
    print(
        "Missing:",
        np.sum(valid_tc & ~np.isfinite(mapped))
    )

# ============================================================
# 5. APPEND VARIABLES TO IBTRACS
# ============================================================

print("\n" + "=" * 60)
print("Writing land-surface variables to IBTRACS...")

with netCDF4.Dataset(
    TC_FILE,
    mode="a"
) as nc:

    for output_name, config in VARIABLE_CONFIG.items():

        data = results[output_name]

        if output_name in nc.variables:

            nc_var = nc.variables[output_name]

            if nc_var.dimensions != tc_dims:
                raise ValueError(
                    f"Existing variable {output_name} has dimensions "
                    f"{nc_var.dimensions}, expected {tc_dims}. "
                    "Use a new output variable name or rebuild the file."
                )

            print("Updating existing variable:", output_name)

        else:

            nc_var = nc.createVariable(
                output_name,
                "f4",
                tc_dims,
                zlib=True,
                complevel=1,
                shuffle=True
            )

            print("Creating variable:", output_name)

        nc_var[:] = data

        nc_var.units = config["units"]
        nc_var.long_name = config["description"]
        nc_var.aggregation_radius_degrees = RADIUS_DEG
        nc_var.aggregation_method = config["method"]


    nc.sync()

print("\n==============================================")
print("LAND-SURFACE MAPPING COMPLETED")
print("==============================================")
print("Output file:", TC_FILE)

for name, data in results.items():

    mapped_count = np.sum(
        valid_tc & np.isfinite(data)
    )

    print(
        f"{name:15s}: "
        f"{mapped_count}/{n_valid} mapped"
    )

print("==============================================")


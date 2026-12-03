"""
Annual spatial TC intensity-distribution training with CNN-xLSTM.

Task:
    12 monthly ERA5 maps from year y
        -> annual TC count and mean intensity maps for the same year y.

Expected project layout:
    .data/
      v04r01/
        IBTrACS.WP.3h.annual.1d_grid.19801984.nc
      ERA5_TC/
        pressure_levels/
          19801984/
            ERA5_19801984_temperature.nc
            ERA5_19801984_humidity.nc
            ERA5_19801984_vorticity.nc
            ERA5_19801984_mste.nc
            ERA5_19801984_vws.nc
        land_invariants/
          geo.nc, lsm.nc, cl.nc, dl.nc, cvh.nc, cvl.nc

Important:
- ERA5 pressure-level files are separate files, each covering the 1980-1984 block.
- No U-wind or V-wind component files are expected. VWS is loaded directly
  from ERA5_19801984_vws.nc.
- MSTE is loaded directly from ERA5_19801984_mste.nc.
- Static fields are loaded only from land_invariants.
- This is same-year annual spatial prediction/reconstruction, not year-ahead
  forecasting.
"""

from pathlib import Path
import json
import random
import warnings

import numpy as np
import pandas as pd
import xarray as xr

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# Support either module name used in the project.
try:
    from model.xlstm_model import PhysicsInformedCNNxLSTM
except ImportError:
    from model.xlstm_model_f import PhysicsInformedCNNxLSTM


# =============================================================================
# 1. CONFIGURATION
# =============================================================================

PROJECT_DIR = Path(".")
OUTPUT_DIR = PROJECT_DIR / "training_output_annual"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_FILE = (
    PROJECT_DIR / ".data" / "v04r01"
    / "IBTrACS.WP.3h.annual.1d_grid.19801984.nc"
)

ERA5_PRESSURE_ROOT = PROJECT_DIR / ".data" / "ERA5_TC" / "pressure_levels"
ERA5_LAND_ROOT = PROJECT_DIR / ".data" / "ERA5_TC" / "land_invariants"

# Current annual target file contains 1980-1984.
ALL_YEARS = [1980, 1981, 1982, 1983, 1984]
FIT_YEARS = [1980, 1981, 1982]
VALIDATION_YEARS = [1983]
TEST_YEARS = [1984]

# For a longer dataset, use a chronological split, e.g.:
# FIT_YEARS = list(range(1980, 2013))
# VALIDATION_YEARS = list(range(2013, 2018))
# TEST_YEARS = list(range(2018, 2025))

TARGET_COUNT_VARIABLE = "tc_count"
TARGET_INTENSITY_VARIABLE = "wind_mean"
TARGET_WIND_UNIT = "m/s"

EXPECTED_LATITUDE = 50
EXPECTED_LONGITUDE = 80

# The names below refer to filename tokens and data variable candidates.
# "pressure_levels" is None for MSTE and VWS because these are loaded as
# already-derived fields rather than recalculated from U/V components.
ERA5_VARIABLES = {
    "temperature": {
        "filename_tokens": ["temperature"],
        "variable_names": ["t", "temperature"],
        "pressure_levels": [850, 500, 250],
        "pressure_dim_candidates": ["pressure_level", "level"],
    },
    "humidity": {
        "filename_tokens": ["humidity"],
        "variable_names": ["q", "specific_humidity", "humidity"],
        "pressure_levels": [925, 850, 500, 250],
        "pressure_dim_candidates": ["pressure_level", "level"],
    },
    "vorticity": {
        "filename_tokens": ["vorticity"],
        "variable_names": ["vo", "vorticity"],
        "pressure_levels": [850],
        "pressure_dim_candidates": ["pressure_level", "level"],
    },
    "mste": {
        "filename_tokens": ["mste"],
        "variable_names": ["mste", "era5_mste", "moist_static_energy"],
        "pressure_levels": None,
        "pressure_dim_candidates": ["pressure_level", "level"],
    },
    "vws": {
        "filename_tokens": ["vws"],
        "variable_names": ["vws", "era5_vws", "vertical_wind_shear"],
        "pressure_levels": None,
        "pressure_dim_candidates": ["pressure_level", "level"],
    },
}

# Six static land-invariant features. lcc is intentionally excluded.
STATIC_VARIABLES = {
    "terrain_height": {
        "filename": "geo.nc",
        "variable_names": ["z", "geo", "geopotential"],
        "convert_geopotential_to_height": True,
    },
    "land_sea_mask": {
        "filename": "lsm.nc",
        "variable_names": ["lsm"],
        "convert_geopotential_to_height": False,
    },
    "lake_cover": {
        "filename": "cl.nc",
        "variable_names": ["cl"],
        "convert_geopotential_to_height": False,
    },
    "distance_to_lake": {
        "filename": "dl.nc",
        "variable_names": ["dl"],
        "convert_geopotential_to_height": False,
    },
    "high_vegetation_cover": {
        "filename": "cvh.nc",
        "variable_names": ["cvh"],
        "convert_geopotential_to_height": False,
    },
    "low_vegetation_cover": {
        "filename": "cvl.nc",
        "variable_names": ["cvl"],
        "convert_geopotential_to_height": False,
    },
}

# Model configuration. These must match the model implementation.
EMBEDDING_DIM = 64
NUM_BLOCKS = 2
NUM_HEADS = 4
SEQUENCE_LENGTH = 12

# Training configuration.
BATCH_SIZE = 2
EPOCHS = 100
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-5
GRAD_CLIP = 1.0
PATIENCE = 15

COUNT_LOSS_WEIGHT = 1.0
INTENSITY_LOSS_WEIGHT = 1.0
LAND_MASK_THRESHOLD = 0.5

SEED = 42
CHECKPOINT_FILE = OUTPUT_DIR / "best_annual_tc_distribution.pt"


# =============================================================================
# 2. REPRODUCIBILITY AND DEVICE
# =============================================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 76)
print("Annual TC intensity-distribution training: CNN-xLSTM")
print("=" * 76)
print("Device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("Target file:", TARGET_FILE.resolve())
print("ERA5 pressure root:", ERA5_PRESSURE_ROOT.resolve())
print("ERA5 land-invariant root:", ERA5_LAND_ROOT.resolve())

for required_path in [TARGET_FILE, ERA5_PRESSURE_ROOT, ERA5_LAND_ROOT]:
    if not required_path.exists():
        raise FileNotFoundError(f"Required path does not exist: {required_path.resolve()}")


# =============================================================================
# 3. GENERAL HELPERS
# =============================================================================

def find_coordinate_name(ds, candidates):
    for name in candidates:
        if name in ds.coords or name in ds.dims:
            return name
    return None


def find_data_variable(ds, candidates):
    for name in candidates:
        if name in ds.data_vars:
            return name

    # Some derived files contain a single data variable with a different name.
    if len(ds.data_vars) == 1:
        return next(iter(ds.data_vars))

    return None


def get_time_dimension(ds):
    return find_coordinate_name(ds, ["valid_time", "time", "date"])


def get_lat_lon_names(ds):
    lat_name = find_coordinate_name(ds, ["latitude", "lat"])
    lon_name = find_coordinate_name(ds, ["longitude", "lon"])

    if lat_name is None or lon_name is None:
        raise ValueError(
            "Could not identify latitude/longitude coordinates. "
            f"Coordinates: {list(ds.coords)}; dimensions: {dict(ds.sizes)}"
        )

    return lat_name, lon_name


def standardize_spatial_names(da):
    rename = {}
    lat_name = find_coordinate_name(da.to_dataset(name="_tmp"), ["latitude", "lat"])
    lon_name = find_coordinate_name(da.to_dataset(name="_tmp"), ["longitude", "lon"])

    if lat_name is not None and lat_name != "latitude":
        rename[lat_name] = "latitude"
    if lon_name is not None and lon_name != "longitude":
        rename[lon_name] = "longitude"

    if rename:
        da = da.rename(rename)

    return da


def align_to_target_grid(da, target_lat, target_lon, description):
    """
    Reorder/select source coordinates to match the annual target grid.
    Coordinates must represent the same 1-degree grid; no interpolation is
    performed here because the ERA5 files are expected to have been regridded.
    """
    da = standardize_spatial_names(da)

    if "latitude" not in da.dims or "longitude" not in da.dims:
        raise ValueError(
            f"{description}: expected latitude/longitude dimensions; got {da.dims}"
        )

    source_lat = np.asarray(da["latitude"].values, dtype=float)
    source_lon = np.asarray(da["longitude"].values, dtype=float)
    target_lat = np.asarray(target_lat, dtype=float)
    target_lon = np.asarray(target_lon, dtype=float)

    if len(source_lat) != len(target_lat) or len(source_lon) != len(target_lon):
        raise ValueError(
            f"{description}: spatial coordinate lengths do not match target. "
            f"Source=({len(source_lat)}, {len(source_lon)}), "
            f"target=({len(target_lat)}, {len(target_lon)})."
        )

    # Nearest-coordinate selection allows tiny floating-point coordinate
    # representation differences but not a different grid.
    try:
        da = da.sel(
            latitude=xr.DataArray(target_lat, dims="latitude"),
            longitude=xr.DataArray(target_lon, dims="longitude"),
            method="nearest",
            tolerance=0.05,
        )
    except Exception as exc:
        raise ValueError(
            f"{description}: could not align ERA5 coordinates to target grid. "
            "Check that both files use the same 1-degree grid."
        ) from exc

    da = da.assign_coords(latitude=target_lat, longitude=target_lon)
    return da.transpose(..., "latitude", "longitude")


def pressure_level_dimension(da, candidates):
    for candidate in candidates:
        if candidate in da.dims:
            return candidate
    return None


def extract_pressure_level(da, pressure_dim, level):
    available = np.asarray(da[pressure_dim].values, dtype=float)
    selected = available[np.argmin(np.abs(available - level))]

    if abs(selected - level) > 1.0:
        raise ValueError(
            f"Requested {level} hPa, but available levels are {available.tolist()}."
        )

    return da.sel({pressure_dim: selected})


def monthly_mean_for_year(da, year, time_dim):
    da = da.sel(
        {time_dim: slice(f"{year}-01-01", f"{year}-12-31T23:59:59")}
    )

    if da.sizes.get(time_dim, 0) == 0:
        raise ValueError(f"No ERA5 records found for year {year}.")

    monthly = da.resample({time_dim: "MS"}).mean(skipna=True)
    monthly = monthly.where(monthly[time_dim].dt.year == year, drop=True)

    if monthly.sizes.get(time_dim, 0) != 12:
        found = monthly[time_dim].values
        raise ValueError(
            f"Expected 12 monthly means for {year}, found "
            f"{len(found)}: {found}"
        )

    return monthly


def block_name_for_year(year):
    block_start = (int(year) // 5) * 5
    block_end = block_start + 4
    return f"{block_start}{block_end}"


def is_backup_path(path):
    return any(
        part.lower().endswith("_bk")
        or "backup" in part.lower()
        for part in path.parts
    )


# =============================================================================
# 4. FILE LOOKUP
# =============================================================================

def find_era5_file(year, tokens):
    """
    Find the ERA5 file in the five-year folder, e.g.:
        pressure_levels/19801984/ERA5_19801984_temperature.nc

    Backup folders such as 19801984_bk are excluded. The exact five-year
    directory is searched first, avoiding the duplicate-file warning seen
    when the backup directory was also searched.
    """
    block_string = block_name_for_year(year)
    preferred_dir = ERA5_PRESSURE_ROOT / block_string
    tokens = [token.lower() for token in tokens]

    def is_match(path):
        filename = path.name.lower()
        return (
            path.suffix.lower() == ".nc"
            and block_string in filename
            and any(token in filename for token in tokens)
            and not is_backup_path(path)
        )

    if preferred_dir.exists():
        matches = [p for p in preferred_dir.glob("*.nc") if is_match(p)]
    else:
        matches = []

    if not matches:
        matches = [
            p for p in ERA5_PRESSURE_ROOT.rglob("*.nc")
            if is_match(p)
        ]

    if len(matches) == 0:
        raise FileNotFoundError(
            f"Could not find ERA5 file for year {year}.\n"
            f"Expected five-year block: {block_string}\n"
            f"Filename tokens: {tokens}\n"
            f"Search root: {ERA5_PRESSURE_ROOT.resolve()}"
        )

    if len(matches) > 1:
        matches.sort(key=lambda p: (len(p.parts), len(str(p))))
        raise RuntimeError(
            f"More than one non-backup ERA5 file matches {tokens} "
            f"for {year}:\n" + "\n".join(str(p) for p in matches)
        )

    return matches[0]


def find_static_file(filename):
    """
    Find an exact static filename only under land_invariants.

    If duplicate copies exist, prefer a copy already in the root directory.
    Otherwise inspect dimensions and coordinate/data equality. If two
    different 50x80 copies remain, stop rather than silently selecting one.
    """
    direct = ERA5_LAND_ROOT / filename
    if direct.exists():
        return direct

    candidates = [
        p for p in ERA5_LAND_ROOT.rglob(filename)
        if p.is_file() and not is_backup_path(p)
    ]

    if not candidates:
        raise FileNotFoundError(
            f"Could not find {filename} under {ERA5_LAND_ROOT.resolve()}."
        )

    if len(candidates) == 1:
        return candidates[0]

    valid = []
    for path in candidates:
        try:
            with xr.open_dataset(path) as ds:
                var = find_data_variable(ds, [Path(filename).stem])
                if var is None:
                    continue
                da = ds[var]
                for dim in list(da.dims):
                    if dim not in ("latitude", "longitude", "lat", "lon"):
                        da = da.isel({dim: 0})
                da = standardize_spatial_names(da)
                if da.sizes.get("latitude") == EXPECTED_LATITUDE and \
                   da.sizes.get("longitude") == EXPECTED_LONGITUDE:
                    valid.append(path)
        except Exception:
            continue

    if len(valid) == 1:
        return valid[0]

    if len(valid) > 1:
        # If duplicates contain exactly the same data and coordinates,
        # either copy is equivalent; choose a deterministic path.
        first = valid[0]
        identical = True
        with xr.open_dataset(first) as ds0:
            var0 = find_data_variable(ds0, [Path(filename).stem])
            da0 = ds0[var0]
            for dim in list(da0.dims):
                if dim not in ("latitude", "longitude", "lat", "lon"):
                    da0 = da0.isel({dim: 0})
            da0 = standardize_spatial_names(da0).load()

        for other in valid[1:]:
            with xr.open_dataset(other) as ds1:
                var1 = find_data_variable(ds1, [Path(filename).stem])
                da1 = ds1[var1]
                for dim in list(da1.dims):
                    if dim not in ("latitude", "longitude", "lat", "lon"):
                        da1 = da1.isel({dim: 0})
                da1 = standardize_spatial_names(da1).load()

            if (
                not np.array_equal(da0["latitude"].values, da1["latitude"].values)
                or not np.array_equal(da0["longitude"].values, da1["longitude"].values)
                or not np.allclose(
                    da0.values, da1.values, equal_nan=True, rtol=1e-6, atol=1e-7
                )
            ):
                identical = False
                break

        if identical:
            return sorted(valid, key=lambda p: str(p))[0]

        raise RuntimeError(
            f"Multiple different 50x80 copies of {filename} were found. "
            "Please identify the intended regridded file:\n"
            + "\n".join(str(p) for p in valid)
        )

    raise RuntimeError(
        f"Found copies of {filename}, but none has the expected "
        f"{EXPECTED_LATITUDE}x{EXPECTED_LONGITUDE} grid:\n"
        + "\n".join(str(p) for p in candidates)
    )


# =============================================================================
# 5. LOAD ERA5 DYNAMIC VARIABLES
# =============================================================================

def load_era5_variable_for_year(year, variable_key, specification,
                                target_lat, target_lon):
    """
    Return (12, latitude, longitude, channels) for one variable.

    Pressure-level variables produce one channel per requested pressure level.
    MSTE and VWS are loaded as single derived channels.
    """
    path = find_era5_file(year, specification["filename_tokens"])
    print(f"  Loading {variable_key}: {path}")

    with xr.open_dataset(path) as ds:
        time_dim = get_time_dimension(ds)
        if time_dim is None:
            raise ValueError(
                f"No time dimension in {path.name}. Dimensions: {dict(ds.sizes)}"
            )

        variable_name = find_data_variable(ds, specification["variable_names"])
        if variable_name is None:
            raise KeyError(
                f"Could not identify data variable in {path.name}. "
                f"Candidates={specification['variable_names']}; "
                f"available={list(ds.data_vars)}"
            )

        da = ds[variable_name]
        levels = specification["pressure_levels"]
        pressure_dim = pressure_level_dimension(
            da, specification["pressure_dim_candidates"]
        )

        channel_arrays = []

        if levels is not None:
            if pressure_dim is None:
                if len(levels) != 1:
                    raise ValueError(
                        f"{variable_key} requires pressure levels {levels}, "
                        f"but no pressure dimension was found in {da.dims}."
                    )
                selected_arrays = [(levels[0], da)]
            else:
                selected_arrays = [
                    (level, extract_pressure_level(da, pressure_dim, level))
                    for level in levels
                ]
        else:
            # Derived MSTE/VWS should normally have no pressure dimension.
            # If one is present, only a singleton level can be safely removed.
            if pressure_dim is not None:
                if da.sizes[pressure_dim] != 1:
                    raise ValueError(
                        f"{variable_key} is configured as a single derived "
                        f"field, but {path.name} has {pressure_dim} size "
                        f"{da.sizes[pressure_dim]}. Inspect this file's levels."
                    )
                da = da.isel({pressure_dim: 0})
            selected_arrays = [("surface", da)]

        for level_label, level_da in selected_arrays:
            # Remove only singleton dimensions other than time and space.
            for dim in list(level_da.dims):
                if dim not in (
                    time_dim, "latitude", "longitude", "lat", "lon"
                ):
                    if level_da.sizes[dim] == 1:
                        level_da = level_da.isel({dim: 0})
                    else:
                        raise ValueError(
                            f"Unexpected dimension {dim}={level_da.sizes[dim]} "
                            f"in {variable_key} ({path.name})."
                        )

            monthly = monthly_mean_for_year(level_da, year, time_dim)
            monthly = monthly.rename({time_dim: "month"})
            monthly = align_to_target_grid(
                monthly, target_lat, target_lon,
                f"{variable_key} ({path.name})"
            )

            values = monthly.transpose(
                "month", "latitude", "longitude"
            ).values.astype(np.float32)

            channel_arrays.append(values)

    # (12, latitude, longitude, channels)
    return np.stack(channel_arrays, axis=-1)


def build_monthly_era5_input(year, target_lat, target_lon):
    print(f"\nLoading monthly ERA5 input for {year}...")

    feature_arrays = []
    feature_names = []

    for variable_key, specification in ERA5_VARIABLES.items():
        values = load_era5_variable_for_year(
            year, variable_key, specification, target_lat, target_lon
        )

        if values.shape[:3] != (
            12, EXPECTED_LATITUDE, EXPECTED_LONGITUDE
        ):
            raise ValueError(
                f"{variable_key} has shape {values.shape}; expected first "
                f"three dimensions (12, {EXPECTED_LATITUDE}, {EXPECTED_LONGITUDE})."
            )

        levels = specification["pressure_levels"]
        if levels is None:
            labels = ["derived"]
        else:
            labels = [f"{level}hPa" for level in levels]

        for channel_index, label in enumerate(labels):
            feature_arrays.append(values[..., channel_index])
            feature_names.append(f"{variable_key}_{label}")

    X = np.stack(feature_arrays, axis=-1).astype(np.float32)

    print("  Monthly ERA5 input shape:", X.shape)
    print("  Dynamic features:", feature_names)

    return X, feature_names


# =============================================================================
# 6. LOAD STATIC PHYSICS MAPS
# =============================================================================

def load_static_variable(name, specification, target_lat, target_lon):
    filename = specification["filename"]
    path = find_static_file(filename)
    print(f"  Loading static {name}: {path}")

    with xr.open_dataset(path) as ds:
        variable_name = find_data_variable(ds, specification["variable_names"])
        if variable_name is None:
            raise KeyError(
                f"Could not identify {name} in {path}. "
                f"Candidates={specification['variable_names']}; "
                f"available={list(ds.data_vars)}"
            )

        da = ds[variable_name]
        units = str(da.attrs.get("units", "")).lower()

        # These are static maps. Remove time/other non-spatial dimensions.
        for dim in list(da.dims):
            if dim not in ("latitude", "longitude", "lat", "lon"):
                da = da.isel({dim: 0})

        da = align_to_target_grid(
            da, target_lat, target_lon, f"{name} ({path.name})"
        )
        values = da.transpose("latitude", "longitude").values.astype(np.float32)

    if specification.get("convert_geopotential_to_height", False):
        geopotential_units = (
            "m**2" in units or "m2" in units or "m^2" in units
            or "s-2" in units or "s**-2" in units
        )
        if geopotential_units:
            values = values / 9.80665
            print("    Converted geopotential to geopotential height (m).")
        elif units in ("m", "metre", "meter", "metres", "meters"):
            print("    Terrain field already appears to be in metres.")
        else:
            warnings.warn(
                f"Could not confidently identify units '{units}' for {filename}. "
                "No geopotential conversion was applied."
            )

    if values.shape != (EXPECTED_LATITUDE, EXPECTED_LONGITUDE):
        raise ValueError(
            f"{name} has shape {values.shape}; expected "
            f"{(EXPECTED_LATITUDE, EXPECTED_LONGITUDE)}."
        )

    return values


def load_all_static_physics(target_lat, target_lon):
    print("\nLoading static physics maps...")

    arrays = []
    names = []

    for name, specification in STATIC_VARIABLES.items():
        arrays.append(
            load_static_variable(
                name, specification, target_lat, target_lon
            )
        )
        names.append(name)

    physics = np.stack(arrays, axis=0).astype(np.float32)

    if physics.shape[0] != 6:
        raise ValueError(
            f"Expected exactly 6 static physics features, got {physics.shape[0]}."
        )

    print("Static physics shape:", physics.shape)
    print("Static physics features:", names)
    return physics, names


# =============================================================================
# 7. LOAD ANNUAL IBTRACS TARGETS
# =============================================================================

def load_annual_targets():
    print("\nLoading annual IBTrACS targets...")

    with xr.open_dataset(TARGET_FILE) as ds:
        print(ds)

        year_dim = find_coordinate_name(ds, ["year", "season"])
        lat_dim = find_coordinate_name(ds, ["latitude", "lat"])
        lon_dim = find_coordinate_name(ds, ["longitude", "lon"])

        if year_dim is None or lat_dim is None or lon_dim is None:
            raise ValueError(
                "Could not identify year/latitude/longitude coordinates. "
                f"Dimensions: {dict(ds.sizes)}"
            )

        for variable in [TARGET_COUNT_VARIABLE, TARGET_INTENSITY_VARIABLE]:
            if variable not in ds:
                raise KeyError(
                    f"Target variable '{variable}' not found. "
                    f"Available variables: {list(ds.data_vars)}"
                )

        count_da = ds[TARGET_COUNT_VARIABLE].transpose(
            year_dim, lat_dim, lon_dim
        )
        intensity_da = ds[TARGET_INTENSITY_VARIABLE].transpose(
            year_dim, lat_dim, lon_dim
        )

        years = np.asarray(ds[year_dim].values).astype(int)
        latitude = np.asarray(ds[lat_dim].values, dtype=float)
        longitude = np.asarray(ds[lon_dim].values, dtype=float)

        counts = count_da.values.astype(np.float32)
        intensity = intensity_da.values.astype(np.float32)

        target_units = intensity_da.attrs.get(
            "units", ds.attrs.get("wind_units", "not specified")
        )

    normalized_units = str(target_units).strip().lower().replace(" ", "")
    accepted_units = {
        "not specified", "m/s", "ms-1", "ms**-1", "ms^-1",
        "m.s-1", "m.s**-1"
    }
    if normalized_units not in accepted_units:
        raise ValueError(
            f"Target wind units are '{target_units}', but the training script "
            "expects m/s. Convert wind_mean to m/s before training."
        )

    if counts.shape[1:] != (EXPECTED_LATITUDE, EXPECTED_LONGITUDE):
        raise ValueError(
            f"Target spatial shape {counts.shape[1:]} does not match "
            f"{(EXPECTED_LATITUDE, EXPECTED_LONGITUDE)}."
        )

    if len(latitude) != EXPECTED_LATITUDE or len(longitude) != EXPECTED_LONGITUDE:
        raise ValueError("Target latitude/longitude coordinate lengths are incorrect.")

    print("Target years:", years.tolist())
    print("Target count shape:", counts.shape)
    print("Target intensity shape:", intensity.shape)
    print("Target wind units:", target_units)

    return years, latitude, longitude, counts, intensity


# =============================================================================
# 8. LOAD YEARS AND MATCH ERA5 INPUTS TO ANNUAL TARGETS
# =============================================================================

years_in_file, target_lat, target_lon, target_counts, target_wind = (
    load_annual_targets()
)

available_years = set(years_in_file.tolist())
requested_years = sorted(
    set(FIT_YEARS + VALIDATION_YEARS + TEST_YEARS)
)

missing_years = [year for year in requested_years if year not in available_years]
if missing_years:
    raise ValueError(f"Requested years missing from target file: {missing_years}")

if not FIT_YEARS or not VALIDATION_YEARS or not TEST_YEARS:
    raise ValueError("Fit, validation, and test year lists must all be non-empty.")

for a_name, a in [
    ("fit", FIT_YEARS),
    ("validation", VALIDATION_YEARS),
    ("test", TEST_YEARS),
]:
    if len(a) != len(set(a)):
        raise ValueError(f"Duplicate years in {a_name} split.")

if set(FIT_YEARS) & set(VALIDATION_YEARS):
    raise ValueError("Fit and validation years overlap.")
if set(FIT_YEARS) & set(TEST_YEARS):
    raise ValueError("Fit and test years overlap.")
if set(VALIDATION_YEARS) & set(TEST_YEARS):
    raise ValueError("Validation and test years overlap.")

print("\nRequested year split:")
print("  Fit:", FIT_YEARS)
print("  Validation:", VALIDATION_YEARS)
print("  Test:", TEST_YEARS)

static_physics_raw, physics_feature_names = load_all_static_physics(
    target_lat, target_lon
)

land_mask_raw = static_physics_raw[
    list(STATIC_VARIABLES.keys()).index("land_sea_mask")
]
land_mask = (
    np.isfinite(land_mask_raw)
    & (land_mask_raw >= LAND_MASK_THRESHOLD)
).astype(np.float32)

if land_mask.sum() == 0:
    raise ValueError("The land-sea mask contains no land cells.")

print(
    f"\nLand grid cells: {int(land_mask.sum())} / {land_mask.size}"
)

X_by_year = {}
Y_count_by_year = {}
Y_wind_by_year = {}
feature_names = None

for year in requested_years:
    X_year, current_feature_names = build_monthly_era5_input(
        year, target_lat, target_lon
    )

    if feature_names is None:
        feature_names = current_feature_names
    elif current_feature_names != feature_names:
        raise RuntimeError("ERA5 feature ordering changed between years.")

    year_index = int(np.where(years_in_file == year)[0][0])
    X_by_year[year] = X_year
    Y_count_by_year[year] = target_counts[year_index]
    Y_wind_by_year[year] = target_wind[year_index]

    print(
        f"Year {year}: ERA5={X_year.shape}, "
        f"TC count={Y_count_by_year[year].shape}, "
        f"TC intensity={Y_wind_by_year[year].shape}"
    )


# =============================================================================
# 9. TARGET VALIDATION
# =============================================================================

print("\nChecking annual target distributions...")

for year in requested_years:
    count = Y_count_by_year[year]
    wind = Y_wind_by_year[year]

    if not np.isfinite(count).all():
        raise ValueError(
            f"{year}: tc_count contains NaN/Inf. Empty grid cells should "
            "have tc_count=0, not NaN."
        )

    if (count < 0).any():
        raise ValueError(f"{year}: negative TC counts found.")

    occupied_cells = (
        (count > 0)
        & np.isfinite(wind)
        & land_mask.astype(bool)
    )

    if np.any((count > 0) & ~np.isfinite(wind)):
        raise ValueError(
            f"{year}: some cells have tc_count > 0 but missing wind_mean."
        )

    if np.any(np.isfinite(wind) & (wind < 0)):
        raise ValueError(f"{year}: negative wind intensities found.")

    print(
        f"{year}: total cell-storm counts={int(np.nansum(count))}; "
        f"occupied land cells={int(occupied_cells.sum())}; "
        f"valid wind cells={int(occupied_cells.sum())}"
    )


# =============================================================================
# 10. NORMALIZATION (FIT YEARS ONLY FOR DYNAMIC FEATURES)
# =============================================================================

def finite_median(values, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        result = np.nanmedian(values, axis=axis)
    return np.where(np.isfinite(result), result, 0.0)


def safe_std(values, axis=None):
    result = np.nanstd(values, axis=axis)
    return np.where(np.isfinite(result) & (result > 1e-8), result, 1.0)


X_fit_stack = np.stack([X_by_year[year] for year in FIT_YEARS], axis=0)

# (fit_years, 12, latitude, longitude, dynamic_features)
X_median = finite_median(X_fit_stack, axis=(0, 1, 2, 3))
X_filled = np.where(
    np.isfinite(X_fit_stack),
    X_fit_stack,
    X_median.reshape(1, 1, 1, 1, -1),
)
X_mean = X_filled.mean(axis=(0, 1, 2, 3))
X_std = safe_std(X_filled, axis=(0, 1, 2, 3))

# Static maps are time-invariant, so their normalization is spatial.
P_median = finite_median(static_physics_raw, axis=(1, 2))
P_filled = np.where(
    np.isfinite(static_physics_raw),
    static_physics_raw,
    P_median[:, None, None],
)
P_mean = P_filled.mean(axis=(1, 2))
P_std = safe_std(P_filled, axis=(1, 2))


def normalize_dynamic(values):
    values = np.where(
        np.isfinite(values),
        values,
        X_median.reshape(1, 1, 1, -1),
    )
    return ((values - X_mean) / X_std).astype(np.float32)


def normalize_physics(values):
    values = np.where(
        np.isfinite(values),
        values,
        P_median[:, None, None],
    )
    return (
        (values - P_mean[:, None, None]) / P_std[:, None, None]
    ).astype(np.float32)


X_normalized_by_year = {
    year: normalize_dynamic(X_by_year[year])
    for year in requested_years
}
P_normalized = normalize_physics(static_physics_raw)


# =============================================================================
# 11. YEAR-LEVEL DATASET
# =============================================================================

class AnnualTCDistributionDataset(Dataset):
    """
    One sample represents one complete calendar year.

    X:     (12, 50, 80, dynamic_features)
    P:     (physics_features, 50, 80)
    count: (50, 80)
    wind:  (50, 80)
    land:  (50, 80)
    """

    def __init__(self, selected_years):
        self.years = list(selected_years)

        self.X = np.stack(
            [X_normalized_by_year[y] for y in self.years]
        ).astype(np.float32)

        self.P = np.repeat(
            P_normalized[None, ...], len(self.years), axis=0
        ).astype(np.float32)

        self.count = np.stack(
            [Y_count_by_year[y] for y in self.years]
        ).astype(np.float32)

        self.wind = np.stack(
            [Y_wind_by_year[y] for y in self.years]
        ).astype(np.float32)

        self.land = np.repeat(
            land_mask[None, ...], len(self.years), axis=0
        ).astype(np.float32)

        if not np.isfinite(self.count).all():
            raise ValueError("TC count target contains NaN or infinite values.")

        if (self.count < 0).any():
            raise ValueError("Negative TC counts found.")

        occupied = self.count > 0
        if np.any(occupied & ~np.isfinite(self.wind)):
            raise ValueError(
                "Some occupied cells have missing wind_mean. "
                "Check the annual target aggregation."
            )

        valid_wind = self.wind[np.isfinite(self.wind)]
        if valid_wind.size and (valid_wind < 0).any():
            raise ValueError("Negative wind intensities found.")

    def __len__(self):
        return len(self.years)

    def __getitem__(self, index):
        return (
            torch.tensor(self.X[index], dtype=torch.float32),
            torch.tensor(self.P[index], dtype=torch.float32),
            torch.tensor(self.count[index], dtype=torch.float32),
            torch.tensor(self.wind[index], dtype=torch.float32),
            torch.tensor(self.land[index], dtype=torch.float32),
            torch.tensor(self.years[index], dtype=torch.int64),
        )


train_dataset = AnnualTCDistributionDataset(FIT_YEARS)
val_dataset = AnnualTCDistributionDataset(VALIDATION_YEARS)
test_dataset = AnnualTCDistributionDataset(TEST_YEARS)

print("\nDataset sizes:")
print("  Fit years:", len(train_dataset))
print("  Validation years:", len(val_dataset))
print("  Test years:", len(test_dataset))

sample = train_dataset[0]
print("\nSingle-sample shapes:")
print("  X:", tuple(sample[0].shape))
print("  Physics:", tuple(sample[1].shape))
print("  TC count:", tuple(sample[2].shape))
print("  Wind mean:", tuple(sample[3].shape))
print("  Land mask:", tuple(sample[4].shape))


# =============================================================================
# 12. DATA LOADERS
# =============================================================================

def make_loader(dataset, shuffle):
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )


train_loader = make_loader(train_dataset, shuffle=True)
val_loader = make_loader(val_dataset, shuffle=False)
test_loader = make_loader(test_dataset, shuffle=False)


# =============================================================================
# 13. INITIALIZE MODEL
# =============================================================================

model = PhysicsInformedCNNxLSTM(
    input_features=len(feature_names),
    physics_features=len(physics_feature_names),
    embedding_dim=EMBEDDING_DIM,
    num_blocks=NUM_BLOCKS,
    num_heads=NUM_HEADS,
    context_length=SEQUENCE_LENGTH,
).to(DEVICE)

print("\nModel configuration:")
print("  Dynamic input features:", len(feature_names))
print("  Dynamic feature names:", feature_names)
print("  Physics features:", len(physics_feature_names))
print("  Physics feature names:", physics_feature_names)
print("  Embedding dimension:", EMBEDDING_DIM)
print("  xLSTM blocks:", NUM_BLOCKS)
print("  Heads:", NUM_HEADS)
print("  Context length:", SEQUENCE_LENGTH)
print("  Parameters:", sum(p.numel() for p in model.parameters()))


# =============================================================================
# 14. ANNUAL SPATIAL DISTRIBUTION LOSS
# =============================================================================

def calculate_annual_distribution_loss(outputs, target_count, target_wind, land):
    """
    Count:
        Poisson negative log likelihood over all land cells, including zeros.

    Intensity:
        Smooth L1 only for land cells with at least one observed TC.

    No 3-hourly/6-hourly power-dissipation term is used for this annual
    spatial-distribution task.
    """
    predicted_count = outputs["predicted_count"]
    predicted_intensity = outputs["predicted_intensity"]

    if predicted_count.shape != target_count.shape:
        raise RuntimeError(
            f"Count output {predicted_count.shape} != target {target_count.shape}."
        )
    if predicted_intensity.shape != target_wind.shape:
        raise RuntimeError(
            f"Intensity output {predicted_intensity.shape} "
            f"!= target {target_wind.shape}."
        )

    land_bool = land > 0.5
    if not land_bool.any():
        raise RuntimeError("No land cells available for loss calculation.")

    count_prediction = predicted_count[land_bool].clamp_min(1e-8)
    count_observation = target_count[land_bool]

    count_loss = F.poisson_nll_loss(
        count_prediction,
        count_observation,
        log_input=False,
        full=False,
        reduction="mean",
    )

    intensity_mask = (
        land_bool
        & (target_count > 0)
        & torch.isfinite(target_wind)
    )

    if intensity_mask.any():
        intensity_loss = F.smooth_l1_loss(
            predicted_intensity[intensity_mask],
            target_wind[intensity_mask],
            reduction="mean",
        )
    else:
        intensity_loss = predicted_intensity.sum() * 0.0

    total_loss = (
        COUNT_LOSS_WEIGHT * count_loss
        + INTENSITY_LOSS_WEIGHT * intensity_loss
    )

    return {
        "total": total_loss,
        "count": count_loss,
        "intensity": intensity_loss,
    }


# =============================================================================
# 15. OPTIMIZER AND SCHEDULER
# =============================================================================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=5,
)


# =============================================================================
# 16. TRAIN / VALIDATION EPOCH
# =============================================================================

def run_epoch(loader, training):
    model.train(training)

    total_losses = []
    count_losses = []
    intensity_losses = []

    for Xb, Pb, count_b, wind_b, land_b, year_b in loader:
        Xb = Xb.to(DEVICE, non_blocking=True)
        Pb = Pb.to(DEVICE, non_blocking=True)
        count_b = count_b.to(DEVICE, non_blocking=True)
        wind_b = wind_b.to(DEVICE, non_blocking=True)
        land_b = land_b.to(DEVICE, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            outputs = model(Xb, Pb)

            if not isinstance(outputs, dict):
                raise TypeError(
                    "PhysicsInformedCNNxLSTM must return a dictionary "
                    "containing predicted_count and predicted_intensity."
                )

            for key in ["predicted_count", "predicted_intensity"]:
                if key not in outputs:
                    raise KeyError(
                        f"Model output missing '{key}'. "
                        f"Available keys: {list(outputs.keys())}"
                    )

            losses = calculate_annual_distribution_loss(
                outputs, count_b, wind_b, land_b
            )

            if training:
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), GRAD_CLIP
                )
                optimizer.step()

        total_losses.append(float(losses["total"].detach().cpu()))
        count_losses.append(float(losses["count"].detach().cpu()))
        intensity_losses.append(float(losses["intensity"].detach().cpu()))

    return {
        "total": float(np.mean(total_losses)),
        "count": float(np.mean(count_losses)),
        "intensity": float(np.mean(intensity_losses)),
    }


# =============================================================================
# 17. TRAINING LOOP
# =============================================================================

best_val_loss = float("inf")
epochs_without_improvement = 0
history = []

print("\nStarting annual spatial-distribution training...\n")

for epoch in range(1, EPOCHS + 1):
    train_metrics = run_epoch(train_loader, training=True)
    val_metrics = run_epoch(val_loader, training=False)

    scheduler.step(val_metrics["total"])
    current_lr = optimizer.param_groups[0]["lr"]

    row = {
        "epoch": epoch,
        "train_total_loss": train_metrics["total"],
        "train_count_loss": train_metrics["count"],
        "train_intensity_loss": train_metrics["intensity"],
        "val_total_loss": val_metrics["total"],
        "val_count_loss": val_metrics["count"],
        "val_intensity_loss": val_metrics["intensity"],
        "learning_rate": current_lr,
    }
    history.append(row)

    print(
        f"Epoch {epoch:03d}/{EPOCHS} | "
        f"Train={train_metrics['total']:.6f} "
        f"(count={train_metrics['count']:.6f}, "
        f"intensity={train_metrics['intensity']:.6f}) | "
        f"Val={val_metrics['total']:.6f} "
        f"(count={val_metrics['count']:.6f}, "
        f"intensity={val_metrics['intensity']:.6f}) | "
        f"LR={current_lr:.2e}"
    )

    if val_metrics["total"] < best_val_loss:
        best_val_loss = val_metrics["total"]
        epochs_without_improvement = 0

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "input_features": len(feature_names),
                "feature_names": feature_names,
                "physics_features": len(physics_feature_names),
                "physics_feature_names": physics_feature_names,
                "X_mean": X_mean,
                "X_std": X_std,
                "X_median": X_median,
                "P_mean": P_mean,
                "P_std": P_std,
                "P_median": P_median,
                "fit_years": FIT_YEARS,
                "validation_years": VALIDATION_YEARS,
                "test_years": TEST_YEARS,
                "sequence_length": SEQUENCE_LENGTH,
                "grid_shape": [EXPECTED_LATITUDE, EXPECTED_LONGITUDE],
                "target_count_variable": TARGET_COUNT_VARIABLE,
                "target_intensity_variable": TARGET_INTENSITY_VARIABLE,
                "target_wind_unit": TARGET_WIND_UNIT,
                "land_mask_threshold": LAND_MASK_THRESHOLD,
                "count_loss_weight": COUNT_LOSS_WEIGHT,
                "intensity_loss_weight": INTENSITY_LOSS_WEIGHT,
                "embedding_dim": EMBEDDING_DIM,
                "num_blocks": NUM_BLOCKS,
                "num_heads": NUM_HEADS,
            },
            CHECKPOINT_FILE,
        )
        print("  Saved best checkpoint:", CHECKPOINT_FILE)
    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        print("\nEarly stopping.")
        break


# =============================================================================
# 18. SAVE TRAINING HISTORY
# =============================================================================

history_file = OUTPUT_DIR / "training_history_annual.csv"
pd.DataFrame(history).to_csv(history_file, index=False)
print("\nTraining history saved:", history_file)


# =============================================================================
# 19. LOAD BEST MODEL AND RUN TEST
# =============================================================================

if not CHECKPOINT_FILE.exists():
    raise FileNotFoundError("Best checkpoint was not created.")

checkpoint = torch.load(
    CHECKPOINT_FILE,
    map_location=DEVICE,
    weights_only=False,
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

all_test_predictions = []
all_test_counts = []
all_test_observations = []
all_test_count_observations = []
all_test_years = []

with torch.no_grad():
    for Xb, Pb, count_b, wind_b, land_b, year_b in test_loader:
        Xb = Xb.to(DEVICE)
        Pb = Pb.to(DEVICE)

        outputs = model(Xb, Pb)

        all_test_predictions.append(
            outputs["predicted_intensity"].cpu().numpy()
        )
        all_test_counts.append(
            outputs["predicted_count"].cpu().numpy()
        )
        all_test_observations.append(wind_b.numpy())
        all_test_count_observations.append(count_b.numpy())
        all_test_years.extend(year_b.numpy().tolist())

predicted_intensity = np.concatenate(all_test_predictions, axis=0)
predicted_count = np.concatenate(all_test_counts, axis=0)
observed_intensity = np.concatenate(all_test_observations, axis=0)
observed_count = np.concatenate(all_test_count_observations, axis=0)
test_years_array = np.asarray(all_test_years)


# =============================================================================
# 20. EVALUATE INTENSITY DISTRIBUTION
# =============================================================================

test_land_mask = np.broadcast_to(
    land_mask.astype(bool), observed_count.shape
)

intensity_valid_mask = (
    test_land_mask
    & (observed_count > 0)
    & np.isfinite(observed_intensity)
    & np.isfinite(predicted_intensity)
)

if intensity_valid_mask.any():
    intensity_error = (
        predicted_intensity[intensity_valid_mask]
        - observed_intensity[intensity_valid_mask]
    )
    intensity_mae = float(np.mean(np.abs(intensity_error)))
    intensity_rmse = float(np.sqrt(np.mean(intensity_error ** 2)))

    pred_valid = predicted_intensity[intensity_valid_mask]
    obs_valid = observed_intensity[intensity_valid_mask]
    if np.std(pred_valid) > 0 and np.std(obs_valid) > 0:
        intensity_correlation = float(np.corrcoef(pred_valid, obs_valid)[0, 1])
    else:
        intensity_correlation = float("nan")
else:
    intensity_mae = float("nan")
    intensity_rmse = float("nan")
    intensity_correlation = float("nan")


# =============================================================================
# 21. EVALUATE TC COUNT DISTRIBUTION
# =============================================================================

count_valid_mask = (
    test_land_mask
    & np.isfinite(observed_count)
    & np.isfinite(predicted_count)
)

count_error = (
    predicted_count[count_valid_mask] - observed_count[count_valid_mask]
)
count_mae = float(np.mean(np.abs(count_error)))
count_rmse = float(np.sqrt(np.mean(count_error ** 2)))


print("\n" + "=" * 76)
print("FINAL TEST RESULTS")
print("=" * 76)
print(
    f"Intensity MAE: {intensity_mae:.3f} m/s "
    f"({intensity_mae / 0.514444:.3f} knots)"
)
print(
    f"Intensity RMSE: {intensity_rmse:.3f} m/s "
    f"({intensity_rmse / 0.514444:.3f} knots)"
)
print(f"Intensity correlation: {intensity_correlation:.4f}")
print(f"TC count MAE: {count_mae:.4f}")
print(f"TC count RMSE: {count_rmse:.4f}")


# =============================================================================
# 22. SAVE SPATIAL PREDICTIONS
# =============================================================================

prediction_file = OUTPUT_DIR / "annual_test_spatial_predictions.nc"

prediction_ds = xr.Dataset(
    data_vars={
        "predicted_intensity": (
            ["year", "latitude", "longitude"], predicted_intensity
        ),
        "observed_intensity": (
            ["year", "latitude", "longitude"], observed_intensity
        ),
        "predicted_tc_count": (
            ["year", "latitude", "longitude"], predicted_count
        ),
        "observed_tc_count": (
            ["year", "latitude", "longitude"], observed_count
        ),
        "land_mask": (
            ["latitude", "longitude"], land_mask
        ),
    },
    coords={
        "year": test_years_array,
        "latitude": target_lat,
        "longitude": target_lon,
    },
)

prediction_ds["predicted_intensity"].attrs["units"] = "m/s"
prediction_ds["observed_intensity"].attrs["units"] = "m/s"
prediction_ds["predicted_tc_count"].attrs["description"] = (
    "Predicted number of distinct TCs per grid cell per year."
)
prediction_ds["observed_tc_count"].attrs["description"] = (
    "Observed number of distinct TCs per grid cell per year."
)
prediction_ds["predicted_intensity"].attrs["description"] = (
    "Predicted annual mean TC intensity in each grid cell. "
    "Interpret intensity primarily in cells where predicted/observed TC "
    "occurrence is meaningful; the intensity loss is trained only in "
    "observed TC-occupied cells."
)
prediction_ds["observed_intensity"].attrs["description"] = (
    "Observed annual mean TC intensity in each grid cell."
)
prediction_ds.attrs["task"] = (
    "Same-year annual spatial TC intensity-distribution prediction"
)
prediction_ds.to_netcdf(prediction_file)
print("\nSpatial predictions saved:", prediction_file)


# =============================================================================
# 23. SAVE EVALUATION SUMMARY
# =============================================================================

summary = {
    "task": "same_year_annual_spatial_tc_intensity_distribution",
    "input_description": "Twelve monthly ERA5 maps from year y.",
    "target_description": (
        "Annual gridded TC count and mean intensity for the same year y."
    ),
    "fit_years": FIT_YEARS,
    "validation_years": VALIDATION_YEARS,
    "test_years": TEST_YEARS,
    "dynamic_features": feature_names,
    "physics_features": physics_feature_names,
    "dynamic_feature_count": len(feature_names),
    "physics_feature_count": len(physics_feature_names),
    "input_shape_per_year": [
        12, EXPECTED_LATITUDE, EXPECTED_LONGITUDE, len(feature_names)
    ],
    "physics_shape": [
        len(physics_feature_names), EXPECTED_LATITUDE, EXPECTED_LONGITUDE
    ],
    "target_count_variable": TARGET_COUNT_VARIABLE,
    "target_intensity_variable": TARGET_INTENSITY_VARIABLE,
    "target_wind_unit": TARGET_WIND_UNIT,
    "intensity_mae_ms": intensity_mae,
    "intensity_rmse_ms": intensity_rmse,
    "intensity_correlation": intensity_correlation,
    "count_mae": count_mae,
    "count_rmse": count_rmse,
    "count_loss_weight": COUNT_LOSS_WEIGHT,
    "intensity_loss_weight": INTENSITY_LOSS_WEIGHT,
    "land_mask_threshold": LAND_MASK_THRESHOLD,
    "model_parameters": sum(p.numel() for p in model.parameters()),
    "checkpoint": str(CHECKPOINT_FILE),
    "prediction_file": str(prediction_file),
    "note": (
        "The 1980-1984 dataset contains only five annual samples. "
        "This split is suitable for pipeline debugging, not a robust "
        "scientific generalization assessment."
    ),
}

summary_file = OUTPUT_DIR / "evaluation_summary_annual.json"
with open(summary_file, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4, allow_nan=True)

print("\nSaved outputs:")
print("  Checkpoint:", CHECKPOINT_FILE)
print("  Training history:", history_file)
print("  Spatial predictions:", prediction_file)
print("  Evaluation summary:", summary_file)
print("\nAnnual TC distribution training and evaluation completed.")

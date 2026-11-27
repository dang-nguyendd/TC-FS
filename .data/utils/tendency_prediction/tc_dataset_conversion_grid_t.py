
if __name__ == "__main__":

    import xarray as xr
    import numpy as np
    import pandas as pd

    from pathlib import Path

    # ============================================================
    # 1. CONFIGURATION
    # ============================================================

    INPUT_FILE = (
        "../../v04r01/IBTrACS.WP.3h.indiv.19801984.nc"
    )

    OUTPUT_FILE = (
        "../../v04r01/IBTrACS.WP.3h.annual.1d_grid.19801984.nc"
    )

    # Study domain: [North, West, South, East]
    NORTH = 50
    WEST = 100
    SOUTH = 0
    EAST = 180

    GRID_RESOLUTION = 1.0

    # Optional year selection.
    # None means automatically use the full available period.
    YEAR_START = None
    YEAR_END = None

    # Wind variable
    WIND_VAR = "cma_wind"
    KNOT_TO_MS = 0.514444

    # Dataset variables
    TIME_VAR = "time"
    LAT_VAR = "cma_lat"
    LON_VAR = "cma_lon"
    SID_VAR = "sid"

    # Invalid wind values
    MIN_WIND_MS = 0.0
    MAX_WIND_MS = 150.0

    # ============================================================
    # 2. OPEN DATASET
    # ============================================================

    print("Opening individual TC dataset...")

    ds = xr.open_dataset(
        INPUT_FILE,
        decode_times=True
    )

    print(ds)

    storm_dim = ds[SID_VAR].dims[0]

    print("\nStorm dimension:", storm_dim)

    # Load variables into memory
    times = ds[TIME_VAR].values
    latitudes = ds[LAT_VAR].values
    longitudes = ds[LON_VAR].values
    winds = ds[WIND_VAR].values
    storm_ids = ds[SID_VAR].values

    n_storms = len(storm_ids)

    print("Number of storms:", n_storms)

    # ============================================================
    # 3. CONVERT WIND TO m/s
    # ============================================================

    wind_units = (
        ds[WIND_VAR].attrs.get("units", "knots").lower()
    )

    print("\nWind variable:", WIND_VAR)
    print("Original wind units:", wind_units)

    if "m/s" in wind_units or "m s" in wind_units:

        winds_ms = winds.astype(float)

    else:

        # IBTrACS CMA wind is normally reported in knots.
        winds_ms = winds.astype(float) * KNOT_TO_MS

    winds_ms[
        (~np.isfinite(winds_ms))
        | (winds_ms < MIN_WIND_MS)
        | (winds_ms >= MAX_WIND_MS)
    ] = np.nan

    print(
        "Valid wind observations:",
        np.isfinite(winds_ms).sum()
    )

    # ============================================================
    # 4. DEFINE SPATIAL GRID
    # ============================================================

    lat_edges = np.arange(
        SOUTH,
        NORTH + GRID_RESOLUTION,
        GRID_RESOLUTION
    )

    lon_edges = np.arange(
        WEST,
        EAST + GRID_RESOLUTION,
        GRID_RESOLUTION
    )

    lat_centers = (
        lat_edges[:-1] + lat_edges[1:]
    ) / 2

    lon_centers = (
        lon_edges[:-1] + lon_edges[1:]
    ) / 2

    N_LAT = len(lat_centers)
    N_LON = len(lon_centers)

    print("\nGrid resolution:", GRID_RESOLUTION)
    print("Latitude cells:", N_LAT)
    print("Longitude cells:", N_LON)
    print("Total cells:", N_LAT * N_LON)

    # ============================================================
    # 5. DETERMINE YEAR RANGE
    # ============================================================

    print("\nDetermining available years...")

    all_dates = pd.DatetimeIndex(
        pd.to_datetime(
            times.ravel(),
            errors="coerce"
        )
    )

    valid_dates = all_dates[~all_dates.isna()]

    if len(valid_dates) == 0:
        ds.close()
        raise ValueError("No valid timestamps found.")

    available_start_year = int(valid_dates.year.min())
    available_end_year = int(valid_dates.year.max())

    START_YEAR = (
        YEAR_START
        if YEAR_START is not None
        else available_start_year
    )

    END_YEAR = (
        YEAR_END
        if YEAR_END is not None
        else available_end_year
    )

    if START_YEAR > END_YEAR:
        ds.close()
        raise ValueError("YEAR_START must be <= YEAR_END.")

    if (
        START_YEAR < available_start_year
        or END_YEAR > available_end_year
    ):
        ds.close()
        raise ValueError(
            f"Requested years {START_YEAR}-{END_YEAR} "
            f"are outside available data range "
            f"{available_start_year}-{available_end_year}."
        )

    years = np.arange(
        START_YEAR,
        END_YEAR + 1
    )

    N_YEARS = len(years)

    print("Selected year range:", START_YEAR, "-", END_YEAR)
    print("Number of years:", N_YEARS)

    # ============================================================
    # 6. PROCESS INDIVIDUAL TC OBSERVATIONS
    # ============================================================

    print("\nProcessing individual TC observations...")

    # Each record represents one valid TC observation
    records = []

    rejected = {
        "no_valid_observations": 0,
        "outside_domain": 0,
        "outside_year_range": 0,
    }

    total_valid_observations = 0

    for storm_idx in range(n_storms):

        # --------------------------------------------------------
        # Extract storm observations
        # --------------------------------------------------------

        storm_time = pd.DatetimeIndex(
            pd.to_datetime(
                times[storm_idx],
                errors="coerce"
            )
        )

        storm_lat = latitudes[storm_idx].astype(float)
        storm_lon = longitudes[storm_idx].astype(float)
        storm_wind = winds_ms[storm_idx].astype(float)

        # --------------------------------------------------------
        # Identify valid observations
        # --------------------------------------------------------

        valid_obs = (
            (~storm_time.isna())
            & np.isfinite(storm_lat)
            & np.isfinite(storm_lon)
            & np.isfinite(storm_wind)
        )

        valid_indices = np.where(valid_obs)[0]

        if len(valid_indices) == 0:

            rejected["no_valid_observations"] += 1
            continue

        # --------------------------------------------------------
        # Sort observations chronologically
        # --------------------------------------------------------

        obs_times = storm_time[valid_indices]
        obs_lat = storm_lat[valid_indices]
        obs_lon = storm_lon[valid_indices]
        obs_winds = storm_wind[valid_indices]

        order = np.argsort(obs_times)

        obs_times = obs_times[order]
        obs_lat = obs_lat[order]
        obs_lon = obs_lon[order]
        obs_winds = obs_winds[order]

        # --------------------------------------------------------
        # Extract year
        # --------------------------------------------------------

        obs_years = np.asarray(obs_times.year)

        year_mask = (
            (obs_years >= START_YEAR)
            & (obs_years <= END_YEAR)
        )

        if not np.any(year_mask):

            rejected["outside_year_range"] += 1
            continue

        obs_times = obs_times[year_mask]
        obs_lat = obs_lat[year_mask]
        obs_lon = obs_lon[year_mask]
        obs_winds = obs_winds[year_mask]
        obs_years = obs_years[year_mask]

        # --------------------------------------------------------
        # Assign observations to spatial grid cells
        # --------------------------------------------------------

        inside_domain = (
            (obs_lat >= SOUTH)
            & (obs_lat < NORTH)
            & (obs_lon >= WEST)
            & (obs_lon < EAST)
        )

        if not np.any(inside_domain):

            rejected["outside_domain"] += 1
            continue

        obs_lat = obs_lat[inside_domain]
        obs_lon = obs_lon[inside_domain]
        obs_winds = obs_winds[inside_domain]
        obs_years = obs_years[inside_domain]

        lat_idx = np.floor(
            (obs_lat - SOUTH) / GRID_RESOLUTION
        ).astype(int)

        lon_idx = np.floor(
            (obs_lon - WEST) / GRID_RESOLUTION
        ).astype(int)

        # --------------------------------------------------------
        # Store valid observations
        # --------------------------------------------------------

        for k in range(len(obs_winds)):

            records.append({

                "storm_index": storm_idx,

                "year": int(obs_years[k]),

                "lat_idx": int(lat_idx[k]),
                "lon_idx": int(lon_idx[k]),

                "wind_ms": float(obs_winds[k])

            })

        total_valid_observations += len(obs_winds)

        if (storm_idx + 1) % 100 == 0:

            print(
                f"Processed {storm_idx + 1}/{n_storms} storms"
            )

    # ============================================================
    # 7. CONVERT OBSERVATIONS TO DATAFRAME
    # ============================================================

    print("\nObservation processing completed.")

    print("Total storms:", n_storms)
    print("Valid observations:", total_valid_observations)

    print("\nRejected storm records:")

    for reason, count in rejected.items():
        print(f"{reason}: {count}")

    if len(records) == 0:

        ds.close()

        raise ValueError(
            "No valid TC observations were found "
            "inside the selected domain and year range."
        )

    obs_df = pd.DataFrame(records)

    print("\nValid observation records:")
    print(obs_df.head())

    # ============================================================
    # 8. CALCULATE STORM-LEVEL MEAN WIND IN EACH GRID CELL
    # ============================================================

    print(
        "\nCalculating individual storm-level "
        "wind statistics for each grid cell..."
    )

    # First aggregation:
    #
    # For each storm, year and grid cell:
    # - Calculate its mean wind speed.
    # - Calculate its maximum wind speed.
    # - Count its valid observations.
    #
    # Each storm will contribute only ONE mean value
    # to the final annual grid-cell average.

    storm_grid = (

        obs_df

        .groupby(
            [
                "year",
                "lat_idx",
                "lon_idx",
                "storm_index"
            ]
        )

        .agg(

            storm_wind_mean=(
                "wind_ms",
                "mean"
            ),

            storm_wind_max=(
                "wind_ms",
                "max"
            ),

            observation_count=(
                "wind_ms",
                "count"
            )

        )

        .reset_index()

    )

    print("\nStorm-grid records:")
    print(storm_grid.head())

    print(
        "Number of storm-year-grid combinations:",
        len(storm_grid)
    )

    # ============================================================
    # 9. AGGREGATE STORM-LEVEL VALUES BY YEAR AND GRID CELL
    # ============================================================

    print("\nAggregating annual grid-cell statistics...")

    # Second aggregation:
    #
    # Each individual storm has equal weight.
    #
    # wind_mean = mean of storm-level mean wind speeds
    # wind_std  = standard deviation across storms
    # wind_max  = strongest observed wind speed
    # tc_count  = number of distinct storms
    # observation_count = total valid observations

    annual = (

        storm_grid

        .groupby(
            [
                "year",
                "lat_idx",
                "lon_idx"
            ]
        )

        .agg(

            wind_mean=(
                "storm_wind_mean",
                "mean"
            ),

            wind_std=(
                "storm_wind_mean",
                "std"
            ),

            wind_median=(
                "storm_wind_mean",
                "median"
            ),

            wind_max=(
                "storm_wind_max",
                "max"
            ),

            tc_count=(
                "storm_wind_mean",
                "count"
            ),

            observation_count=(
                "observation_count",
                "sum"
            )

        )

        .reset_index()

    )

    annual["wind_se"] = (
        annual["wind_std"]
        / np.sqrt(annual["tc_count"])
    )

    print("\nAnnual aggregation preview:")
    print(annual.head())

    # ============================================================
    # 10. CREATE COMPLETE ANNUAL GRID
    # ============================================================

    print("\nCreating complete annual grid...")

    shape = (
        N_YEARS,
        N_LAT,
        N_LON
    )

    wind_mean = np.full(
        shape,
        np.nan,
        dtype=np.float32
    )

    wind_std = np.full(
        shape,
        np.nan,
        dtype=np.float32
    )

    wind_se = np.full(
        shape,
        np.nan,
        dtype=np.float32
    )

    wind_median = np.full(
        shape,
        np.nan,
        dtype=np.float32
    )

    wind_max = np.full(
        shape,
        np.nan,
        dtype=np.float32
    )

    tc_count = np.zeros(
        shape,
        dtype=np.int32
    )

    observation_count = np.zeros(
        shape,
        dtype=np.int32
    )

    year_lookup = {
        int(year): i
        for i, year in enumerate(years)
    }

    # Fill annual grid arrays

    for row in annual.itertuples(index=False):

        y = year_lookup[int(row.year)]

        i = int(row.lat_idx)
        j = int(row.lon_idx)

        wind_mean[y, i, j] = row.wind_mean
        wind_std[y, i, j] = row.wind_std
        wind_se[y, i, j] = row.wind_se
        wind_median[y, i, j] = row.wind_median
        wind_max[y, i, j] = row.wind_max

        tc_count[y, i, j] = row.tc_count

        observation_count[y, i, j] = (
            row.observation_count
        )

    # ============================================================
    # 11. CREATE OUTPUT NETCDF
    # ============================================================

    print("\nCreating output NetCDF...")

    out = xr.Dataset(

        data_vars={

            "wind_mean": (

                ("year", "latitude", "longitude"),

                wind_mean

            ),

            "wind_std": (

                ("year", "latitude", "longitude"),

                wind_std

            ),

            "wind_se": (

                ("year", "latitude", "longitude"),

                wind_se

            ),

            "wind_median": (

                ("year", "latitude", "longitude"),

                wind_median

            ),

            "wind_max": (

                ("year", "latitude", "longitude"),

                wind_max

            ),

            "tc_count": (

                ("year", "latitude", "longitude"),

                tc_count

            ),

            "observation_count": (

                ("year", "latitude", "longitude"),

                observation_count

            )

        },

        coords={

            "year": years,

            "latitude": lat_centers,

            "longitude": lon_centers

        }

    )

    # ============================================================
    # 12. ADD METADATA
    # ============================================================

    out["wind_mean"].attrs = {

        "long_name": (
            "Annual mean TC intensity "
            "averaged equally across individual storms"
        ),

        "units": "m s-1",

        "definition": (
            "For each year and grid cell, calculate the mean "
            "wind speed of each individual storm in that cell, "
            "then average across distinct storms."
        )

    }

    out["wind_std"].attrs = {

        "long_name": (
            "Standard deviation of storm-level mean wind speed"
        ),

        "units": "m s-1"

    }

    out["wind_se"].attrs = {

        "long_name": (
            "Standard error of annual mean storm-level wind speed"
        ),

        "units": "m s-1"

    }

    out["wind_median"].attrs = {

        "long_name": (
            "Median of individual storm-level mean wind speeds"
        ),

        "units": "m s-1"

    }

    out["wind_max"].attrs = {

        "long_name": (
            "Maximum observed TC wind speed in each grid cell "
            "during each year"
        ),

        "units": "m s-1"

    }

    out["tc_count"].attrs = {

        "long_name": (
            "Number of distinct tropical cyclones "
            "visiting each grid cell during each year"
        ),

        "units": "storms"

    }

    out["observation_count"].attrs = {

        "long_name": (
            "Number of valid TC wind observations "
            "in each grid cell during each year"
        ),

        "units": "observations"

    }

    out.attrs = {

        "title": (
            "Annual Tropical Cyclone Intensity "
            "on a 1-degree Spatial Grid"
        ),

        "source": INPUT_FILE,

        "wind_variable": WIND_VAR,

        "wind_units": "m/s",

        "temporal_resolution": "Annual",

        "spatial_resolution": (
            f"{GRID_RESOLUTION} degree"
        ),

        "domain": "[50N, 100E, 0N, 180E]",

        "aggregation_method": (
            "First calculate the mean wind speed of each "
            "individual storm within each year and grid cell. "
            "Then calculate the mean across distinct storms "
            "to give equal weight to each storm."
        ),

        "wind_max_definition": (
            "Maximum individual valid TC wind observation "
            "within each year and grid cell."
        ),

        "empty_cells": (
            "Wind statistics are NaN when no TC observations "
            "are available. Counts are zero."
        )

    }

    # ============================================================
    # 13. SAVE NETCDF
    # ============================================================

    encoding = {

        "wind_mean": {
            "zlib": True,
            "complevel": 4,
            "dtype": "float32"
        },

        "wind_std": {
            "zlib": True,
            "complevel": 4,
            "dtype": "float32"
        },

        "wind_se": {
            "zlib": True,
            "complevel": 4,
            "dtype": "float32"
        },

        "wind_median": {
            "zlib": True,
            "complevel": 4,
            "dtype": "float32"
        },

        "wind_max": {
            "zlib": True,
            "complevel": 4,
            "dtype": "float32"
        },

        "tc_count": {
            "zlib": True,
            "complevel": 4,
            "dtype": "int32"
        },

        "observation_count": {
            "zlib": True,
            "complevel": 4,
            "dtype": "int32"
        }

    }

    Path(OUTPUT_FILE).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    out.to_netcdf(
        OUTPUT_FILE,
        encoding=encoding
    )

    # ============================================================
    # 14. PRINT SUMMARY
    # ============================================================

    print("\n======================================")
    print("ANNUAL GRID PROCESSING COMPLETED")
    print("======================================")

    print("Output:", OUTPUT_FILE)

    print("Year range:", START_YEAR, "-", END_YEAR)
    print("Number of years:", N_YEARS)

    print("Latitude cells:", N_LAT)
    print("Longitude cells:", N_LON)

    print("Total grid cells per year:", N_LAT * N_LON)

    print(
        "Total storm-year-grid combinations:",
        len(storm_grid)
    )

    print(
        "Annual grid cells containing TCs:",
        len(annual)
    )

    print(
        "Total valid observations:",
        total_valid_observations
    )

    print("\nAnnual TC count statistics:")
    print(
        annual["tc_count"].describe()
    )

    print("\nAnnual mean wind statistics:")
    print(
        annual["wind_mean"].describe()
    )

    print("\nOutput dataset:")
    print(out)

    ds.close()
    out.close()

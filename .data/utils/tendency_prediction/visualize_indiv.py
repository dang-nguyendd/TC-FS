if __name__ == "__main__":

    import xarray as xr
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.colors as colors

    from matplotlib.collections import LineCollection
    from pathlib import Path
    import argparse
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    # ============================================================
    # 1. CONFIGURATION
    # ============================================================
        
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--input_file',
        type=str,
        default="../../v04r01/IBTrACS.WP.3h.indiv.19801984.nc"
    )

    parser.add_argument(
        '--start_year',
        type=int,
        default=1980,
        help='Starting year'
    )

    parser.add_argument(
        '--end_year',
        type=int,
        default=1984,
        help='Ending year (inclusive)'
    )

    opt = parser.parse_args()

    if opt.start_year > opt.end_year:
        parser.error("start_year must be <= end_year")

    YEAR_LABEL = (
        str(opt.start_year)
        if opt.start_year == opt.end_year
        else f"{opt.start_year}-{opt.end_year}"
    )

    OUTPUT_DIR = Path("../../v04r01/visualize/indiv")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    # "full_lifespan": show the entire lifespan of storms
    #                 that were active in SELECTED_YEAR.
    #
    # "selected_year": show only track observations within
    #                  SELECTED_YEAR.
    TRACK_MODE = "full_lifespan"

    # Map boundaries
    NORTH = 50
    SOUTH = 0
    WEST = 100
    EAST = 180

    # Wind conversion
    KNOT_TO_MS = 0.514444

    # Break track lines if consecutive observations are
    # separated by more than this many hours.
    MAX_GAP_HOURS = 12

    # Optional storm name annotation
    ANNOTATE_STORM_NAMES = False

    # ============================================================
    # 2. OPEN DATASET
    # ============================================================

    print("Opening IBTrACS dataset...")

    ds = xr.open_dataset(
        opt.input_file,
        decode_times=True
    )

    print(ds)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ============================================================
    # 3. READ VARIABLES
    # ============================================================

    time = ds["time"].values

    lat = ds["cma_lat"].values
    lon = ds["cma_lon"].values
    wind = ds["cma_wind"].values

    storm_ids = ds["sid"].values
    storm_names = ds["name"].values

    storm_dim = ds["sid"].dims[0]

    n_storms = ds.sizes[storm_dim]

    # ============================================================
    # 4. CONVERT WIND TO m/s
    # ============================================================

    wind_units = (
        ds["cma_wind"]
        .attrs.get("units", "knots")
        .lower()
    )

    print("\nOriginal wind units:", wind_units)

    if "m/s" in wind_units or "m s" in wind_units:

        wind_ms = wind.astype(float)

    else:

        wind_ms = wind.astype(float) * KNOT_TO_MS

    # Remove invalid wind values
    wind_ms[
        (~np.isfinite(wind_ms))
        | (wind_ms < 0)
        | (wind_ms >= 150)
    ] = np.nan

    # ============================================================
    # 5. HELPER FUNCTIONS
    # ============================================================

    def decode_text(value):

        """Convert NetCDF byte/string values to Python strings."""

        if isinstance(value, bytes):
            return value.decode("utf-8", errors="ignore").strip()

        if isinstance(value, np.bytes_):
            return value.decode("utf-8", errors="ignore").strip()

        if isinstance(value, str):
            return value.strip()

        return str(value).strip()


    def get_storm_label(values, fallback):

        """Get first nonempty storm ID or name."""

        for value in values:

            text = decode_text(value)

            if text and text.lower() not in [
                "nan", "none", "--"
            ]:

                return text

        return fallback

    # ============================================================
    # 6. INITIALIZE MAP
    # ============================================================

    print("\nCreating map...")

    fig = plt.figure(
        figsize=(16, 10),
        dpi=150
    )

    ax = plt.axes(
        projection=ccrs.PlateCarree()
    )

    ax.set_extent(
        [WEST, EAST, SOUTH, NORTH],
        crs=ccrs.PlateCarree()
    )

    # Background
    ax.add_feature(
        cfeature.LAND,
        facecolor="#E8E8E8",
        zorder=0
    )

    ax.add_feature(
        cfeature.OCEAN,
        facecolor="#DCEEFF",
        zorder=0
    )

    ax.add_feature(
        cfeature.COASTLINE,
        linewidth=0.8,
        edgecolor="black",
        zorder=2
    )

    ax.add_feature(
        cfeature.BORDERS,
        linewidth=0.5,
        edgecolor="gray",
        linestyle="--",
        zorder=2
    )

    ax.add_feature(
        cfeature.LAKES,
        facecolor="#DCEEFF",
        edgecolor="gray",
        linewidth=0.3
    )

    # Gridlines
    gl = ax.gridlines(
        draw_labels=True,
        linewidth=0.5,
        color="gray",
        alpha=0.5,
        linestyle="--"
    )

    gl.top_labels = False
    gl.right_labels = False

    gl.xlabel_style = {
        "size": 9
    }

    gl.ylabel_style = {
        "size": 9
    }

    # ============================================================
    # 7. DEFINE WIND INTENSITY COLOR SCALE
    # ============================================================

    cmap = plt.get_cmap("turbo")

    norm = colors.Normalize(
        vmin=0,
        vmax=70
    )

    all_segments = []
    all_intensities = []

    plotted_storms = 0

    # ============================================================
    # 8. LOOP THROUGH INDIVIDUAL STORMS
    # ============================================================

    print("\nProcessing storm tracks...")

    for storm_idx in range(n_storms):

        # --------------------------------------------------------
        # Extract storm data
        # --------------------------------------------------------

        storm_time = pd.DatetimeIndex(
            pd.to_datetime(
                time[storm_idx],
                errors="coerce"
            )
        )

        storm_lat = lat[storm_idx].astype(float)
        storm_lon = lon[storm_idx].astype(float)
        storm_wind = wind_ms[storm_idx]

        # --------------------------------------------------------
        # Sort observations by time
        # --------------------------------------------------------

        valid_time = ~storm_time.isna()

        if valid_time.sum() == 0:
            continue

        order = np.argsort(
            storm_time.asi8
        )

        storm_time = storm_time[order]
        storm_lat = storm_lat[order]
        storm_lon = storm_lon[order]
        storm_wind = storm_wind[order]

        # --------------------------------------------------------
        # Identify storms active in selected year
        # --------------------------------------------------------

        active_in_range = (
            (storm_time.year >= opt.start_year)
            & (storm_time.year <= opt.end_year)
            & (~storm_time.isna())
        )

        if not np.any(active_in_range):
            continue

        # --------------------------------------------------------
        # Select full lifespan or selected-year observations
        # --------------------------------------------------------

        valid_position = (
            np.isfinite(storm_lat)
            & np.isfinite(storm_lon)
            & np.isfinite(storm_wind)
            & (storm_lat >= SOUTH)
            & (storm_lat <= NORTH)
            & (storm_lon >= WEST)
            & (storm_lon <= EAST)
            & (~storm_time.isna())
        )

        if TRACK_MODE == "full_lifespan":

            # Plot the entire lifespan of storms active
            # at any time during the selected year range.
            valid = valid_position

        elif TRACK_MODE == "selected_year":

            # Plot only observations inside the selected period.
            valid = (
                valid_position
                & (storm_time.year >= opt.start_year)
                & (storm_time.year <= opt.end_year)
            )

        else:

            raise ValueError(
                "TRACK_MODE must be 'full_lifespan' "
                "or 'selected_year'."
            )

        # --------------------------------------------------------
        # Identify storm name and ID
        # --------------------------------------------------------

        sid = get_storm_label(
            storm_ids[storm_idx],
            f"Storm {storm_idx + 1}"
        )

        name = get_storm_label(
            storm_names[storm_idx],
            sid
        )

        # --------------------------------------------------------
        # Generate consecutive line segments
        # --------------------------------------------------------

        storm_segments = []
        storm_intensities = []

        for k in range(len(storm_time) - 1):

            if not (valid[k] and valid[k + 1]):
                continue

            elapsed = (
                storm_time[k + 1] - storm_time[k]
            ).total_seconds() / 3600

            # Avoid connecting across large data gaps
            if elapsed <= 0 or elapsed > MAX_GAP_HOURS:
                continue

            segment = [
                [storm_lon[k], storm_lat[k]],
                [storm_lon[k + 1], storm_lat[k + 1]]
            ]

            # Average wind intensity of two endpoints
            intensity = (
                storm_wind[k] + storm_wind[k + 1]
            ) / 2

            storm_segments.append(segment)
            storm_intensities.append(intensity)

        if len(storm_segments) == 0:
            continue

        all_segments.extend(storm_segments)
        all_intensities.extend(storm_intensities)

        plotted_storms += 1

        # --------------------------------------------------------
        # Plot storm starting and ending positions
        # --------------------------------------------------------

        valid_indices = np.where(valid)[0]

        first_idx = valid_indices[0]
        last_idx = valid_indices[-1]

        # Starting position
        ax.scatter(
            storm_lon[first_idx],
            storm_lat[first_idx],
            s=18,
            marker="o",
            color="green",
            edgecolor="black",
            linewidth=0.4,
            transform=ccrs.PlateCarree(),
            zorder=5
        )

        # Ending position
        ax.scatter(
            storm_lon[last_idx],
            storm_lat[last_idx],
            s=22,
            marker="X",
            color="red",
            edgecolor="black",
            linewidth=0.4,
            transform=ccrs.PlateCarree(),
            zorder=5
        )

        # Optional name annotation
        if ANNOTATE_STORM_NAMES:

            ax.text(
                storm_lon[first_idx],
                storm_lat[first_idx],
                name,
                fontsize=7,
                transform=ccrs.PlateCarree(),
                zorder=6
            )

        print(
            f"{plotted_storms:3d}. "
            f"{sid} | {name} | "
            f"{len(storm_segments)} segments"
        )

    # ============================================================
    # 9. DRAW INTENSITY-COLORED TRACKS
    # ============================================================

    if len(all_segments) == 0:

        ds.close()

        raise ValueError(
            f"No valid TC tracks found for {opt.start_year} - {opt.end_year}. "
            "Check the selected year and map extent."
        )

    print("\nDrawing TC tracks...")

    lc = LineCollection(
        all_segments,
        cmap=cmap,
        norm=norm,
        linewidths=1.6,
        alpha=0.9,
        zorder=4
    )

    lc.set_array(
        np.asarray(all_intensities)
    )

    # The map uses PlateCarree, so the segment coordinates
    # (longitude, latitude) are already in its data CRS.
    ax.add_collection(lc)

    # ============================================================
    # 10. ADD COLORBAR
    # ============================================================

    cbar = plt.colorbar(
        lc,
        ax=ax,
        orientation="vertical",
        pad=0.025,
        shrink=0.78
    )

    cbar.set_label(
        "Maximum sustained wind speed (m/s)",
        fontsize=11
    )

    cbar.set_ticks(
        np.arange(0, 71, 10)
    )

    # ============================================================
    # 11. ADD LEGEND
    # ============================================================

    from matplotlib.lines import Line2D

    legend_elements = [

        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor="green",
            markeredgecolor="black",
            markersize=7,
            label="Track start"
        ),

        Line2D(
            [0], [0],
            marker="X",
            color="none",
            markerfacecolor="red",
            markeredgecolor="black",
            markersize=7,
            label="Track end"
        )

    ]

    ax.legend(
        handles=legend_elements,
        loc="lower left",
        fontsize=9,
        frameon=True
    )

    # ============================================================
    # 12. TITLE
    # ============================================================

    mode_label = (
        "Full lifespan of storms active during period"
        if TRACK_MODE == "full_lifespan"
        else "Tracks restricted to selected period"
    )

    ax.set_title(
        f"Western North Pacific Tropical Cyclone Tracks\n"
        f"{YEAR_LABEL} | {plotted_storms} storms | "
        f"{mode_label}\n"
        f"Track color represents wind intensity",
        fontsize=14,
        fontweight="bold",
        pad=15
    )

    # ============================================================
    # 13. SAVE FIGURE
    # ============================================================

    output_file = (
        OUTPUT_DIR
        / f"TC_tracks_indiv_{YEAR_LABEL}.png"
    )

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    print("\n======================================")
    print("TC TRACK VISUALIZATION COMPLETED")
    print("======================================")

    print("Selected period:", YEAR_LABEL)
    print("Track mode:", TRACK_MODE)
    print("Storms plotted:", plotted_storms)
    print("Output:", output_file)

    plt.show()

    ds.close()

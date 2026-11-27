if __name__ == "__main__":

    import xarray as xr
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.colors as colors

    from pathlib import Path
    import argparse

    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    # ============================================================
    # 1. CONFIGURATION
    # ============================================================

    parser = argparse.ArgumentParser(
        description="Visualize annual TC grid data over a selected year range."
    )

    parser.add_argument(
        '--input_file',
        type=str,
        default="../../v04r01/IBTrACS.WP.annual.1d_grid.19801984.nc"
    )

    parser.add_argument(
        '--start_year',
        type=int,
        default=1980,
        help='Starting year (inclusive)'
    )

    parser.add_argument(
        '--end_year',
        type=int,
        default=1984,
        help='Ending year (inclusive)'
    )

    parser.add_argument(
        '--variable',
        type=str,
        default='wind_mean',
        choices=[
            'wind_mean',
            'wind_max',
            'wind_median',
            'tc_count'
        ],
        help='Variable to visualize'
    )

    parser.add_argument(
        '--mode',
        type=str,
        default='individual',
        choices=['mean', 'individual'],
        help=(
            'mean: one map averaged across selected years; '
            'individual: one map per year'
        )
    )

    opt = parser.parse_args()

    # ============================================================
    # 2. CONFIGURATION
    # ============================================================

    OUTPUT_DIR = Path(
        "../../v04r01/visualize/annual_grid"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    NORTH = 50
    SOUTH = 0
    WEST = 100
    EAST = 180

    FIGURE_SIZE = (18, 11)
    DPI = 150

    # Fixed color scale for comparisons between years.
    WIND_VMIN = 0
    WIND_VMAX = 70

    # ============================================================
    # 3. VALIDATE ARGUMENTS
    # ============================================================

    if opt.start_year > opt.end_year:
        parser.error(
            "start_year must be less than or equal to end_year."
        )

    print("======================================")
    print("TC ANNUAL GRID VISUALIZATION")
    print("======================================")

    print("Input:", opt.input_file)
    print("Start year:", opt.start_year)
    print("End year:", opt.end_year)
    print("Variable:", opt.variable)
    print("Mode:", opt.mode)

    # ============================================================
    # 4. OPEN DATASET
    # ============================================================

    print("\nOpening annual TC grid dataset...")

    ds = xr.open_dataset(
        opt.input_file,
        decode_times=True
    )

    print(ds)

    available_years = ds["year"].values.astype(int)

    if (
        opt.start_year < available_years.min()
        or opt.end_year > available_years.max()
    ):

        ds.close()

        raise ValueError(
            f"Requested period {opt.start_year}-{opt.end_year} "
            f"is outside the available range "
            f"{available_years.min()}-{available_years.max()}."
        )

    selected_years = np.arange(
        opt.start_year,
        opt.end_year + 1
    )

    # ============================================================
    # 5. EXTRACT SELECTED DATA
    # ============================================================

    print("\nExtracting selected years...")

    selected = ds[opt.variable].sel(
        year=selected_years
    )

    selected_tc_count = ds["tc_count"].sel(
        year=selected_years
    )

    lat_centers = ds["latitude"].values
    lon_centers = ds["longitude"].values

    grid_resolution = float(
        ds.attrs.get("spatial_resolution", "1.0 degree").split()[0]
    )

    lat_edges = np.concatenate([
        [lat_centers[0] - grid_resolution / 2],
        lat_centers + grid_resolution / 2
    ])

    lon_edges = np.concatenate([
        [lon_centers[0] - grid_resolution / 2],
        lon_centers + grid_resolution / 2
    ])

    LON_EDGES, LAT_EDGES = np.meshgrid(
        lon_edges,
        lat_edges
    )

    # ============================================================
    # 6. PREPARE COLOR SCALE
    # ============================================================

    if opt.variable in [
        "wind_mean",
        "wind_max",
        "wind_median"
    ]:

        vmin = WIND_VMIN
        vmax = WIND_VMAX

        colorbar_label = "TC wind speed (m/s)"

        cmap = plt.get_cmap("turbo").copy()

        ticks = np.arange(0, 71, 10)

    elif opt.variable == "tc_count":

        # Use the same count scale for all selected years.
        maximum_count = int(
            selected_tc_count.max(skipna=True).values
        )

        vmin = 0
        vmax = max(1, maximum_count)

        colorbar_label = "Number of tropical cyclones"

        cmap = plt.get_cmap("viridis").copy()

        ticks = np.linspace(
            vmin,
            vmax,
            min(8, vmax + 1),
            dtype=int
        )

    cmap.set_bad((0, 0, 0, 0))

    norm = colors.Normalize(
        vmin=vmin,
        vmax=vmax
    )

    variable_titles = {

        "wind_mean": "Mean TC Wind Speed",

        "wind_max": "Maximum TC Wind Speed",

        "wind_median": "Median TC Wind Speed",

        "tc_count": "TC Frequency"

    }

    # ============================================================
    # 7. DEFINE MAP DRAWING FUNCTION
    # ============================================================

    def draw_map(data, tc_count, title, output_file):

        data = np.asarray(data, dtype=float)
        tc_count = np.asarray(tc_count)

        # Cells without TCs are NaN.
        no_tc_mask = (
            (tc_count == 0)
            | (~np.isfinite(data))
        )

        plot_data = np.ma.masked_where(
            no_tc_mask,
            data
        )

        n_total = data.size
        n_valid = int((~no_tc_mask).sum())
        n_empty = n_total - n_valid

        print("\nGrid statistics:")
        print("Total cells:", n_total)
        print("Cells with TCs:", n_valid)
        print("Cells without TCs:", n_empty)

        # --------------------------------------------------------
        # Initialize map
        # --------------------------------------------------------

        fig = plt.figure(
            figsize=FIGURE_SIZE,
            dpi=DPI
        )

        ax = plt.axes(
            projection=ccrs.PlateCarree()
        )

        ax.set_extent(
            [WEST, EAST, SOUTH, NORTH],
            crs=ccrs.PlateCarree()
        )

        # --------------------------------------------------------
        # Background
        # --------------------------------------------------------

        ax.add_feature(
            cfeature.OCEAN,
            facecolor="#DCEEFF",
            zorder=0
        )

        ax.add_feature(
            cfeature.LAND,
            facecolor="#E8E8E8",
            zorder=0
        )

        # --------------------------------------------------------
        # Draw all grid cells
        # --------------------------------------------------------

        mesh = ax.pcolormesh(

            LON_EDGES,
            LAT_EDGES,

            plot_data,

            cmap=cmap,
            norm=norm,

            shading="flat",

            transform=ccrs.PlateCarree(),

            edgecolors="none",
            linewidth=0,

            zorder=1

        )

        # --------------------------------------------------------
        # Map features
        # --------------------------------------------------------

        ax.add_feature(
            cfeature.COASTLINE,
            linewidth=0.7,
            edgecolor="black",
            zorder=3
        )

        ax.add_feature(
            cfeature.BORDERS,
            linewidth=0.5,
            edgecolor="gray",
            linestyle="--",
            zorder=3
        )

        ax.add_feature(
            cfeature.LAKES,
            facecolor="#EAF3F8",
            edgecolor="gray",
            linewidth=0.3,
            zorder=3
        )

        gl = ax.gridlines(
            draw_labels=True,
            linewidth=0.5,
            color="gray",
            alpha=0.5,
            linestyle="--"
        )

        gl.top_labels = False
        gl.right_labels = False

        gl.xlabel_style = {"size": 9}
        gl.ylabel_style = {"size": 9}

        # --------------------------------------------------------
        # Colorbar
        # --------------------------------------------------------

        cbar = plt.colorbar(
            mesh,
            ax=ax,
            orientation="vertical",
            pad=0.025,
            shrink=0.78
        )

        cbar.set_label(
            colorbar_label,
            fontsize=11
        )

        cbar.set_ticks(ticks)

        # --------------------------------------------------------
        # Title
        # --------------------------------------------------------

        ax.set_title(
            title,
            fontsize=15,
            fontweight="bold",
            pad=15
        )

        # --------------------------------------------------------
        # Save
        # --------------------------------------------------------

        plt.savefig(
            output_file,
            dpi=300,
            bbox_inches="tight"
        )

        print("Saved:", output_file)

        plt.show()
        plt.close(fig)

    # ============================================================
    # 8. VISUALIZATION MODE
    # ============================================================

    if opt.mode == "mean":

        print(
            "\nCalculating period-average spatial distribution..."
        )

        # --------------------------------------------------------
        # Mean across years with valid TC data.
        #
        # Empty years/cells are ignored, not treated as zero.
        # --------------------------------------------------------

        period_data = selected.mean(
            dim="year",
            skipna=True
        ).values

        # For the period-level count, sum distinct annual
        # storm counts. This represents storm-year visits,
        # not necessarily unique storms across the full period.
        period_count = selected_tc_count.sum(
            dim="year"
        ).values

        output_file = (
            OUTPUT_DIR
            / (
                f"TC_tracks_{opt.variable}_"
                f"{opt.start_year}{opt.end_year}.png"
            )
        )

        title = (
            f"Western North Pacific Tropical Cyclone "
            f"Spatial Distribution\n"
            f"{opt.start_year}-{opt.end_year} | "
            f"{variable_titles[opt.variable]}\n"
            f"Mean across years | 1° × 1° Grid"
        )

        draw_map(
            period_data,
            period_count,
            title,
            output_file
        )

    elif opt.mode == "individual":

        print("\nGenerating individual annual maps...")

        for year in selected_years:

            print(f"\nProcessing {year}...")

            year_data = (
                ds[opt.variable]
                .sel(year=year)
                .values
            )

            year_count = (
                ds["tc_count"]
                .sel(year=year)
                .values
            )

            output_file = (
                OUTPUT_DIR
                / f"TC_tracks_{opt.variable}_{year}.png"
            )

            title = (
                f"Western North Pacific Tropical Cyclone "
                f"Spatial Distribution\n"
                f"{year} | "
                f"{variable_titles[opt.variable]}\n"
                f"Annual | 1° × 1° Grid"
            )

            draw_map(
                year_data,
                year_count,
                title,
                output_file
            )

    # ============================================================
    # 9. FINISH
    # ============================================================

    print("\n======================================")
    print("TC GRID VISUALIZATION COMPLETED")
    print("======================================")

    print("Selected period:", opt.start_year, "-", opt.end_year)
    print("Variable:", opt.variable)
    print("Mode:", opt.mode)
    print("Output directory:", OUTPUT_DIR)

    ds.close()

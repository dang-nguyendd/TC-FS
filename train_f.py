from pathlib import Path
import json
import random
import warnings

import numpy as np
import pandas as pd
import xarray as xr

import torch
from torch.utils.data import DataLoader, TensorDataset

from model.xlstm_model_f import PhysicsInformedxLSTM


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_FILE = Path("./.data/v04r01/IBTrACS.WP.19801984.nc")
OUTPUT_DIR = Path("./training_output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_VARIABLE = "cma_wind"
WIND_UNIT = "knots"  # cma_wind is supplied in knots
KNOT_TO_MS = 0.514444

TRAIN_YEARS = [1980, 1981, 1982, 1983]
TEST_YEARS = [1984]
VALIDATION_FRACTION = 0.15

# 12 past observations (72 h) -> 12 one-step-ahead targets (72 h).
# Input:  t0 ... t11
# Target: t1 ... t12
SEQUENCE_LENGTH = 12
PREDICTION_LENGTH = 12
INTERVAL_HOURS = 6
INTERVAL_SECONDS = INTERVAL_HOURS * 3600

# Sequential predictors. Pressure-level variables are expanded below.
TEMPERATURE_LEVELS = [850, 500, 250]
HUMIDITY_LEVELS = [925, 850, 500, 250]
VORTICITY_LEVELS = [850]

# Model
EMBEDDING_DIM = 128
NUM_BLOCKS = 3
NUM_HEADS = 4

# Training
BATCH_SIZE = 16
EPOCHS = 50
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-5
GRAD_CLIP = 1.0
PATIENCE = 15

# Power-dissipation loss parameters.
# These are baseline assumptions, not uniquely determined coefficients.
AIR_DENSITY = 1.1       # kg m-3
CD_LAND = 5.0e-3
CD_OCEAN = 1.5e-3
PD_SCALE = 1.0e-3
PD_WEIGHT = 1.0e-6     # tune by ablation on validation storms

SEED = 42
CHECKPOINT_FILE = OUTPUT_DIR / "best_physics_xlstm.pt"


# ============================================================
# 2. REPRODUCIBILITY AND DEVICE
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 72)
print("Physics-informed xLSTM training for TC post-landfall wind")
print("=" * 72)
print("Device:", DEVICE)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
print("Dataset:", DATA_FILE.resolve())

if not DATA_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_FILE.resolve()}")


# ============================================================
# 3. GENERAL HELPERS
# ============================================================

def get_2d_variable(ds, name, required=False):
    """Read a (storm, date_time) variable as float64."""
    if name not in ds:
        if required:
            raise KeyError(f"Required variable '{name}' is missing.")
        return None

    da = ds[name]
    if not {"storm", "date_time"}.issubset(da.dims):
        if required:
            raise ValueError(
                f"'{name}' must have storm and date_time dimensions; "
                f"found {da.dims}."
            )
        return None

    return (
        da.transpose("storm", "date_time")
        .values.astype(np.float64)
    )


def get_pressure_variable(ds, name, pressure_dim, levels):
    """Extract requested pressure levels into the last array dimension."""
    if name not in ds:
        raise KeyError(f"Required atmospheric variable '{name}' is missing.")

    da = ds[name]
    if pressure_dim not in da.dims:
        raise ValueError(
            f"'{name}' does not contain pressure dimension '{pressure_dim}'."
        )

    available = np.asarray(da[pressure_dim].values, dtype=float)
    arrays = []

    for level in levels:
        selected = available[np.argmin(np.abs(available - level))]
        if abs(selected - level) > 1.0:
            raise ValueError(
                f"Pressure level {level} hPa not found in '{name}'. "
                f"Available levels: {available.tolist()}"
            )

        values = (
            da.sel({pressure_dim: selected})
            .transpose("storm", "date_time")
            .values.astype(np.float64)
        )
        arrays.append(values)

    return np.stack(arrays, axis=-1)


def decode_text(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore").strip("\x00 ")
    return str(value)


def haversine_distance_m(lat1, lon1, lat2, lon2):
    radius = 6_371_000.0
    lat1, lon1, lat2, lon2 = np.radians([lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    )
    return 2.0 * radius * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def calculate_landfall_speed(lat_track, lon_track, index):
    """
    Estimate TC translation-speed magnitude at landfall.

    This is NOT the inland-normal component of motion. It is a track-speed
    proxy calculated from the adjacent 6-hourly track positions.
    """
    n = len(lat_track)

    if (
        0 < index < n - 1
        and np.isfinite(
            [lat_track[index - 1], lat_track[index + 1],
             lon_track[index - 1], lon_track[index + 1]]
        ).all()
    ):
        distance = haversine_distance_m(
            lat_track[index - 1], lon_track[index - 1],
            lat_track[index + 1], lon_track[index + 1]
        )
        elapsed = 2 * INTERVAL_SECONDS

    elif index < n - 1 and np.isfinite(
        [lat_track[index], lat_track[index + 1],
         lon_track[index], lon_track[index + 1]]
    ).all():
        distance = haversine_distance_m(
            lat_track[index], lon_track[index],
            lat_track[index + 1], lon_track[index + 1]
        )
        elapsed = INTERVAL_SECONDS

    elif index > 0 and np.isfinite(
        [lat_track[index - 1], lat_track[index],
         lon_track[index - 1], lon_track[index]]
    ).all():
        distance = haversine_distance_m(
            lat_track[index - 1], lon_track[index - 1],
            lat_track[index], lon_track[index]
        )
        elapsed = INTERVAL_SECONDS

    else:
        return np.nan

    return float(distance / elapsed)


def add_feature(feature_arrays, feature_names, name, values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(
            f"Feature '{name}' must have shape (storm, date_time); "
            f"received {values.shape}."
        )
    feature_arrays.append(values)
    feature_names.append(name)


def finite_median(values, axis=0):
    """Median that safely handles columns that are entirely missing."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        result = np.nanmedian(values, axis=axis)
    return np.where(np.isfinite(result), result, 0.0)


def impute(values, medians):
    return np.where(np.isfinite(values), values, medians)


def safe_standard_deviation(values):
    std = np.std(values, axis=0)
    std[~np.isfinite(std) | (std < 1e-8)] = 1.0
    return std


# ============================================================
# 4. LOAD NETCDF
# ============================================================

print("\nOpening NetCDF...")
ds = xr.open_dataset(DATA_FILE, decode_times=True)

print("\n" + "=" * 60)
print("DATASET YEAR DIAGNOSTICS")
print("=" * 60)

print("Season values:")
print(np.unique(ds["season"].values))

print("\nStorm IDs and seasons:")
for i in range(ds.sizes["storm"]):
    sid = str(ds["sid"].values[i])
    season = ds["season"].values[i]
    print(f"{sid}: {season}")

print("\nValid timestamp years:")
years = pd.to_datetime(ds["time"].values.ravel())
years = years[~pd.isna(years)]
print(np.unique(years.year, return_counts=True))

required_dimensions = {"storm", "date_time"}
if not required_dimensions.issubset(ds.dims):
    raise ValueError(
        f"Expected dimensions {required_dimensions}; found {dict(ds.sizes)}"
    )

for variable in ["time", "sid", "landfall", TARGET_VARIABLE]:
    if variable not in ds:
        raise KeyError(f"Required dataset variable/coordinate '{variable}' missing.")

print("Dataset dimensions:", dict(ds.sizes))
print("Target:", TARGET_VARIABLE)
print("Target units attribute:", ds[TARGET_VARIABLE].attrs.get("units", "not specified"))

time_values = (
    ds["time"].transpose("storm", "date_time").values
)
time_values = np.asarray(time_values)

# Prefer CMA positions because the target intensity is cma_wind.
# Fall back to lat/lon coordinates if CMA positions are unavailable.
track_lat = get_2d_variable(ds, "cma_lat")
track_lon = get_2d_variable(ds, "cma_lon")
if track_lat is None or track_lon is None:
    track_lat = get_2d_variable(ds, "lat", required=True)
    track_lon = get_2d_variable(ds, "lon", required=True)

wind_native = get_2d_variable(ds, TARGET_VARIABLE, required=True)
if WIND_UNIT.lower() in {"knot", "knots", "kt", "kts"}:
    wind_ms = wind_native * KNOT_TO_MS
elif WIND_UNIT.lower() in {"m/s", "ms-1", "m s-1"}:
    wind_ms = wind_native.copy()
else:
    raise ValueError(f"Unsupported WIND_UNIT: {WIND_UNIT}")

landfall_flag = get_2d_variable(ds, "landfall", required=True)


# ============================================================
# 5. EXTRACT PRESSURE-LEVEL FEATURES
# ============================================================

print("\nExtracting pressure-level atmospheric variables...")

temperature = get_pressure_variable(
    ds, "era5_temperature", "era5_temperature_pressure_level",
    TEMPERATURE_LEVELS
)
humidity = get_pressure_variable(
    ds, "era5_humidity", "era5_humidity_pressure_level",
    HUMIDITY_LEVELS
)
vorticity = get_pressure_variable(
    ds, "era5_vorticity", "era5_vorticity_pressure_level",
    VORTICITY_LEVELS
)


# ============================================================
# 6. BUILD SEQUENTIAL INPUT FEATURES
# ============================================================

feature_arrays = []
feature_names = []

for i, level in enumerate(TEMPERATURE_LEVELS):
    add_feature(
        feature_arrays, feature_names,
        f"temperature_{level}hPa", temperature[:, :, i]
    )

for i, level in enumerate(HUMIDITY_LEVELS):
    add_feature(
        feature_arrays, feature_names,
        f"humidity_{level}hPa", humidity[:, :, i]
    )

for i, level in enumerate(VORTICITY_LEVELS):
    add_feature(
        feature_arrays, feature_names,
        f"vorticity_{level}hPa", vorticity[:, :, i]
    )

# Include past/present intensity as an autoregressive input.
# Targets are shifted one time step forward, so this is not the target
# at the same forecast timestamp.
add_feature(
    feature_arrays, feature_names,
    "historical_cma_wind_ms", wind_ms
)

# Scalar atmospheric predictors.
for name in ["era5_mste", "era5_vws"]:
    values = get_2d_variable(ds, name, required=(name == "era5_mste"))
    if values is not None:
        add_feature(feature_arrays, feature_names, name, values)

# Track and TC predictors.
for name, values in [
    ("cma_pressure", get_2d_variable(ds, "cma_pres")),
    ("latitude", track_lat),
    ("longitude", track_lon),
    ("distance_to_land", get_2d_variable(ds, "dist2land")),
]:
    if values is not None:
        add_feature(feature_arrays, feature_names, name, values)

# Continuous land-surface predictors. Categorical tvh/tvl/slt are excluded.
LAND_FEATURE_NAMES = [
    "era5_lsm", "era5_th", "era5_cl", "era5_dl",
    "era5_cvh", "era5_cvl"
]
land_data = {}

for name in LAND_FEATURE_NAMES:
    values = get_2d_variable(ds, name)
    if values is not None:
        land_data[name] = values
        add_feature(feature_arrays, feature_names, name, values)

# Physics MLP variables must exist.
for name in ["era5_th", "era5_cl", "era5_lsm"]:
    if name not in land_data:
        raise KeyError(
            f"Physics input '{name}' is required but is missing or has "
            "unexpected dimensions."
        )

mste = get_2d_variable(ds, "era5_mste", required=True)
terrain = land_data["era5_th"]
lake_cover = land_data["era5_cl"]
land_fraction = land_data["era5_lsm"]

X_raw = np.stack(feature_arrays, axis=-1)

print("\nSequential input features:")
for name in feature_names:
    print("  ", name)
print("Sequential feature array:", X_raw.shape)
print("Physics inputs: landfall speed proxy, era5_mste, era5_th, "
      "era5_cl, era5_lsm, hours since landfall")

print("\nRelevant variable attributes:")
for name in ["era5_mste", "era5_th", "era5_cl", "era5_lsm",
             "era5_temperature", "era5_humidity", "era5_vorticity",
             "era5_vws", TARGET_VARIABLE]:
    if name in ds:
        print(
            f"  {name}: units={ds[name].attrs.get('units', 'not specified')}; "
            f"long_name={ds[name].attrs.get('long_name', 'not specified')}"
        )


# ============================================================
# 7. IDENTIFY LAND-FALLING STORMS AND BUILD RECORDS
# ============================================================

print("\nIdentifying landfall times...")
storm_ids = ds["sid"].values
records = []

for storm_index in range(ds.sizes["storm"]):
    sid = decode_text(storm_ids[storm_index])

    storm_time = pd.to_datetime(time_values[storm_index])
    storm_lat = track_lat[storm_index]
    storm_lon = track_lon[storm_index]
    storm_landfall = landfall_flag[storm_index]

    # Assumption: landfall is encoded as a positive flag at the landfall
    # observation. If your file uses a different convention, adjust here.
    lf_indices = np.where(
        np.isfinite(storm_landfall) & (storm_landfall > 0.5)
    )[0]

    if len(lf_indices) == 0:
        print(f"Skipping {sid}: no positive landfall flag.")
        continue

    landfall_index = int(lf_indices[0])
    landfall_time = storm_time[landfall_index]

    if pd.isna(landfall_time):
        print(f"Skipping {sid}: landfall timestamp is invalid.")
        continue

    landfall_year = int(landfall_time.year)
    if landfall_year not in TRAIN_YEARS + TEST_YEARS:
        continue

    speed_at_landfall = calculate_landfall_speed(
        storm_lat, storm_lon, landfall_index
    )
    if not np.isfinite(speed_at_landfall):
        print(f"Skipping {sid}: cannot estimate track speed at landfall.")
        continue

    hours_since_landfall = (
        (storm_time - landfall_time).total_seconds() / 3600.0
    ).astype(np.float64)

    # The training windows begin at/after landfall. Pre-landfall negative
    # elapsed times will not be used in generated windows.
    physics = np.stack(
        [
            np.full(len(storm_time), speed_at_landfall, dtype=np.float64),
            mste[storm_index],
            terrain[storm_index],
            lake_cover[storm_index],
            land_fraction[storm_index],
            hours_since_landfall,
        ],
        axis=-1,
    )

    records.append({
        "sid": sid,
        "year": landfall_year,
        "time": storm_time,
        "landfall_index": landfall_index,
        "X": X_raw[storm_index],
        "physics": physics,
        "wind": wind_ms[storm_index],
        "land_fraction": land_fraction[storm_index],
    })

    print(
        f"{sid}: landfall={landfall_time}, year={landfall_year}, "
        f"track-speed proxy={speed_at_landfall:.2f} m/s"
    )

ds.close()

if not records:
    raise RuntimeError(
        "No usable landfalling storms found. Check the landfall flag "
        "encoding, dates, and selected years."
    )

print("\nUsable storms:", len(records))


# ============================================================
# 8. STORM-LEVEL TRAIN / VALIDATION / TEST SPLIT
# ============================================================

training_records = [r for r in records if r["year"] in TRAIN_YEARS]
testing_records = [r for r in records if r["year"] in TEST_YEARS]

if len(training_records) < 2:
    raise RuntimeError(
        f"Only {len(training_records)} training storms found. "
        "At least two are needed for a storm-level validation split."
    )
if not testing_records:
    raise RuntimeError(
        f"No test storms found in {TEST_YEARS}. Check the dataset years."
    )

rng = np.random.default_rng(SEED)
permutation = rng.permutation(len(training_records))

n_validation = max(
    1, int(round(len(training_records) * VALIDATION_FRACTION))
)
n_validation = min(n_validation, len(training_records) - 1)

validation_indices = set(permutation[:n_validation].tolist())

validation_records = [
    r for i, r in enumerate(training_records) if i in validation_indices
]
fit_records = [
    r for i, r in enumerate(training_records) if i not in validation_indices
]

print("\nStorm-level split:")
print("  Fit storms:", len(fit_records))
print("  Validation storms:", len(validation_records))
print("  Test storms:", len(testing_records))


# ============================================================
# 9. FIT NORMALIZATION ON FIT STORMS ONLY
# ============================================================

def collect_post_landfall(records_subset, key):
    arrays = [
        r[key][r["landfall_index"]:]
        for r in records_subset
        if len(r[key][r["landfall_index"]:])
    ]
    if not arrays:
        raise RuntimeError("No post-landfall samples available for normalization.")
    return np.concatenate(arrays, axis=0)


X_fit_raw = collect_post_landfall(fit_records, "X")
P_fit_raw = collect_post_landfall(fit_records, "physics")

X_median = finite_median(X_fit_raw, axis=0)
P_median = finite_median(P_fit_raw, axis=0)

X_fit_imputed = impute(X_fit_raw, X_median)
P_fit_imputed = impute(P_fit_raw, P_median)

X_mean = X_fit_imputed.mean(axis=0)
X_std = safe_standard_deviation(X_fit_imputed)

P_mean = P_fit_imputed.mean(axis=0)
P_std = safe_standard_deviation(P_fit_imputed)


def normalize_X(values):
    values = impute(values, X_median)
    return ((values - X_mean) / X_std).astype(np.float32)


def normalize_physics(values):
    values = impute(values, P_median)
    return ((values - P_mean) / P_std).astype(np.float32)


# ============================================================
# 10. CREATE SLIDING WINDOWS
# ============================================================

def make_windows(records_subset, split_name):
    all_X, all_P, all_Y, all_LSM, metadata = [], [], [], [], []

    # 12 input timestamps and one additional timestamp for the final target.
    # Input indices:  start ... start+11
    # Target indices: start+1 ... start+12
    required_timestamps = SEQUENCE_LENGTH + 1

    for r in records_subset:
        times = r["time"]
        raw_x = r["X"]
        raw_p = r["physics"]
        raw_y = r["wind"]
        raw_lsm = r["land_fraction"]
        lf = r["landfall_index"]
        n = len(times)

        last_start = n - required_timestamps
        if last_start < lf:
            continue

        for start in range(lf, last_start + 1):
            end_exclusive = start + required_timestamps
            window_times = times[start:end_exclusive]

            if pd.isna(window_times).any():
                continue

            deltas = np.diff(window_times.values)
            expected = np.timedelta64(INTERVAL_HOURS, "h")
            if not np.all(deltas == expected):
                continue

            input_indices = np.arange(start, start + SEQUENCE_LENGTH)
            target_indices = np.arange(
                start + 1, start + SEQUENCE_LENGTH + 1
            )

            x = raw_x[input_indices]
            p = raw_p[target_indices]
            y = raw_y[target_indices]
            lsm = raw_lsm[target_indices]

            # Never impute target values. Invalid target windows are dropped.
            if not np.isfinite(y).all():
                continue

            # Require enough observed input/physics data to make the window
            # meaningful; remaining individual missing values are imputed.
            if not np.isfinite(x).any() or not np.isfinite(p).any():
                continue

            x_norm = normalize_X(x)
            p_norm = normalize_physics(p)

            # Keep raw land fraction for the PD coefficient calculation.
            # Missing LSM is imputed from the fit-storm median and clipped.
            lsm_fill = P_median[4]
            lsm = np.where(np.isfinite(lsm), lsm, lsm_fill)
            lsm = np.clip(lsm, 0.0, 1.0).astype(np.float32)

            all_X.append(x_norm)
            all_P.append(p_norm)
            all_Y.append(y.astype(np.float32))
            all_LSM.append(lsm)

            metadata.append({
                "sid": r["sid"],
                "year": r["year"],
                "input_start": str(times[start]),
                "target_times": [str(t) for t in times[target_indices]],
            })

    if not all_X:
        raise RuntimeError(
            f"No valid windows generated for {split_name}. "
            "Check landfall flags, missing data, and 6-hourly timestamps."
        )

    X_array = np.stack(all_X)
    P_array = np.stack(all_P)
    Y_array = np.stack(all_Y)
    LSM_array = np.stack(all_LSM)

    print(
        f"{split_name}: X={X_array.shape}, P={P_array.shape}, "
        f"Y={Y_array.shape}, LSM={LSM_array.shape}"
    )
    return X_array, P_array, Y_array, LSM_array, metadata


X_train, P_train, Y_train, LSM_train, meta_train = make_windows(
    fit_records, "Training"
)
X_val, P_val, Y_val, LSM_val, meta_val = make_windows(
    validation_records, "Validation"
)
X_test, P_test, Y_test, LSM_test, meta_test = make_windows(
    testing_records, "Testing"
)


# ============================================================
# 11. DATA LOADERS
# ============================================================

def make_loader(X, P, Y, LSM, shuffle):
    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(P, dtype=torch.float32),
        torch.tensor(Y, dtype=torch.float32),
        torch.tensor(LSM, dtype=torch.float32),
    )
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )


train_loader = make_loader(X_train, P_train, Y_train, LSM_train, True)
val_loader = make_loader(X_val, P_val, Y_val, LSM_val, False)
test_loader = make_loader(X_test, P_test, Y_test, LSM_test, False)


# ============================================================
# 12. INITIALIZE MODEL
# ============================================================

model = PhysicsInformedxLSTM(
    input_features=X_train.shape[-1],
    physics_features=6,
    embedding_dim=EMBEDDING_DIM,
    num_blocks=NUM_BLOCKS,
    num_heads=NUM_HEADS,
    context_length=SEQUENCE_LENGTH,
).to(DEVICE)

print("\nModel input feature count:", X_train.shape[-1])
print("Model parameter count:", sum(p.numel() for p in model.parameters()))


# ============================================================
# 13. POWER-DISSIPATION LOSS
# ============================================================

def calculate_losses(prediction, observed, land_fraction):
    """
    Statistical loss: MAE in m/s.
    PD term: mean absolute six-hour interval PD discrepancy.

    The simplified PD term omits the radial integration in the paper's
    full power-dissipation definition. It is a per-unit-area proxy.
    """
    loss_mae = torch.mean(torch.abs(prediction - observed))

    # Fractional land mask: 1 = land, 0 = ocean.
    cd = (
        CD_LAND * land_fraction
        + CD_OCEAN * (1.0 - land_fraction)
    )

    pd_difference = (
        AIR_DENSITY
        * cd
        * (prediction.pow(3) - observed.pow(3))
        * INTERVAL_SECONDS
    )

    # Average across batch and 12 six-hour forecast intervals.
    loss_pd = PD_SCALE * torch.mean(torch.abs(pd_difference))

    total_loss = loss_mae + PD_WEIGHT * loss_pd
    return total_loss, loss_mae, loss_pd


# ============================================================
# 14. OPTIMIZER AND SCHEDULER
# ============================================================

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


# ============================================================
# 15. TRAIN / VALIDATION EPOCH
# ============================================================

def run_epoch(loader, training):
    model.train(training)

    losses, maes, pds = [], [], []

    for Xb, Pb, Yb, LSMb in loader:
        Xb = Xb.to(DEVICE, non_blocking=True)
        Pb = Pb.to(DEVICE, non_blocking=True)
        Yb = Yb.to(DEVICE, non_blocking=True)
        LSMb = LSMb.to(DEVICE, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            output = model(Xb, Pb)
            prediction = output["prediction"]

            if prediction.shape != Yb.shape:
                raise RuntimeError(
                    f"Model output shape {tuple(prediction.shape)} does not "
                    f"match target shape {tuple(Yb.shape)}. The model must "
                    "return 12 forecast values for each 12-step input."
                )

            loss, loss_mae, loss_pd = calculate_losses(
                prediction, Yb, LSMb
            )

            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), GRAD_CLIP
                )
                optimizer.step()

        losses.append(float(loss.detach().cpu()))
        maes.append(float(loss_mae.detach().cpu()))
        pds.append(float(loss_pd.detach().cpu()))

    return {
        "loss": float(np.mean(losses)),
        "mae": float(np.mean(maes)),
        "pd": float(np.mean(pds)),
    }


# ============================================================
# 16. TRAINING LOOP
# ============================================================

best_val_loss = float("inf")
epochs_without_improvement = 0
history = []

print("\nStarting training...\n")

for epoch in range(1, EPOCHS + 1):
    train_metrics = run_epoch(train_loader, training=True)
    val_metrics = run_epoch(val_loader, training=False)

    scheduler.step(val_metrics["loss"])
    current_lr = optimizer.param_groups[0]["lr"]

    row = {
        "epoch": epoch,
        "train_loss": train_metrics["loss"],
        "train_mae_ms": train_metrics["mae"],
        "train_pd": train_metrics["pd"],
        "val_loss": val_metrics["loss"],
        "val_mae_ms": val_metrics["mae"],
        "val_pd": val_metrics["pd"],
        "learning_rate": current_lr,
    }
    history.append(row)

    print(
        f"Epoch {epoch:03d}/{EPOCHS} | "
        f"Train loss={train_metrics['loss']:.6f} "
        f"MAE={train_metrics['mae']:.4f} m/s "
        f"PD={train_metrics['pd']:.4f} | "
        f"Val loss={val_metrics['loss']:.6f} "
        f"MAE={val_metrics['mae']:.4f} m/s | "
        f"LR={current_lr:.2e}"
    )

    if val_metrics["loss"] < best_val_loss:
        best_val_loss = val_metrics["loss"]
        epochs_without_improvement = 0

        torch.save({
            "model_state_dict": model.state_dict(),
            "input_features": int(X_train.shape[-1]),
            "feature_names": feature_names,
            "physics_features": [
                "landfall_translation_speed_proxy_m_s",
                "era5_mste_850hpa",
                "era5_th_terrain",
                "era5_cl_lake_cover",
                "era5_lsm_land_fraction",
                "hours_since_landfall",
            ],
            "X_mean": X_mean,
            "X_std": X_std,
            "X_median": X_median,
            "P_mean": P_mean,
            "P_std": P_std,
            "P_median": P_median,
            "train_years": TRAIN_YEARS,
            "test_years": TEST_YEARS,
            "sequence_length": SEQUENCE_LENGTH,
            "prediction_length": PREDICTION_LENGTH,
            "observation_interval_hours": INTERVAL_HOURS,
            "cd_land": CD_LAND,
            "cd_ocean": CD_OCEAN,
            "air_density": AIR_DENSITY,
            "pd_scale": PD_SCALE,
            "pd_weight": PD_WEIGHT,
            "wind_unit_original": WIND_UNIT,
            "wind_unit_model": "m/s",
        }, CHECKPOINT_FILE)

        print("  Saved best checkpoint:", CHECKPOINT_FILE)
    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        print("\nEarly stopping.")
        break


# ============================================================
# 17. SAVE TRAINING HISTORY
# ============================================================

history_file = OUTPUT_DIR / "training_history.csv"
pd.DataFrame(history).to_csv(history_file, index=False)
print("\nTraining history saved:", history_file)


# ============================================================
# 18. LOAD BEST MODEL AND TEST
# ============================================================

if not CHECKPOINT_FILE.exists():
    raise FileNotFoundError("Best checkpoint was not created.")

checkpoint = torch.load(
    CHECKPOINT_FILE,
    map_location=DEVICE,
    weights_only=False,
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

predictions, observations = [], []
base_predictions, attenuation_values = [], []

with torch.no_grad():
    for Xb, Pb, Yb, LSMb in test_loader:
        Xb = Xb.to(DEVICE, non_blocking=True)
        Pb = Pb.to(DEVICE, non_blocking=True)

        output = model(Xb, Pb)

        predictions.append(output["prediction"].cpu().numpy())
        base_predictions.append(output["base_wind"].cpu().numpy())
        attenuation_values.append(output["attenuation"].cpu().numpy())
        observations.append(Yb.numpy())

predictions = np.concatenate(predictions, axis=0)
observations = np.concatenate(observations, axis=0)
base_predictions = np.concatenate(base_predictions, axis=0)
attenuation_values = np.concatenate(attenuation_values, axis=0)

if predictions.shape != observations.shape:
    raise RuntimeError(
        f"Test prediction shape {predictions.shape} != "
        f"observation shape {observations.shape}"
    )

error = predictions.ravel() - observations.ravel()
test_mae = float(np.mean(np.abs(error)))
test_rmse = float(np.sqrt(np.mean(error ** 2)))

if np.std(predictions) > 0 and np.std(observations) > 0:
    correlation = float(np.corrcoef(
        predictions.ravel(), observations.ravel()
    )[0, 1])
else:
    correlation = float("nan")

test_mae_knots = test_mae / KNOT_TO_MS
test_rmse_knots = test_rmse / KNOT_TO_MS

print("\n" + "=" * 72)
print("TEST RESULTS")
print("=" * 72)
print(f"MAE:  {test_mae:.3f} m/s ({test_mae_knots:.3f} kt)")
print(f"RMSE: {test_rmse:.3f} m/s ({test_rmse_knots:.3f} kt)")
print(f"Correlation: {correlation:.4f}")


# ============================================================
# 19. SAVE TEST PREDICTIONS
# ============================================================

prediction_rows = []

for i, meta in enumerate(meta_test):
    for j in range(PREDICTION_LENGTH):
        prediction_rows.append({
            "sid": meta["sid"],
            "landfall_year": meta["year"],
            "input_start": meta["input_start"],
            "target_time": meta["target_times"][j],
            "forecast_step": j + 1,
            "lead_time_hours": (j + 1) * INTERVAL_HOURS,
            "observed_wind_ms": float(observations[i, j]),
            "predicted_wind_ms": float(predictions[i, j]),
            "observed_wind_knots": float(
                observations[i, j] / KNOT_TO_MS
            ),
            "predicted_wind_knots": float(
                predictions[i, j] / KNOT_TO_MS
            ),
            "base_wind_ms": float(base_predictions[i, j]),
            "attenuation": float(attenuation_values[i, j]),
        })

prediction_file = OUTPUT_DIR / "test_predictions_1984.csv"
pd.DataFrame(prediction_rows).to_csv(prediction_file, index=False)


# ============================================================
# 20. SAVE EVALUATION SUMMARY
# ============================================================

summary = {
    "training_years": TRAIN_YEARS,
    "testing_years": TEST_YEARS,
    "fit_storms": len(fit_records),
    "validation_storms": len(validation_records),
    "test_storms": len(testing_records),
    "training_windows": int(len(X_train)),
    "validation_windows": int(len(X_val)),
    "test_windows": int(len(X_test)),
    "sequential_features": feature_names,
    "sequence_length": SEQUENCE_LENGTH,
    "prediction_length": PREDICTION_LENGTH,
    "observation_interval_hours": INTERVAL_HOURS,
    "target_variable": TARGET_VARIABLE,
    "target_original_units": WIND_UNIT,
    "target_model_units": "m/s",
    "test_mae_ms": test_mae,
    "test_rmse_ms": test_rmse,
    "test_mae_knots": test_mae_knots,
    "test_rmse_knots": test_rmse_knots,
    "test_correlation": correlation,
    "cd_land": CD_LAND,
    "cd_ocean": CD_OCEAN,
    "air_density_kg_m3": AIR_DENSITY,
    "pd_scale": PD_SCALE,
    "pd_weight": PD_WEIGHT,
    "landfall_speed_definition": (
        "Track translation-speed magnitude at landfall, not projected "
        "onto the inland direction."
    ),
    "landfall_flag_assumption": (
        "First time index where landfall > 0.5 is treated as landfall."
    ),
    "window_alignment": (
        "Input t0..t11; target t1..t12; 6-hourly one-step-ahead alignment."
    ),
    "pd_loss_note": (
        "Simplified per-unit-area six-hour PD discrepancy; the full radial "
        "integration in the paper is not represented."
    ),
}

summary_file = OUTPUT_DIR / "evaluation_summary.json"
with open(summary_file, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4, allow_nan=True)

print("\nSaved outputs:")
print("  Checkpoint:", CHECKPOINT_FILE)
print("  Training history:", history_file)
print("  Test predictions:", prediction_file)
print("  Evaluation summary:", summary_file)
print("\nTraining and evaluation completed.")

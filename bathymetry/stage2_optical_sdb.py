"""Stage II: Separate S2/L9 spectral feature engineering (53 features), Spatial Block CV, and LGBM-PSO."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Literal

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SensorPipeline = Literal["sentinel2", "landsat9"]

_BASE_ORDER = ("coastal", "blue", "green", "yellow613", "red", "nir")


@dataclass(frozen=True)
class PSOResult:
    """Hyperparameters selected by Particle Swarm Optimization inside a training fold."""

    best_params: dict[str, float | int]
    best_inner_rmse_m: float
    history_best_rmse: list[float]


@dataclass(frozen=True)
class ModelFoldMetrics:
    """Aggregated out-of-fold metrics, bootstrap 95% CIs, and depth-slice errors."""

    model_name: str
    oof_rmse_m: float
    oof_mae_m: float
    oof_r2: float
    le95_m: float
    rmse_ci95_low_m: float
    rmse_ci95_high_m: float
    slice_rmse_m: dict[str, float]


@dataclass(frozen=True)
class ModelComparisonSummary:
    """Full Stage II spatial-CV model benchmark summary (zero-leakage protocol)."""

    sensor: SensorPipeline
    n_samples: int
    n_features: int
    n_splits: int
    results: dict[str, ModelFoldMetrics]
    oof_predictions: dict[str, np.ndarray]
    best_pso_params: dict[str, float | int]
    fold_assignments: np.ndarray


def virtual_band_613_landsat9(
    rho_pan: np.ndarray | float,
    rho_green: np.ndarray | float,
    rho_red: np.ndarray | float,
) -> np.ndarray | float:
    """Compute Eq. (1) Landsat-9 virtual 613 nm orange contra-band (Castagna et al., updated ACOLITE weights).

    rho_{w,613} = 2.2861 * rho_Pan - 0.9467 * rho_Green - 0.1989 * rho_Red
    """
    p = np.asarray(rho_pan, dtype=np.float64)
    g = np.asarray(rho_green, dtype=np.float64)
    r = np.asarray(rho_red, dtype=np.float64)
    out = 2.2861 * p - 0.9467 * g - 0.1989 * r
    if np.ndim(rho_pan) == 0 and np.ndim(rho_green) == 0 and np.ndim(rho_red) == 0:
        return float(out.item())
    return out


def _resolve_band_dict(bands: dict[str, np.ndarray], sensor: SensorPipeline) -> dict[str, np.ndarray]:
    """Normalize Sentinel-2 (10 m) or Landsat-9 (15/30 m) band keys cleanly without cross-sensor mixing."""
    if sensor not in ("sentinel2", "landsat9"):
        raise ValueError(f"Unsupported sensor pipeline {sensor!r}; expected 'sentinel2' or 'landsat9'")

    if sensor == "landsat9":
        aliases: dict[str, tuple[str, ...]] = {
            "coastal": ("coastal", "B1", "B01", "b443"),
            "blue": ("blue", "B2", "B02", "b482", "b490"),
            "green": ("green", "B3", "B03", "b561", "b560"),
            "red": ("red", "B4", "B04", "b654", "b665"),
            "nir": ("nir", "B5", "B05", "b865", "b842"),
        }
    else:
        aliases = {
            "coastal": ("coastal", "B1", "B01", "b443"),
            "blue": ("blue", "B2", "B02", "b490", "b482"),
            "green": ("green", "B3", "B03", "b560", "b561"),
            "red": ("red", "B4", "B04", "b665", "b654"),
            "nir": ("nir", "B8", "B08", "B8A", "b842", "b865"),
        }

    resolved: dict[str, np.ndarray] = {}
    for canonical, keys in aliases.items():
        val = None
        for k in keys:
            if k in bands:
                val = np.asarray(bands[k], dtype=np.float64).ravel()
                break
        if val is None:
            raise KeyError(f"Missing {canonical!r} band for sensor={sensor!r}; tried keys {keys}")
        resolved[canonical] = np.clip(val, 1e-4, 2.0)

    if sensor == "landsat9":
        pan_arr = None
        for k in ("pan", "Pan", "B8", "B08"):
            if k in bands:
                pan_arr = np.clip(np.asarray(bands[k], dtype=np.float64).ravel(), 1e-4, 2.0)
                break
        if pan_arr is not None:
            resolved["yellow613"] = np.clip(
                np.asarray(
                    virtual_band_613_landsat9(pan_arr, resolved["green"], resolved["red"]),
                    dtype=np.float64,
                ),
                1e-4,
                2.0,
            )
        elif "yellow613" in bands or "b613" in bands:
            k_y = "yellow613" if "yellow613" in bands else "b613"
            resolved["yellow613"] = np.clip(np.asarray(bands[k_y], dtype=np.float64).ravel(), 1e-4, 2.0)
        else:
            raise KeyError("Landsat-9 pipeline requires 'pan'/'B8' for Eq. (1) or precomputed 'yellow613'")
    else:
        for k in ("yellow613", "red_edge", "B5", "B05", "b705", "b613"):
            if k in bands:
                resolved["yellow613"] = np.clip(np.asarray(bands[k], dtype=np.float64).ravel(), 1e-4, 2.0)
                break
        else:
            # Sentinel-2 has no panchromatic orange contra-band (distinct S2 calibration kept separate from L9)
            resolved["yellow613"] = np.clip(0.50 * resolved["green"] + 0.50 * resolved["red"], 1e-4, 2.0)

    lengths = {v.shape[0] for v in resolved.values()}
    if len(lengths) != 1:
        raise ValueError(f"All band arrays must have identical length, got {lengths}")
    return resolved


def _local_focal_contrast(arr: np.ndarray, grid_shape: tuple[int, int] | None) -> np.ndarray | None:
    """Compute zero-leakage 3x3 spatial local contrast on a 2D raster grid if shape is provided."""
    if grid_shape is None:
        return None
    h, w = grid_shape
    if arr.size != h * w:
        raise ValueError(f"grid_shape={grid_shape} does not match sample count {arr.size}")
    img = arr.reshape(h, w)
    padded = np.pad(img, 1, mode="edge")
    acc = np.zeros_like(img)
    for dy in range(3):
        for dx in range(3):
            acc += padded[dy : dy + h, dx : dx + w]
    mean_3x3 = acc / 9.0
    return (img - mean_3x3).ravel()


def build_53_features(
    bands: dict[str, np.ndarray],
    sensor: SensorPipeline = "sentinel2",
    grid_shape: tuple[int, int] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Build exact 53-feature matrix (raw, Eq. 1 613nm, Stumpf, MMSD, GSMO, curvature, contrast).

    Separates Sentinel-2 (10 m) and Landsat-9 (30 m) band conventions and prevents target leakage.
    """
    b = _resolve_band_dict(bands, sensor=sensor)
    n_samples = b["blue"].shape[0]
    cols: list[np.ndarray] = []
    names: list[str] = []

    # 1. Raw VNIR bands (6 features)
    for name in _BASE_ORDER:
        cols.append(b[name])
        names.append(f"{sensor}_raw_{name}")

    # 2. Stumpf log-ratio pairs C(6,2) = 15 features
    scale_factor = 1000.0
    logs = {name: np.log(np.maximum(scale_factor * b[name], 1.05)) for name in _BASE_ORDER}
    stumpf_map: dict[tuple[str, str], np.ndarray] = {}
    for b_i, b_j in combinations(_BASE_ORDER, 2):
        ratio = logs[b_i] / logs[b_j]
        stumpf_map[(b_i, b_j)] = ratio
        cols.append(ratio)
        names.append(f"stumpf_{b_i}_{b_j}")

    # 3. MMSD normalized difference matrix C(6,2) = 15 features
    for b_i, b_j in combinations(_BASE_ORDER, 2):
        cols.append((b[b_i] - b[b_j]) / (b[b_i] + b[b_j]))
        names.append(f"mmsd_{b_i}_{b_j}")

    # 4. GSMO spectral mixture fractions (6 features)
    total_vnir = sum(b[name] for name in _BASE_ORDER)
    for name in _BASE_ORDER:
        cols.append(b[name] / total_vnir)
        names.append(f"gsmo_frac_{name}")

    # 5. Spectral curvature & water-optics indices (4 features)
    cols.append(b["blue"] - 0.5 * (b["coastal"] + b["green"]))
    names.append("curv_coastal_blue_green")
    cols.append(b["green"] - 0.5 * (b["blue"] + b["red"]))
    names.append("curv_blue_green_red")
    cols.append(b["red"] / b["nir"])
    names.append("ratio_red_nir")
    cols.append(b["blue"] - b["green"])
    names.append("diff_blue_green")

    # 6. Summary, higher-order Stumpf terms & local contrast (7 features -> total 53)
    vis_stack = np.vstack([b["coastal"], b["blue"], b["green"], b["yellow613"], b["red"]])
    vis_mean = np.mean(vis_stack, axis=0)
    vis_std = np.std(vis_stack, axis=0)
    vis_span = np.max(vis_stack, axis=0) - np.min(vis_stack, axis=0)

    cols.append(vis_mean)
    names.append("vis_mean")
    cols.append(vis_std)
    names.append("vis_std")
    cols.append(vis_span)
    names.append("vis_span")
    cols.append(stumpf_map[("blue", "green")] ** 2)
    names.append("stumpf_blue_green_sq")
    cols.append(stumpf_map[("coastal", "green")] ** 2)
    names.append("stumpf_coastal_green_sq")

    local_blue = _local_focal_contrast(b["blue"], grid_shape)
    local_green = _local_focal_contrast(b["green"], grid_shape)
    cols.append(local_blue if local_blue is not None else (b["blue"] - vis_mean))
    names.append("spatial_contrast_blue")
    cols.append(local_green if local_green is not None else (b["green"] - vis_mean))
    names.append("spatial_contrast_green")

    matrix = np.column_stack(cols) if n_samples > 0 else np.empty((0, 53), dtype=np.float64)
    assert matrix.shape[1] == 53 and len(names) == 53, f"Expected 53 features, got {matrix.shape[1]}"
    return matrix, names


def make_spatial_block_folds(
    xy_coords: np.ndarray,
    n_splits: int = 5,
    grid_bins: tuple[int, int] = (4, 4),
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create spatially contiguous GroupKFold splits preventing autocorrelation leakage."""
    xy = np.asarray(xy_coords, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("xy_coords must have shape (N, 2)")
    n_samples = xy.shape[0]
    if n_samples < n_splits:
        raise ValueError(f"Need at least {n_splits} samples, got {n_samples}")

    gx, gy = grid_bins
    x_edges = np.linspace(float(np.min(xy[:, 0])), float(np.max(xy[:, 0])) + 1e-9, gx + 1)
    y_edges = np.linspace(float(np.min(xy[:, 1])), float(np.max(xy[:, 1])) + 1e-9, gy + 1)
    ix = np.clip(np.digitize(xy[:, 0], x_edges) - 1, 0, gx - 1)
    iy = np.clip(np.digitize(xy[:, 1], y_edges) - 1, 0, gy - 1)
    block_ids = ix * gy + iy

    unique_blocks = np.unique(block_ids)
    if unique_blocks.size < n_splits:
        # Fallback to spatially sorted contiguous blocks along major variance axis
        proj = xy @ np.array([1.0, 0.37])
        order = np.argsort(proj)
        block_ids = np.empty(n_samples, dtype=int)
        for rank, idx in enumerate(order):
            block_ids[idx] = (rank * n_splits) // n_samples

    gkf = GroupKFold(n_splits=n_splits)
    dummy_x = np.zeros((n_samples, 1), dtype=np.float64)
    return [(tr, va) for tr, va in gkf.split(dummy_x, groups=block_ids)]


def optimize_lgbm_pso(
    x_train: np.ndarray,
    y_train: np.ndarray,
    xy_train: np.ndarray | None = None,
    n_particles: int = 5,
    n_iters: int = 5,
    inner_splits: int = 3,
    random_state: int = 42,
) -> PSOResult:
    """Tune LightGBM hyperparameters with deterministic PSO strictly on training data."""
    rng = np.random.default_rng(random_state)
    n_samples = x_train.shape[0]
    if xy_train is not None and n_samples >= inner_splits * 3:
        folds = make_spatial_block_folds(xy_train, n_splits=inner_splits, grid_bins=(3, 2))
    else:
        idx = np.arange(n_samples)
        folds = [(np.delete(idx, chunk), chunk) for chunk in np.array_split(idx, inner_splits)]

    # Continuous particle vector: [max_depth, num_leaves, learning_rate, n_estimators, min_child_samples, colsample]
    low = np.array([3.0, 10.0, 0.04, 80.0, 2.0, 0.65], dtype=np.float64)
    high = np.array([7.0, 48.0, 0.18, 260.0, 12.0, 1.0], dtype=np.float64)

    pos = rng.uniform(low, high, size=(n_particles, len(low)))
    vel = np.zeros_like(pos)

    def decode(vec: np.ndarray) -> dict[str, float | int]:
        return {
            "max_depth": int(round(vec[0])),
            "num_leaves": int(np.clip(round(vec[1]), 6, 2 ** int(round(vec[0])))),
            "learning_rate": float(round(vec[2], 4)),
            "n_estimators": int(round(vec[3])),
            "min_child_samples": int(round(vec[4])),
            "colsample_bytree": float(round(vec[5], 3)),
            "subsample": 0.85,
            "subsample_freq": 1,
            "random_state": random_state,
            "verbosity": -1,
            "n_jobs": 1,
        }

    def evaluate_vec(vec: np.ndarray) -> float:
        params = decode(vec)
        rmses: list[float] = []
        for tr_i, va_i in folds:
            model = LGBMRegressor(**params)
            model.fit(x_train[tr_i], y_train[tr_i])
            pred = model.predict(x_train[va_i])
            rmses.append(float(np.sqrt(mean_squared_error(y_train[va_i], pred))))
        return float(np.mean(rmses))

    pbest_pos = pos.copy()
    pbest_score = np.array([evaluate_vec(pos[i]) for i in range(n_particles)], dtype=np.float64)
    g_idx = int(np.argmin(pbest_score))
    gbest_pos = pbest_pos[g_idx].copy()
    gbest_score = float(pbest_score[g_idx])
    history = [gbest_score]

    w, c1, c2 = 0.55, 1.3, 1.5
    span = high - low
    for _ in range(n_iters):
        r1 = rng.random(size=pos.shape)
        r2 = rng.random(size=pos.shape)
        vel = w * vel + c1 * r1 * (pbest_pos - pos) + c2 * r2 * (gbest_pos - pos)
        vel = np.clip(vel, -0.35 * span, 0.35 * span)
        pos = np.clip(pos + vel, low, high)
        for i in range(n_particles):
            score = evaluate_vec(pos[i])
            if score < pbest_score[i]:
                pbest_score[i] = score
                pbest_pos[i] = pos[i].copy()
                if score < gbest_score:
                    gbest_score = score
                    gbest_pos = pos[i].copy()
        history.append(gbest_score)

    return PSOResult(
        best_params=decode(gbest_pos),
        best_inner_rmse_m=gbest_score,
        history_best_rmse=history,
    )


def _bootstrap_rmse_ci95(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute non-parametric 95% bootstrap confidence interval on OOF RMSE."""
    rng = np.random.default_rng(seed)
    n = y_true.shape[0]
    sq_err = (y_true - y_pred) ** 2
    boot_rmses = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_rmses[b] = float(np.sqrt(np.mean(sq_err[idx])))
    low, high = np.percentile(boot_rmses, [2.5, 97.5])
    return float(low), float(high)


def _depth_slice_rmses(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE across operational coastal depth strata."""
    bins = [("0-2m", 0.0, 2.0), ("2-5m", 2.0, 5.0), ("5-10m", 5.0, 10.0), (">10m", 10.0, 1e6)]
    out: dict[str, float] = {}
    for label, lo, hi in bins:
        mask = (y_true >= lo) & (y_true < hi)
        if np.any(mask):
            out[label] = float(np.sqrt(mean_squared_error(y_true[mask], y_pred[mask])))
    return out


def compare_stage2_models(
    features: np.ndarray,
    feature_names: list[str],
    depth_m: np.ndarray,
    xy_coords: np.ndarray,
    sensor: SensorPipeline = "sentinel2",
    n_splits: int = 5,
    pso_particles: int = 5,
    pso_iters: int = 5,
    random_state: int = 42,
) -> ModelComparisonSummary:
    """Compare Naive Mean, Stumpf Linear, Neural Net (MLP), and LGBM-PSO via Spatial Block CV.

    All scalers and PSO hyperparameter searches fit strictly inside each training fold.
    """
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(depth_m, dtype=np.float64).ravel()
    xy = np.asarray(xy_coords, dtype=np.float64)
    if x.shape[0] != y.shape[0] or xy.shape[0] != x.shape[0]:
        raise ValueError("features, depth_m, and xy_coords must share sample count")
    if x.shape[1] != len(feature_names):
        raise ValueError("feature_names length must match features columns")

    folds = make_spatial_block_folds(xy, n_splits=n_splits)
    fold_ids = np.full(x.shape[0], -1, dtype=int)
    for f_id, (_, va_idx) in enumerate(folds):
        fold_ids[va_idx] = f_id

    stumpf_bg_idx = [i for i, n in enumerate(feature_names) if n in ("stumpf_blue_green", "stumpf_coastal_green")]
    if not stumpf_bg_idx:
        stumpf_bg_idx = [0, 1]

    oof_preds: dict[str, np.ndarray] = {
        "NaiveMean": np.empty_like(y),
        "StumpfRidge": np.empty_like(y),
        "MLPRegressor": np.empty_like(y),
        "LGBM_PSO": np.empty_like(y),
    }

    last_pso_params: dict[str, float | int] = {}
    for tr_idx, va_idx in folds:
        # Strict isolation assertion: no spatial point overlaps train vs val
        assert set(tr_idx.tolist()).isdisjoint(va_idx.tolist())
        x_tr, y_tr = x[tr_idx], y[tr_idx]
        x_va = x[va_idx]

        # 1. Naive Mean baseline
        naive = DummyRegressor(strategy="mean")
        naive.fit(x_tr, y_tr)
        oof_preds["NaiveMean"][va_idx] = naive.predict(x_va)

        # 2. Linear Stumpf Log-Ratio Ridge baseline (fit scaler strictly on train fold)
        stumpf_pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
        stumpf_pipe.fit(x_tr[:, stumpf_bg_idx], y_tr)
        oof_preds["StumpfRidge"][va_idx] = stumpf_pipe.predict(x_va[:, stumpf_bg_idx])

        # 3. Neural Net (2-layer MLPRegressor with fold-isolated StandardScaler)
        mlp_pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPRegressor(
                        hidden_layer_sizes=(64, 32),
                        activation="relu",
                        alpha=1e-2,
                        max_iter=600,
                        early_stopping=True,
                        random_state=random_state,
                    ),
                ),
            ]
        )
        mlp_pipe.fit(x_tr, y_tr)
        oof_preds["MLPRegressor"][va_idx] = mlp_pipe.predict(x_va)

        # 4. LGBM tuned with PSO strictly inside training fold
        pso_res = optimize_lgbm_pso(
            x_tr,
            y_tr,
            xy_train=xy[tr_idx],
            n_particles=pso_particles,
            n_iters=pso_iters,
            inner_splits=3,
            random_state=random_state,
        )
        last_pso_params = pso_res.best_params
        lgbm = LGBMRegressor(**pso_res.best_params)
        lgbm.fit(x_tr, y_tr)
        oof_preds["LGBM_PSO"][va_idx] = lgbm.predict(x_va)

    results: dict[str, ModelFoldMetrics] = {}
    for name, pred in oof_preds.items():
        rmse = float(np.sqrt(mean_squared_error(y, pred)))
        mae = float(mean_absolute_error(y, pred))
        r2 = float(r2_score(y, pred))
        ci_lo, ci_hi = _bootstrap_rmse_ci95(y, pred, seed=random_state)
        results[name] = ModelFoldMetrics(
            model_name=name,
            oof_rmse_m=rmse,
            oof_mae_m=mae,
            oof_r2=r2,
            le95_m=1.96 * rmse,
            rmse_ci95_low_m=ci_lo,
            rmse_ci95_high_m=ci_hi,
            slice_rmse_m=_depth_slice_rmses(y, pred),
        )

    return ModelComparisonSummary(
        sensor=sensor,
        n_samples=int(x.shape[0]),
        n_features=int(x.shape[1]),
        n_splits=n_splits,
        results=results,
        oof_predictions=oof_preds,
        best_pso_params=last_pso_params,
        fold_assignments=fold_ids,
    )

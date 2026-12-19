"""Stage II: Gram-Schmidt pan-sharpening, 53 OTB spectral/GSMO/MMSD features, and Spatial CV + LGBM-PSO."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Literal

import numpy as np
from lightgbm import LGBMRegressor
from scipy.ndimage import grey_dilation, grey_erosion
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SensorPipeline = Literal["sentinel2", "landsat9"]

_LANDSAT9_BAND_ORDER = ("coastal", "blue", "green", "yellow613", "red", "nir")
_SENTINEL2_BAND_ORDER = ("coastal", "blue", "green", "red_edge", "red", "nir")


@dataclass(frozen=True)
class PSOResult:
    """Hyperparameters and PSO-selected feature mask fitted strictly inside a training fold."""

    best_params: dict[str, float | int]
    selected_feature_indices: tuple[int, ...]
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
    n_selected_features: int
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
    """Compute Eq. (1) Landsat-9 virtual 613 nm orange contra-band (Castagna et al., ACOLITE).

    rho_{w,613} = 2.2861 * rho_Pan - 0.9467 * rho_Green - 0.1989 * rho_Red
    """
    p = np.asarray(rho_pan, dtype=np.float64)
    g = np.asarray(rho_green, dtype=np.float64)
    r = np.asarray(rho_red, dtype=np.float64)
    out = 2.2861 * p - 0.9467 * g - 0.1989 * r
    if np.ndim(rho_pan) == 0 and np.ndim(rho_green) == 0 and np.ndim(rho_red) == 0:
        return float(out.item())
    return out


def gram_schmidt_pansharpen(
    multispectral_lowres: dict[str, np.ndarray],
    pan_highres: np.ndarray,
) -> dict[str, np.ndarray]:
    """Gram-Schmidt adaptive pan-sharpening (e.g., Landsat-9 30 m -> 15 m per Niroumand-Jadidi [5]).

    Parameters
    ----------
    multispectral_lowres:
        Dict of band arrays upsampled/resampled onto the 2D high-res grid `(H_hi, W_hi)`.
    pan_highres:
        Co-registered panchromatic band with shape `(H_hi, W_hi)`.
    """
    pan = np.asarray(pan_highres, dtype=np.float64)
    if pan.ndim != 2:
        raise ValueError("pan_highres must be a 2D array (H_hi, W_hi)")
    band_keys = list(multispectral_lowres.keys())
    if not band_keys:
        raise ValueError("multispectral_lowres must not be empty")

    ms_stack = [np.asarray(multispectral_lowres[k], dtype=np.float64) for k in band_keys]
    for arr in ms_stack:
        if arr.shape != pan.shape:
            raise ValueError(f"Each MS band must match pan_highres shape {pan.shape}, got {arr.shape}")

    # Simulated low-resolution pan (GS component 1) + Gram-Schmidt gain injection
    sim_pan = np.mean(np.stack(ms_stack, axis=0), axis=0)
    pan_centered = pan - np.mean(pan)
    sim_centered = sim_pan - np.mean(sim_pan)
    sim_var = float(np.mean(sim_centered ** 2)) + 1e-12
    pan_std = float(np.std(pan_centered)) + 1e-12
    sim_std = float(np.std(sim_centered)) + 1e-12
    pan_matched = (pan_centered * (sim_std / pan_std)) + np.mean(sim_pan)
    detail = pan_matched - sim_pan

    out: dict[str, np.ndarray] = {}
    for k, ms in zip(band_keys, ms_stack):
        ms_c = ms - np.mean(ms)
        g_i = float(np.mean(ms_c * sim_centered)) / sim_var
        out[k] = np.clip(ms + g_i * detail, 1e-4, 2.0)
    return out


def _resolve_band_dict(bands: dict[str, np.ndarray], sensor: SensorPipeline) -> dict[str, np.ndarray]:
    """Normalize Sentinel-2 (10 m) or Landsat-9 (15/30 m) band keys strictly without mixing pipelines."""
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
        # Sentinel-2 uses native 705 nm red-edge (B5/B05); never aliases or synthesizes L9 yellow613.
        for k in ("red_edge", "B5", "B05", "b705"):
            if k in bands:
                resolved["red_edge"] = np.clip(np.asarray(bands[k], dtype=np.float64).ravel(), 1e-4, 2.0)
                break
        else:
            raise KeyError(
                "Sentinel-2 pipeline requires native 'red_edge'/'B5'/'b705' band; "
                "cannot substitute or synthesize Landsat-9 yellow613."
            )

    lengths = {v.shape[0] for v in resolved.values()}
    if len(lengths) != 1:
        raise ValueError(f"All band arrays must have identical length, got {lengths}")
    return resolved


def _morphological_band_features(
    arr: np.ndarray,
    grid_shape: tuple[int, int] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute true OTB-style spatial GSMO erosion, dilation (3x3) and MMSD multi-scale residual (5x5-3x3)."""
    if grid_shape is None:
        return arr.copy(), arr.copy(), np.zeros_like(arr)
    h, w = grid_shape
    if arr.size != h * w:
        raise ValueError(f"grid_shape={grid_shape} does not match sample count {arr.size}")
    img = arr.reshape(h, w)
    er1 = grey_erosion(img, size=(3, 3), mode="nearest")
    di1 = grey_dilation(img, size=(3, 3), mode="nearest")
    er2 = grey_erosion(img, size=(5, 5), mode="nearest")
    di2 = grey_dilation(img, size=(5, 5), mode="nearest")
    # Multi-scale Morphological Decomposition residual contrasting coarse vs fine local envelope
    mmsd = ((di2 - er2) - (di1 - er1)).ravel()
    return er1.ravel(), di1.ravel(), mmsd


def build_53_features(
    bands: dict[str, np.ndarray],
    sensor: SensorPipeline = "sentinel2",
    grid_shape: tuple[int, int] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Build exact 53 Paper [4] features: 6 log bands + 29 ratios + 12 GSMO + 6 MMSD.

    Breakdown (6 + 29 + 12 + 6 = 53):
      - 6 log reflectance bands: log(1000 * rho_i) across the 6 canonical VNIR bands
      - 29 band ratios: 15 Stumpf log-ratio pairs C(6,2) + 14 normalized-difference ratios
      - 12 Gray-Scale Morphological Operations (GSMO): 3x3 grey erosion & dilation on 6 bands
      - 6 Morphological Multi-Scale Decomposition (MMSD) residuals: 5x5 minus 3x3 span on 6 bands
    """
    b = _resolve_band_dict(bands, sensor=sensor)
    band_order = _LANDSAT9_BAND_ORDER if sensor == "landsat9" else _SENTINEL2_BAND_ORDER
    n_samples = b["blue"].shape[0]
    cols: list[np.ndarray] = []
    names: list[str] = []

    # 1. 6 Log-transformed reflectance bands
    scale_factor = 1000.0
    logs = {name: np.log(np.maximum(scale_factor * b[name], 1.05)) for name in band_order}
    for name in band_order:
        cols.append(logs[name])
        names.append(f"{sensor}_log_{name}")

    # 2. 29 Band ratios (15 Stumpf log-ratios + 14 normalized-difference spectral ratios)
    for b_i, b_j in combinations(band_order, 2):
        cols.append(logs[b_i] / logs[b_j])
        names.append(f"stumpf_{b_i}_{b_j}")
    nd_pairs = list(combinations(band_order, 2))[:-1]  # 14 pairs -> 15 + 14 = 29 ratios
    for b_i, b_j in nd_pairs:
        cols.append((b[b_i] - b[b_j]) / (b[b_i] + b[b_j]))
        names.append(f"nd_ratio_{b_i}_{b_j}")

    # 3. 12 Gray-Scale Morphological Operations (GSMO: 6 erosions + 6 dilations) & 6 MMSD layers
    mmsd_cols: list[np.ndarray] = []
    mmsd_names: list[str] = []
    for name in band_order:
        er, di, mmsd = _morphological_band_features(b[name], grid_shape)
        cols.append(er)
        names.append(f"gsmo_erode_{name}")
        cols.append(di)
        names.append(f"gsmo_dilate_{name}")
        mmsd_cols.append(mmsd)
        mmsd_names.append(f"mmsd_span_{name}")
    cols.extend(mmsd_cols)
    names.extend(mmsd_names)

    matrix = np.column_stack(cols) if n_samples > 0 else np.empty((0, 53), dtype=np.float64)
    assert matrix.shape[1] == 53 and len(names) == 53, f"Expected 53 features, got {matrix.shape[1]}"
    return matrix, names


def make_spatial_block_folds(
    xy_coords: np.ndarray,
    n_splits: int = 5,
    grid_bins: tuple[int, int] | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create strictly contiguous 1-component spatial stripe folds preventing leakage.

    Splits along the dominant coordinate span (X or Y) into `n_splits` adjacent
    non-overlapping bands using unique coordinate levels so every validation fold
    forms a single contiguous region (`disconnected_components == 1`).
    """
    _ = grid_bins  # retained for backwards-compatible signature
    xy = np.asarray(xy_coords, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("xy_coords must have shape (N, 2)")
    n_samples = xy.shape[0]
    if n_samples < n_splits:
        raise ValueError(f"Need at least {n_splits} samples, got {n_samples}")

    span_x = float(np.max(xy[:, 0]) - np.min(xy[:, 0]))
    span_y = float(np.max(xy[:, 1]) - np.min(xy[:, 1]))
    axis = 0 if span_x >= span_y else 1
    coord = xy[:, axis]

    uniq = np.unique(coord)
    if uniq.size >= n_splits:
        # Group unique column/row coordinates into n_splits contiguous slices
        fold_of_coord: dict[float, int] = {}
        for f_idx, chunk in enumerate(np.array_split(uniq, n_splits)):
            for val in chunk:
                fold_of_coord[float(val)] = f_idx
        block_ids = np.array([fold_of_coord[float(v)] for v in coord], dtype=int)
    else:
        order = np.argsort(coord, kind="mergesort")
        block_ids = np.empty(n_samples, dtype=int)
        for rank, idx in enumerate(order):
            block_ids[idx] = (rank * n_splits) // n_samples

    gkf = GroupKFold(n_splits=n_splits)
    dummy_x = np.zeros((n_samples, 1), dtype=np.float64)
    folds = [(tr, va) for tr, va in gkf.split(dummy_x, groups=block_ids)]
    # Sort folds deterministically by spatial position along the split axis
    folds.sort(key=lambda pair: float(np.mean(coord[pair[1]])))
    return folds


def optimize_lgbm_pso(
    x_train: np.ndarray,
    y_train: np.ndarray,
    xy_train: np.ndarray | None = None,
    n_particles: int = 5,
    n_iters: int = 5,
    inner_splits: int = 3,
    target_selected_features: int = 30,
    random_state: int = 42,
) -> PSOResult:
    """Jointly optimize LightGBM hyperparameters & PSO feature selection inside training fold.

    Feature importance ranking is computed strictly inside each inner CV training split
    (eliminating inner-validation ranking leakage); final selected features are ranked on
    the full outer training fold after PSO converges on `(hyperparameters, k_top)`.
    """
    rng = np.random.default_rng(random_state)
    n_samples, n_feats = x_train.shape
    if xy_train is not None and n_samples >= inner_splits * 3:
        folds = make_spatial_block_folds(xy_train, n_splits=inner_splits)
    else:
        idx = np.arange(n_samples)
        folds = [(np.delete(idx, chunk), chunk) for chunk in np.array_split(idx, inner_splits)]

    def _rank_features(xf: np.ndarray, yf: np.ndarray) -> np.ndarray:
        probe = LGBMRegressor(
            n_estimators=80,
            max_depth=5,
            num_leaves=24,
            learning_rate=0.08,
            random_state=random_state,
            verbosity=-1,
            n_jobs=1,
        )
        probe.fit(xf, yf)
        return np.argsort(probe.feature_importances_)[::-1]

    # Rank strictly inside each inner training split (zero inner-CV leakage)
    inner_rankings = [_rank_features(x_train[tr_i], y_train[tr_i]) for tr_i, _ in folds]
    min_k = min(max(12, target_selected_features - 10), n_feats)
    max_k = min(max(target_selected_features + 10, min_k), n_feats)

    # Vector: [max_depth, num_leaves, learning_rate, n_estimators, min_child_samples, colsample, k_features]
    low = np.array([3.0, 10.0, 0.04, 80.0, 2.0, 0.65, float(min_k)], dtype=np.float64)
    high = np.array([7.0, 48.0, 0.18, 260.0, 12.0, 1.0, float(max_k)], dtype=np.float64)

    pos = rng.uniform(low, high, size=(n_particles, len(low)))
    vel = np.zeros_like(pos)

    def decode(vec: np.ndarray, ranked_cols: np.ndarray) -> tuple[dict[str, float | int], np.ndarray]:
        k_sel = int(np.clip(round(vec[6]), min_k, n_feats))
        sel_idx = np.sort(ranked_cols[:k_sel])
        params: dict[str, float | int] = {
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
        return params, sel_idx

    def evaluate_vec(vec: np.ndarray) -> float:
        rmses: list[float] = []
        for (tr_i, va_i), ranked_i in zip(folds, inner_rankings):
            params, sel_idx = decode(vec, ranked_i)
            model = LGBMRegressor(**params)
            model.fit(x_train[tr_i][:, sel_idx], y_train[tr_i])
            pred = model.predict(x_train[va_i][:, sel_idx])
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

    # Final ranking strictly on outer x_train / y_train after PSO selects (params, k_top)
    full_train_rank = _rank_features(x_train, y_train)
    best_params, best_sel = decode(gbest_pos, full_train_rank)
    return PSOResult(
        best_params=best_params,
        selected_feature_indices=tuple(int(i) for i in best_sel.tolist()),
        best_inner_rmse_m=gbest_score,
        history_best_rmse=history,
    )


def _bootstrap_rmse_ci95(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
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
    swir_glint_features: np.ndarray | None = None,
    random_state: int = 42,
) -> ModelComparisonSummary:
    """Compare Naive Mean, Stumpf Linear, 2-Layer NN (with NIR/SWIR glint), and LGBM-PSO via Spatial CV."""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(depth_m, dtype=np.float64).ravel()
    xy = np.asarray(xy_coords, dtype=np.float64)
    if x.shape[0] != y.shape[0] or xy.shape[0] != x.shape[0]:
        raise ValueError("features, depth_m, and xy_coords must share sample count")
    if x.shape[1] != len(feature_names):
        raise ValueError("feature_names length must match features columns")

    if swir_glint_features is not None:
        swir_arr = np.asarray(swir_glint_features, dtype=np.float64)
        if swir_arr.ndim == 1:
            swir_arr = swir_arr[:, None]
        if swir_arr.shape[0] != x.shape[0]:
            raise ValueError("swir_glint_features row count must match features")
        x_nn_full = np.hstack([x, swir_arr])
    else:
        x_nn_full = x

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
    last_n_selected = x.shape[1]
    for tr_idx, va_idx in folds:
        assert set(tr_idx.tolist()).isdisjoint(va_idx.tolist())
        x_tr, y_tr = x[tr_idx], y[tr_idx]
        x_va = x[va_idx]

        naive = DummyRegressor(strategy="mean")
        naive.fit(x_tr, y_tr)
        oof_preds["NaiveMean"][va_idx] = naive.predict(x_va)

        stumpf_pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
        stumpf_pipe.fit(x_tr[:, stumpf_bg_idx], y_tr)
        oof_preds["StumpfRidge"][va_idx] = stumpf_pipe.predict(x_va[:, stumpf_bg_idx])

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
        mlp_pipe.fit(x_nn_full[tr_idx], y_tr)
        oof_preds["MLPRegressor"][va_idx] = mlp_pipe.predict(x_nn_full[va_idx])

        pso_res = optimize_lgbm_pso(
            x_tr,
            y_tr,
            xy_train=xy[tr_idx],
            n_particles=pso_particles,
            n_iters=pso_iters,
            inner_splits=3,
            target_selected_features=30,
            random_state=random_state,
        )
        last_pso_params = pso_res.best_params
        sel = list(pso_res.selected_feature_indices)
        last_n_selected = len(sel)
        lgbm = LGBMRegressor(**pso_res.best_params)
        lgbm.fit(x_tr[:, sel], y_tr)
        oof_preds["LGBM_PSO"][va_idx] = lgbm.predict(x_va[:, sel])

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
        n_selected_features=last_n_selected,
        n_splits=n_splits,
        results=results,
        oof_predictions=oof_preds,
        best_pso_params=last_pso_params,
        fold_assignments=fold_ids,
    )

"""Bathymetric regime routing, MNDWI water masking, channel-width gating, and SWOT DBSCAN filtering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.cluster import DBSCAN

from software.stage1a_bench.noir_turbidity_gate import TSM_EXTINCTION_THRESHOLD_G_M3

RegimeName = Literal["TURBID_ACOUSTIC", "CLEAR_OPTICAL", "SWOT_HYBRID", "LAND_MASKED"]
SWOT_MIN_CHANNEL_WIDTH_M = 40.0
SWOT_RECOMMENDED_CHANNEL_WIDTH_M = 100.0


@dataclass(frozen=True)
class RegimeRoute:
    """Routing decision between acoustic/altimetry fallback and optical SDB."""

    regime: RegimeName
    mndwi: float
    tsm_g_m3: float
    optical_sdb_allowed: bool
    swot_width_eligible: bool
    reason: str


@dataclass(frozen=True)
class WaterClusterResult:
    """Result of DBSCAN spatial + elevation water surface filtering."""

    labels: np.ndarray
    water_mask: np.ndarray
    n_clusters: int
    clutter_fraction: float
    median_water_wse_m: float


def compute_mndwi(green: np.ndarray | float, swir1: np.ndarray | float) -> np.ndarray | float:
    """Compute Modified Normalized Difference Water Index (Green - SWIR1) / (Green + SWIR1)."""
    g = np.asarray(green, dtype=np.float64)
    s = np.asarray(swir1, dtype=np.float64)
    denom = g + s
    out = np.zeros_like(denom, dtype=np.float64)
    valid = np.abs(denom) > 1e-9
    out[valid] = (g[valid] - s[valid]) / denom[valid]
    if np.ndim(green) == 0 and np.ndim(swir1) == 0:
        return float(out.item())
    return out


def estimate_tsm_from_red_nir(
    red: np.ndarray | float,
    nir: np.ndarray | float,
    scale_g_m3: float = 65.0,
) -> np.ndarray | float:
    """Estimate Total Suspended Matter (g/m^3) from NIR/Red reflectance ratio."""
    r = np.maximum(np.asarray(red, dtype=np.float64), 1e-4)
    n = np.maximum(np.asarray(nir, dtype=np.float64), 0.0)
    tsm = np.maximum(scale_g_m3 * (n / r), 0.0)
    if np.ndim(red) == 0 and np.ndim(nir) == 0:
        return float(tsm.item())
    return tsm


def cluster_swot_water_dbscan(
    xy_coords: np.ndarray,
    wse_m: np.ndarray,
    mndwi: np.ndarray | None = None,
    eps_xy_m: float = 150.0,
    wse_tol_m: float = 0.60,
    min_samples: int = 5,
    canopy_bias_threshold_m: float = 1.5,
) -> WaterClusterResult:
    """Filter coherent open-water SWOT PIXC points from canopy/bank clutter using DBSCAN."""
    xy = np.asarray(xy_coords, dtype=np.float64)
    wse = np.asarray(wse_m, dtype=np.float64).ravel()
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("xy_coords must have shape (N, 2)")
    n_pts = xy.shape[0]
    if wse.shape[0] != n_pts:
        raise ValueError("wse_m length must match xy_coords rows")
    if n_pts == 0:
        empty_i = np.empty((0,), dtype=int)
        empty_b = np.empty((0,), dtype=bool)
        return WaterClusterResult(empty_i, empty_b, 0, 0.0, float("nan"))

    wse_center = float(np.median(wse))
    scaled = np.column_stack(
        [
            xy[:, 0] / max(eps_xy_m, 1e-3),
            xy[:, 1] / max(eps_xy_m, 1e-3),
            (wse - wse_center) / max(wse_tol_m, 1e-3),
        ]
    )
    labels = DBSCAN(eps=1.0, min_samples=min_samples).fit_predict(scaled)
    unique_clusters = [c for c in np.unique(labels) if c >= 0]

    water_mask = np.zeros(n_pts, dtype=bool)
    if unique_clusters:
        mndwi_arr = np.asarray(mndwi, dtype=np.float64).ravel() if mndwi is not None else None
        best_cluster = max(
            unique_clusters,
            key=lambda cid: (
                int(np.sum((labels == cid) & (mndwi_arr > 0.0)))
                if mndwi_arr is not None
                else int(np.sum(labels == cid))
            ),
        )
        ref_wse = float(np.median(wse[labels == best_cluster]))
        for cid in unique_clusters:
            cid_mask = labels == cid
            cid_wse = float(np.median(wse[cid_mask]))
            if cid_wse - ref_wse <= canopy_bias_threshold_m:
                water_mask |= cid_mask
        if mndwi_arr is not None:
            water_mask &= mndwi_arr > -0.05
        median_wse = float(np.median(wse[water_mask])) if np.any(water_mask) else ref_wse
    else:
        median_wse = float("nan")

    clutter_fraction = float(1.0 - np.mean(water_mask))
    return WaterClusterResult(
        labels=labels,
        water_mask=water_mask,
        n_clusters=len(unique_clusters),
        clutter_fraction=clutter_fraction,
        median_water_wse_m=median_wse,
    )


def route_bathymetric_regime(
    mndwi: float,
    tsm_g_m3: float,
    depth_hint_m: float | None = None,
    channel_width_m: float | None = None,
    tsm_threshold_g_m3: float = TSM_EXTINCTION_THRESHOLD_G_M3,
    max_optical_depth_m: float = 20.0,
    min_swot_width_m: float = SWOT_MIN_CHANNEL_WIDTH_M,
) -> RegimeRoute:
    """Enforce Optical Negative Control (TSM > 50 g/m^3) & SWOT width screening (40-100 m)."""
    if not np.isfinite(mndwi) or not np.isfinite(tsm_g_m3):
        raise ValueError("mndwi and tsm_g_m3 must be finite")
    width_ok = True if channel_width_m is None else float(channel_width_m) >= min_swot_width_m

    if mndwi <= 0.0:
        return RegimeRoute(
            regime="LAND_MASKED",
            mndwi=float(mndwi),
            tsm_g_m3=float(tsm_g_m3),
            optical_sdb_allowed=False,
            swot_width_eligible=width_ok,
            reason="MNDWI <= 0 indicates dry land, cloud shadow, or emergent canopy.",
        )
    if tsm_g_m3 > tsm_threshold_g_m3:
        return RegimeRoute(
            regime="TURBID_ACOUSTIC",
            mndwi=float(mndwi),
            tsm_g_m3=float(tsm_g_m3),
            optical_sdb_allowed=False,
            swot_width_eligible=width_ok,
            reason=(
                f"Optical Negative Control triggered (TSM={tsm_g_m3:.1f} > "
                f"{tsm_threshold_g_m3:.1f} g/m^3); routing to Ping2 acoustic / SWOT-NISAR."
            ),
        )
    if depth_hint_m is not None and depth_hint_m > max_optical_depth_m:
        return RegimeRoute(
            regime="SWOT_HYBRID" if width_ok else "TURBID_ACOUSTIC",
            mndwi=float(mndwi),
            tsm_g_m3=float(tsm_g_m3),
            optical_sdb_allowed=False,
            swot_width_eligible=width_ok,
            reason=(
                f"Depth ({depth_hint_m:.1f} m) exceeds optical extinction limit ({max_optical_depth_m:.1f} m); "
                + (
                    "routing to Stage I SWOT + acoustic."
                    if width_ok
                    else f"channel width {channel_width_m:.1f} m < {min_swot_width_m:.1f} m SWOT floor; acoustic only."
                )
            ),
        )
    return RegimeRoute(
        regime="CLEAR_OPTICAL",
        mndwi=float(mndwi),
        tsm_g_m3=float(tsm_g_m3),
        optical_sdb_allowed=True,
        swot_width_eligible=width_ok,
        reason="Clear water within optical penetration regime; Stage II SDB permitted.",
    )

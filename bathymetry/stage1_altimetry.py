"""Stage I: SWOT drawdown hypsometry (with 40-100m width gate) & NISAR coherence + tide tie."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bathymetry.regime_router import SWOT_MIN_CHANNEL_WIDTH_M, cluster_swot_water_dbscan


@dataclass(frozen=True)
class SWOTDrawdownProfile:
    """Estimated intertidal bed topography relative to high-water reference datum."""

    datum_wse_m: float
    bed_elevation_m: np.ndarray
    depth_below_datum_m: np.ndarray
    valid_mask: np.ndarray
    valid_fraction: float
    width_screened: bool = True
    rejection_reason: str | None = None


@dataclass(frozen=True)
class NISARInundationResult:
    """L-band HH/HV double-bounce mangrove, coherence-loss mudflat & open-water classification."""

    hh_hv_ratio_db: np.ndarray
    open_water_mask: np.ndarray
    double_bounce_mangrove_mask: np.ndarray
    coherence_flat_mask: np.ndarray
    dry_land_mask: np.ndarray
    classes: np.ndarray


@dataclass(frozen=True)
class NISARTideTieDEM:
    """Multi-date NISAR mangrove/flat contours tied to local shore tide-gauge elevations."""

    datum_tide_m: float
    bed_elevation_m: np.ndarray
    depth_below_datum_m: np.ndarray
    valid_mask: np.ndarray
    valid_fraction: float


def estimate_swot_drawdown_bathymetry(
    pixc_wse_epochs_m: np.ndarray,
    s2_mndwi_epochs: np.ndarray,
    xy_coords: np.ndarray | None = None,
    datum_wse_m: float | None = None,
    mndwi_wet_threshold: float = 0.0,
    channel_width_m: float | None = None,
    min_channel_width_m: float = SWOT_MIN_CHANNEL_WIDTH_M,
) -> SWOTDrawdownProfile:
    """Estimate intertidal bed elevation from SWOT WSE + Sentinel-2 MNDWI wet/dry transitions.

    Enforces Sec. III-A minimum channel width gate (40-100 m) before applying KaRIn stamps.
    """
    mndwi = np.asarray(s2_mndwi_epochs, dtype=np.float64)
    if mndwi.ndim != 2:
        raise ValueError("s2_mndwi_epochs must have shape (T, N)")
    t_epochs, n_pix = mndwi.shape

    if channel_width_m is not None and float(channel_width_m) < float(min_channel_width_m):
        nan_arr = np.full(n_pix, np.nan, dtype=np.float64)
        false_mask = np.zeros(n_pix, dtype=bool)
        return SWOTDrawdownProfile(
            datum_wse_m=float("nan"),
            bed_elevation_m=nan_arr,
            depth_below_datum_m=nan_arr.copy(),
            valid_mask=false_mask,
            valid_fraction=0.0,
            width_screened=False,
            rejection_reason=(
                f"CHANNEL_TOO_NARROW_FOR_SWOT ({channel_width_m:.1f} m < {min_channel_width_m:.1f} m)"
            ),
        )

    wse_in = np.asarray(pixc_wse_epochs_m, dtype=np.float64)
    if wse_in.ndim == 1:
        if wse_in.shape[0] != t_epochs:
            raise ValueError("1D pixc_wse_epochs_m must have length T")
        epoch_wse = wse_in.copy()
    elif wse_in.ndim == 2:
        if wse_in.shape != (t_epochs, n_pix):
            raise ValueError("2D pixc_wse_epochs_m must match s2_mndwi_epochs shape (T, N)")
        epoch_wse = np.empty(t_epochs, dtype=np.float64)
        for t in range(t_epochs):
            if xy_coords is not None and n_pix >= 10:
                res = cluster_swot_water_dbscan(xy_coords, wse_in[t], mndwi=mndwi[t])
                epoch_wse[t] = (
                    res.median_water_wse_m
                    if np.isfinite(res.median_water_wse_m)
                    else float(np.median(wse_in[t]))
                )
            else:
                wet_t = mndwi[t] > mndwi_wet_threshold
                epoch_wse[t] = float(np.median(wse_in[t, wet_t])) if np.any(wet_t) else float(np.median(wse_in[t]))
    else:
        raise ValueError("pixc_wse_epochs_m must be 1D or 2D")

    order = np.argsort(epoch_wse)
    wse_sorted = epoch_wse[order]
    wet_sorted = mndwi[order] > mndwi_wet_threshold

    ref_datum = float(wse_sorted[-1]) if datum_wse_m is None else float(datum_wse_m)
    bed_elev = np.full(n_pix, np.nan, dtype=np.float64)
    valid = np.zeros(n_pix, dtype=bool)

    for i in range(n_pix):
        col_wet = wet_sorted[:, i]
        if np.any(col_wet) and np.any(~col_wet):
            wet_wses = wse_sorted[col_wet]
            dry_wses = wse_sorted[~col_wet]
            lowest_wet = float(np.min(wet_wses))
            dry_below_wet = dry_wses[dry_wses <= lowest_wet]
            if dry_below_wet.size > 0:
                bed_elev[i] = 0.5 * (float(np.max(dry_below_wet)) + lowest_wet)
                valid[i] = True
            else:
                bed_elev[i] = lowest_wet
                valid[i] = True

    depth = np.where(valid, np.maximum(ref_datum - bed_elev, 0.0), np.nan)
    return SWOTDrawdownProfile(
        datum_wse_m=ref_datum,
        bed_elevation_m=bed_elev,
        depth_below_datum_m=depth,
        valid_mask=valid,
        valid_fraction=float(np.mean(valid)) if n_pix else 0.0,
        width_screened=True,
        rejection_reason=None,
    )


def classify_nisar_inundation(
    sigma0_hh_db: np.ndarray,
    sigma0_hv_db: np.ndarray,
    interferometric_coherence: np.ndarray | None = None,
    open_water_hh_max_db: float = -14.0,
    open_water_hv_max_db: float = -20.0,
    double_bounce_hh_min_db: float = -9.0,
    double_bounce_ratio_min_db: float = 5.0,
    coherence_flood_max: float = 0.35,
) -> NISARInundationResult:
    """Classify NISAR L-band backscatter & interferometric coherence.

    Class codes:
        0 = open water, 1 = trunk-water double-bounce (flooded mangrove),
        2 = dry land / high-coherence exposed bed, 3 = low-coherence inundated open mudflat.
    """
    hh = np.asarray(sigma0_hh_db, dtype=np.float64)
    hv = np.asarray(sigma0_hv_db, dtype=np.float64)
    if hh.shape != hv.shape:
        raise ValueError("sigma0_hh_db and sigma0_hv_db must have identical shapes")

    hh_hv_ratio = hh - hv
    open_water = (hh <= open_water_hh_max_db) & (hv <= open_water_hv_max_db)
    double_bounce = (~open_water) & (hh >= double_bounce_hh_min_db) & (hh_hv_ratio >= double_bounce_ratio_min_db)

    if interferometric_coherence is not None:
        coh = np.asarray(interferometric_coherence, dtype=np.float64)
        if coh.shape != hh.shape:
            raise ValueError("interferometric_coherence must match backscatter shape")
        coherence_flat = (~open_water) & (~double_bounce) & (coh <= coherence_flood_max)
    else:
        coherence_flat = np.zeros(hh.shape, dtype=bool)

    dry_land = ~(open_water | double_bounce | coherence_flat)

    classes = np.full(hh.shape, 2, dtype=np.int8)
    classes[open_water] = 0
    classes[double_bounce] = 1
    classes[coherence_flat] = 3

    return NISARInundationResult(
        hh_hv_ratio_db=hh_hv_ratio,
        open_water_mask=open_water,
        double_bounce_mangrove_mask=double_bounce,
        coherence_flat_mask=coherence_flat,
        dry_land_mask=dry_land,
        classes=classes,
    )


def tie_nisar_contours_to_tide_gauge(
    inundated_epochs: np.ndarray,
    tide_gauge_wse_m: np.ndarray,
    datum_tide_m: float | None = None,
) -> NISARTideTieDEM:
    """Tie multi-date NISAR mangrove/flat inundation masks to local shore tide-gauge levels."""
    inund = np.asarray(inundated_epochs, dtype=bool)
    tide = np.asarray(tide_gauge_wse_m, dtype=np.float64).ravel()
    if inund.ndim != 2 or tide.shape[0] != inund.shape[0]:
        raise ValueError("inundated_epochs must have shape (T, N) matching tide_gauge_wse_m length T")

    order = np.argsort(tide)
    tide_s = tide[order]
    inund_s = inund[order]
    n_pix = inund.shape[1]
    ref_tide = float(tide_s[-1]) if datum_tide_m is None else float(datum_tide_m)

    bed = np.full(n_pix, np.nan, dtype=np.float64)
    valid = np.zeros(n_pix, dtype=bool)
    for i in range(n_pix):
        col = inund_s[:, i]
        if np.any(col) and np.any(~col):
            low_wet = float(np.min(tide_s[col]))
            dry_below = tide_s[(~col) & (tide_s <= low_wet)]
            bed[i] = 0.5 * (float(np.max(dry_below)) + low_wet) if dry_below.size else low_wet
            valid[i] = True

    depth = np.where(valid, np.maximum(ref_tide - bed, 0.0), np.nan)
    return NISARTideTieDEM(
        datum_tide_m=ref_tide,
        bed_elevation_m=bed,
        depth_below_datum_m=depth,
        valid_mask=valid,
        valid_fraction=float(np.mean(valid)) if n_pix else 0.0,
    )

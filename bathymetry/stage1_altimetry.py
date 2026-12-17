"""Stage I: SWOT dry-season drawdown hypsometry & NISAR L-band inundation mapping."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bathymetry.regime_router import cluster_swot_water_dbscan


@dataclass(frozen=True)
class SWOTDrawdownProfile:
    """Estimated intertidal bed topography relative to high-water reference datum."""

    datum_wse_m: float
    bed_elevation_m: np.ndarray
    depth_below_datum_m: np.ndarray
    valid_mask: np.ndarray
    valid_fraction: float


@dataclass(frozen=True)
class NISARInundationResult:
    """L-band HH/HV double-bounce mangrove & open-water classification."""

    hh_hv_ratio_db: np.ndarray
    open_water_mask: np.ndarray
    double_bounce_mangrove_mask: np.ndarray
    dry_land_mask: np.ndarray
    classes: np.ndarray


def estimate_swot_drawdown_bathymetry(
    pixc_wse_epochs_m: np.ndarray,
    s2_mndwi_epochs: np.ndarray,
    xy_coords: np.ndarray | None = None,
    datum_wse_m: float | None = None,
    mndwi_wet_threshold: float = 0.0,
) -> SWOTDrawdownProfile:
    """Estimate intertidal bed elevation from SWOT WSE + Sentinel-2 MNDWI wet/dry transitions.

    Parameters
    ----------
    pixc_wse_epochs_m:
        Shape ``(T,)`` scene-level water surface elevations or ``(T, N)`` per-pixel SWOT WSE (m).
    s2_mndwi_epochs:
        Shape ``(T, N)`` MNDWI series across ``T`` tidal/drawdown epochs for ``N`` pixels.
    xy_coords:
        Optional ``(N, 2)`` planar coordinates; when supplied alongside ``(T, N)`` WSEs, applies
        DBSCAN water-surface denoising on each epoch prior to computing epoch median WSE.
    """
    mndwi = np.asarray(s2_mndwi_epochs, dtype=np.float64)
    if mndwi.ndim != 2:
        raise ValueError("s2_mndwi_epochs must have shape (T, N)")
    t_epochs, n_pix = mndwi.shape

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
    )


def classify_nisar_inundation(
    sigma0_hh_db: np.ndarray,
    sigma0_hv_db: np.ndarray,
    open_water_hh_max_db: float = -14.0,
    open_water_hv_max_db: float = -20.0,
    double_bounce_hh_min_db: float = -9.0,
    double_bounce_ratio_min_db: float = 5.0,
) -> NISARInundationResult:
    """Classify NISAR L-band HH/HV backscatter (0=open water, 1=flooded mangrove, 2=dry land)."""
    hh = np.asarray(sigma0_hh_db, dtype=np.float64)
    hv = np.asarray(sigma0_hv_db, dtype=np.float64)
    if hh.shape != hv.shape:
        raise ValueError("sigma0_hh_db and sigma0_hv_db must have identical shapes")

    hh_hv_ratio = hh - hv  # in dB, log10 ratio difference
    open_water = (hh <= open_water_hh_max_db) & (hv <= open_water_hv_max_db)
    double_bounce = (~open_water) & (hh >= double_bounce_hh_min_db) & (hh_hv_ratio >= double_bounce_ratio_min_db)
    dry_land = ~(open_water | double_bounce)

    classes = np.full(hh.shape, 2, dtype=np.int8)
    classes[open_water] = 0
    classes[double_bounce] = 1

    return NISARInundationResult(
        hh_hv_ratio_db=hh_hv_ratio,
        open_water_mask=open_water,
        double_bounce_mangrove_mask=double_bounce,
        dry_land_mask=dry_land,
        classes=classes,
    )

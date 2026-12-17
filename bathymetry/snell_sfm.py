"""pyBathySfM Snell refraction correction (Eq. 3) and surface-glint uncertainty gate."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_AIR = 1.000293
N_WATER_FRESH = 1.333
N_WATER_DIETRICH = 1.337
N_WATER_MARINE = 1.338


@dataclass(frozen=True)
class SnellCorrectionResult:
    """Two-media air-water SfM refraction depth output with glint QA gate."""

    apparent_depth_m: np.ndarray
    corrected_depth_m: np.ndarray
    sigma_snell_m: np.ndarray
    glint_rejected_mask: np.ndarray
    valid_mask: np.ndarray


def snell_refraction_depth(
    h_a_m: np.ndarray | float,
    viewing_angle_deg: np.ndarray | float,
    n_water: float = N_WATER_DIETRICH,
    n_air: float = N_AIR,
) -> np.ndarray | float:
    """Apply Eq. (3) Dietrich pyBathySfM refraction correction to apparent SfM depth.

    i_c = arcsin((n_air / n_water) * sin(r_c))
    h_p,c = h_a * tan(r_c) / tan(i_c)   (with continuous nadir limit n_water / n_air at r_c = 0)
    """
    h_arr = np.asarray(h_a_m, dtype=np.float64)
    r_c = np.deg2rad(np.asarray(viewing_angle_deg, dtype=np.float64))
    sin_ic = (n_air / n_water) * np.sin(r_c)
    if np.any(np.abs(sin_ic) >= 1.0):
        raise ValueError("Total internal reflection / invalid air-water viewing angle")
    i_c = np.arcsin(sin_ic)
    small = np.abs(r_c) < 1e-8
    safe_r = np.where(small, 1.0, r_c)
    safe_i = np.where(small, 1.0, i_c)
    factor = np.where(small, n_water / n_air, np.tan(safe_r) / np.tan(safe_i))
    h_corr = h_arr * factor
    if np.ndim(h_a_m) == 0 and np.ndim(viewing_angle_deg) == 0:
        return float(h_corr.item())
    return h_corr


def apply_snell_sfm_correction(
    z_app_m: np.ndarray,
    incidence_angle_deg: np.ndarray,
    glint_index: np.ndarray,
    max_glint_index: float = 0.35,
    max_incidence_deg: float = 45.0,
    max_sigma_snell_m: float = 0.35,
    n_water: float = N_WATER_DIETRICH,
) -> SnellCorrectionResult:
    """Correct apparent SfM depths and gate pixels failing surface-glint uncertainty criteria."""
    z_arr = np.asarray(z_app_m, dtype=np.float64)
    ang = np.asarray(incidence_angle_deg, dtype=np.float64)
    glint = np.asarray(glint_index, dtype=np.float64)
    if not (z_arr.shape == ang.shape == glint.shape):
        raise ValueError("z_app_m, incidence_angle_deg, and glint_index must have equal shape")

    z_corr = np.asarray(snell_refraction_depth(z_arr, ang, n_water=n_water), dtype=np.float64)
    ang_rad = np.deg2rad(np.clip(ang, 0.0, 89.0))
    # Propagate wave-slope jitter + specular glint contamination into vertical uncertainty
    sigma_snell = np.abs(z_corr) * (0.04 * np.tan(ang_rad) + 0.12 * np.clip(glint, 0.0, 1.0)) + 0.015

    glint_rejected = (
        (glint > max_glint_index)
        | (np.abs(ang) > max_incidence_deg)
        | (sigma_snell > max_sigma_snell_m)
        | (z_arr <= 0.0)
    )
    valid = ~glint_rejected
    return SnellCorrectionResult(
        apparent_depth_m=z_arr,
        corrected_depth_m=np.where(valid, z_corr, np.nan),
        sigma_snell_m=sigma_snell,
        glint_rejected_mask=glint_rejected,
        valid_mask=valid,
    )

"""pyBathySfM Snell refraction correction (Eq. 3) and surface-glint uncertainty gate."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_AIR = 1.000293
N_WATER_FRESH = 1.333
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
    z_app_m: np.ndarray | float,
    incidence_angle_deg: np.ndarray | float,
    n_water: float = N_WATER_MARINE,
    n_air: float = N_AIR,
) -> np.ndarray | float:
    """Apply Eq. (3) pyBathySfM Snell refraction correction to apparent SfM depth.

    Z_corr = Z_app * (n_w * cos(theta_i)) / sqrt(n_w^2 - n_a^2 * sin^2(theta_i))
    """
    z_arr = np.asarray(z_app_m, dtype=np.float64)
    theta_rad = np.deg2rad(np.asarray(incidence_angle_deg, dtype=np.float64))
    cos_i = np.cos(theta_rad)
    sin_i = np.sin(theta_rad)
    denom_sq = (n_water ** 2) - (n_air ** 2) * (sin_i ** 2)
    if np.any(denom_sq <= 0.0):
        raise ValueError("Invalid air/water refractive index geometry")
    factor = (n_water * cos_i) / np.sqrt(denom_sq)
    z_corr = z_arr * factor
    if np.ndim(z_app_m) == 0 and np.ndim(incidence_angle_deg) == 0:
        return float(z_corr.item())
    return z_corr


def apply_snell_sfm_correction(
    z_app_m: np.ndarray,
    incidence_angle_deg: np.ndarray,
    glint_index: np.ndarray,
    max_glint_index: float = 0.35,
    max_incidence_deg: float = 45.0,
    max_sigma_snell_m: float = 0.35,
    n_water: float = N_WATER_MARINE,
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

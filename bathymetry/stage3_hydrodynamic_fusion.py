"""Stage III: uBathy wave-celerity dispersion inversion (Eq. 4) & LSPIV continuity screening."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GRAVITY_MPS2 = 9.80665


@dataclass(frozen=True)
class UBathyResult:
    """Result of inverting linear wave dispersion relation omega^2 = g * k * tanh(k * h)."""

    depth_m: np.ndarray | float
    phase_speed_mps: np.ndarray | float
    dispersion_ratio: np.ndarray | float
    valid_mask: np.ndarray | bool
    reason: str


@dataclass(frozen=True)
class LSPIVContinuityResult:
    """RIVeR LSPIV discharge continuity check against acoustic sounding depth."""

    estimated_depth_m: float
    acoustic_depth_m: float | None
    relative_error: float | None
    consistent: bool


def invert_ubathy_dispersion(
    omega_rad_s: np.ndarray | float,
    wavenumber_rad_m: np.ndarray | float,
    g: float = GRAVITY_MPS2,
    min_ratio: float = 0.01,
    max_ratio: float = 0.985,
) -> UBathyResult:
    """Invert Eq. (4): omega^2 = g * k * tanh(k * h) -> h = arctanh(omega^2 / (g * k)) / k.

    Flags deep-water saturated waves (ratio >= max_ratio) where tanh(k * h) -> 1 and waves do not
    feel the seabed, preventing numerical blow-up.
    """
    is_scalar = np.ndim(omega_rad_s) == 0 and np.ndim(wavenumber_rad_m) == 0
    omega = np.asarray(omega_rad_s, dtype=np.float64)
    k = np.asarray(wavenumber_rad_m, dtype=np.float64)

    valid_inputs = (omega > 0.0) & (k > 0.0) & np.isfinite(omega) & np.isfinite(k)
    ratio = np.full(np.broadcast_shapes(omega.shape, k.shape), np.nan, dtype=np.float64)
    c_phase = np.full_like(ratio, np.nan)

    safe_k = np.where(valid_inputs, k, 1.0)
    raw_ratio = (omega ** 2) / (g * safe_k)
    ratio = np.where(valid_inputs, raw_ratio, np.nan)
    c_phase = np.where(valid_inputs, omega / safe_k, np.nan)

    in_domain = valid_inputs & (ratio > min_ratio) & (ratio < max_ratio)
    depth = np.full_like(ratio, np.nan)
    clipped_ratio = np.where(in_domain, ratio, 0.5)
    depth[in_domain] = np.arctanh(clipped_ratio[in_domain]) / np.where(in_domain, k, 1.0)[in_domain]

    if is_scalar:
        ok = bool(in_domain.item())
        r_val = float(ratio.item())
        if not bool(valid_inputs.item()):
            reason = "Non-positive or non-finite omega/wavenumber"
        elif r_val >= max_ratio:
            reason = f"Deep-water / breaking limit reached (omega^2/(g*k)={r_val:.4f} >= {max_ratio})"
        elif r_val <= min_ratio:
            reason = f"Shallow dispersion ratio below floor ({r_val:.4f} <= {min_ratio})"
        else:
            reason = "Valid intermediate/shallow dispersion inversion"
        return UBathyResult(
            depth_m=float(depth.item()),
            phase_speed_mps=float(c_phase.item()),
            dispersion_ratio=r_val,
            valid_mask=ok,
            reason=reason,
        )

    n_deep = int(np.sum(valid_inputs & (ratio >= max_ratio)))
    return UBathyResult(
        depth_m=depth,
        phase_speed_mps=c_phase,
        dispersion_ratio=ratio,
        valid_mask=in_domain,
        reason=f"Inverted {int(np.sum(in_domain))}/{in_domain.size} points ({n_deep} deep-water rejected)",
    )


def screen_lspiv_continuity(
    discharge_m3_s: float,
    surface_velocity_mps: float,
    channel_width_m: float,
    alpha_surface_to_mean: float = 0.85,
    acoustic_depth_m: float | None = None,
    max_relative_error: float = 0.25,
) -> LSPIVContinuityResult:
    """Estimate reach-averaged depth from RIVeR LSPIV continuity Q = W * h * (alpha * v_surf)."""
    if discharge_m3_s <= 0.0 or surface_velocity_mps <= 0.0 or channel_width_m <= 0.0:
        raise ValueError("discharge_m3_s, surface_velocity_mps, and channel_width_m must be > 0")
    if not (0.5 <= alpha_surface_to_mean <= 1.0):
        raise ValueError("alpha_surface_to_mean must lie in [0.5, 1.0]")

    v_mean = alpha_surface_to_mean * surface_velocity_mps
    est_depth = float(discharge_m3_s / (channel_width_m * v_mean))
    if acoustic_depth_m is None or acoustic_depth_m <= 0.0:
        return LSPIVContinuityResult(
            estimated_depth_m=est_depth,
            acoustic_depth_m=acoustic_depth_m,
            relative_error=None,
            consistent=True,
        )

    rel_err = float(abs(est_depth - acoustic_depth_m) / acoustic_depth_m)
    return LSPIVContinuityResult(
        estimated_depth_m=est_depth,
        acoustic_depth_m=float(acoustic_depth_m),
        relative_error=rel_err,
        consistent=rel_err <= max_relative_error,
    )

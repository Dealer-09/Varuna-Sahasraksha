"""Stage III: uBathy video wave-dispersion inversion (Eq. 4) & 2D RIVeR LSPIV shoal screening."""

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
class VideoUBathyField:
    """Retrieved wave kinematics (omega, wavenumber k) and inverted depth from video cube."""

    peak_omega_rad_s: float
    wavenumber_rad_m: float
    depth_m: float
    dispersion_ratio: float
    valid: bool
    reason: str


@dataclass(frozen=True)
class LSPIVContinuityResult:
    """RIVeR LSPIV discharge continuity check against acoustic sounding depth."""

    estimated_depth_m: float
    acoustic_depth_m: float | None
    relative_error: float | None
    consistent: bool


@dataclass(frozen=True)
class LSPIV2DShoalResult:
    """2D RIVeR continuity-inverted depth and accelerating shoal-constriction mask."""

    depth_grid_m: np.ndarray
    speed_mps: np.ndarray
    flux_divergence_rms: float
    shoal_constriction_mask: np.ndarray


def invert_ubathy_dispersion(
    omega_rad_s: np.ndarray | float,
    wavenumber_rad_m: np.ndarray | float,
    g: float = GRAVITY_MPS2,
    min_ratio: float = 0.01,
    max_ratio: float = 0.985,
) -> UBathyResult:
    """Invert Eq. (4): omega^2 = g * k * tanh(k * h) -> h = arctanh(omega^2 / (g * k)) / k."""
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


def extract_ubathy_dispersion_from_video(
    frames: np.ndarray,
    dx_m: float,
    dy_m: float,
    fps_hz: float,
    min_period_s: float = 2.0,
    max_period_s: float = 18.0,
) -> VideoUBathyField:
    """Extract dominant surface gravity wave (omega, k) from a 3D frame stack (T, H, W) via 3D FFT."""
    cube = np.asarray(frames, dtype=np.float64)
    if cube.ndim != 3 or min(cube.shape) < 8:
        raise ValueError("frames must have shape (T, H, W) with >= 8 samples along each axis")
    if dx_m <= 0.0 or dy_m <= 0.0 or fps_hz <= 0.0:
        raise ValueError("dx_m, dy_m, and fps_hz must be positive")

    n_t, n_y, n_x = cube.shape
    cube = cube - np.mean(cube, axis=0, keepdims=True)
    # Apply separable Hann window to avoid FFT spectral leakage across tiles
    win_t = np.hanning(n_t)[:, None, None]
    win_y = np.hanning(n_y)[None, :, None]
    win_x = np.hanning(n_x)[None, None, :]
    spec = np.fft.rfftn(cube * win_t * win_y * win_x, axes=(1, 2, 0))
    power = np.abs(spec) ** 2

    freqs_t = np.fft.rfftfreq(n_t, d=1.0 / fps_hz)
    kx = np.fft.fftfreq(n_x, d=dx_m) * (2.0 * np.pi)
    ky = np.fft.fftfreq(n_y, d=dy_m) * (2.0 * np.pi)

    f_mask = (freqs_t >= 1.0 / max_period_s) & (freqs_t <= 1.0 / min_period_s)
    if not np.any(f_mask):
        raise ValueError("No temporal frequencies fall within gravity-wave passband")

    # Find peak (ft, ky, kx) excluding DC spatial mode (0, 0)
    power_band = power.copy()
    power_band[~f_mask, :, :] = 0.0
    power_band[:, 0, 0] = 0.0
    it, iy, ix = np.unravel_index(int(np.argmax(power_band)), power_band.shape)

    omega = float(2.0 * np.pi * freqs_t[it])
    k_mag = float(np.hypot(kx[ix], ky[iy]))
    inv = invert_ubathy_dispersion(omega, k_mag)
    return VideoUBathyField(
        peak_omega_rad_s=omega,
        wavenumber_rad_m=k_mag,
        depth_m=float(inv.depth_m),
        dispersion_ratio=float(inv.dispersion_ratio),
        valid=bool(inv.valid_mask),
        reason=inv.reason,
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


def detect_lspiv_shoal_constrictions(
    u_surf_mps: np.ndarray,
    v_surf_mps: np.ndarray,
    dx_m: float,
    dy_m: float,
    lad_anchor_m: float,
    alpha_surface_to_mean: float = 0.85,
    shoal_depth_ratio_threshold: float = 0.70,
) -> LSPIV2DShoalResult:
    """Apply 2D RIVeR steady continuity div(h * alpha * U_surf) = 0 anchored to IWAI LAD.

    Across uniform reach discharge, continuity implies depth varies inversely with speed
    along flow streamlines, while checking div(h * alpha * U_surf) residual consistency and
    flagging accelerating shoal constrictions where h <= shoal_depth_ratio_threshold * median(h).
    """
    u = np.asarray(u_surf_mps, dtype=np.float64)
    v = np.asarray(v_surf_mps, dtype=np.float64)
    if u.shape != v.shape or u.ndim != 2 or min(u.shape) < 3:
        raise ValueError("u_surf_mps and v_surf_mps must be matching 2D grids (>= 3x3)")
    if lad_anchor_m <= 0.0:
        raise ValueError("lad_anchor_m must be positive")

    speed = np.hypot(u, v)
    v_char = float(np.percentile(speed[speed > 0.05], 50)) if np.any(speed > 0.05) else 1.0
    # Anchor unit discharge q = h_anchor * (alpha * v_char) so minimum depth matches LAD scalar
    v_eff = np.maximum(alpha_surface_to_mean * speed, 1e-3)
    unit_discharge = float(lad_anchor_m) * float(alpha_surface_to_mean * np.max(speed))
    depth_grid = np.clip(unit_discharge / v_eff, 0.2, 50.0)

    qx = depth_grid * alpha_surface_to_mean * u
    qy = depth_grid * alpha_surface_to_mean * v
    dqx_dx = np.gradient(qx, dx_m, axis=1)
    dqy_dy = np.gradient(qy, dy_m, axis=0)
    div_rms = float(np.sqrt(np.mean((dqx_dx + dqy_dy) ** 2)))

    median_h = float(np.median(depth_grid))
    shoal_mask = depth_grid <= (shoal_depth_ratio_threshold * median_h)
    return LSPIV2DShoalResult(
        depth_grid_m=depth_grid,
        speed_mps=speed,
        flux_divergence_rms=div_rms,
        shoal_constriction_mask=shoal_mask,
    )

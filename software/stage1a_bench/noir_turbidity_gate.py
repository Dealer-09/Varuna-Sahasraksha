"""Stage 1A 850 nm NoIR CMOS turbidity optical-extinction gate."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

TSM_EXTINCTION_THRESHOLD_G_M3 = 50.0


@dataclass(frozen=True)
class NoIRTurbidityDecision:
    """Output from 850 nm NoIR optical backscatter TSM gate."""

    nir_reflectance: float
    estimated_tsm_g_m3: float
    optical_valid: bool
    recommended_mode: str


def estimate_tsm_from_850nm(
    nir_reflectance: float,
    scale_g_m3: float = 650.0,
    exponent: float = 1.15,
    offset_g_m3: float = 1.2,
) -> float:
    """Convert calibrated 850 nm NIR water-leaving reflectance to TSM (g/m^3).

    Empirical Nechad-style monotonic power-law proxy used on the Stage 1A bench rig
    to trigger the paper's TSM > 50 g/m^3 optical negative control gate.
    """
    r = max(0.0, float(nir_reflectance))
    if r == 0.0:
        return 0.0
    return float(offset_g_m3 + scale_g_m3 * (r**exponent))


def evaluate_noir_turbidity_gate(
    nir_frame_dn: np.ndarray,
    dark_offset_dn: float = 64.0,
    white_ref_dn: float = 3840.0,
    threshold_g_m3: float = TSM_EXTINCTION_THRESHOLD_G_M3,
) -> NoIRTurbidityDecision:
    """Compute calibrated 850 nm reflectance and disable optical SDB above 50 g/m^3 TSM."""
    arr = np.asarray(nir_frame_dn, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("nir_frame_dn must not be empty")
    denom = float(white_ref_dn - dark_offset_dn)
    if denom <= 0:
        raise ValueError("white_ref_dn must exceed dark_offset_dn")
    # Use median frame count to reject small floating glints/bubbles
    refl = float(np.clip((np.median(arr) - dark_offset_dn) / denom, 0.0, 1.0))
    tsm = estimate_tsm_from_850nm(refl)
    optical_valid = tsm <= threshold_g_m3
    return NoIRTurbidityDecision(
        nir_reflectance=refl,
        estimated_tsm_g_m3=tsm,
        optical_valid=optical_valid,
        recommended_mode="OPTICAL_VALID" if optical_valid else "ACOUSTIC_ONLY_EXTINCTION_GATE",
    )

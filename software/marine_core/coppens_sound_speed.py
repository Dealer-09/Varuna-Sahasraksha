"""Coppens (1981) sound velocity model and conductivity-to-salinity conversion."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EnvironmentalProbeReading:
    """In-situ temperature and salinity measurement from TSYS01/TMP119 + EC probe."""

    temperature_c: float
    ec_uS_cm: float
    depth_m: float = 0.0

    @property
    def salinity_psu(self) -> float:
        return ec_uS_cm_to_salinity_psu(self.ec_uS_cm, self.temperature_c)


def ec_uS_cm_to_salinity_psu(ec_uS_cm: float, temperature_c: float = 25.0) -> float:
    """Convert electrical conductivity (uS/cm) to practical salinity (PSU).

    Uses linear temperature compensation to 25 C (2%/C) followed by standard
    UNESCO PSS-78 polynomial approximation valid from freshwater (<0.1 PSU)
    through full-strength seawater (~35-42 PSU).
    """
    ec = max(0.0, float(ec_uS_cm))
    if ec <= 0.0:
        return 0.0
    # Compensate raw conductivity to 25 C reference
    ec_25 = ec / (1.0 + 0.02 * (float(temperature_c) - 25.0))
    # Seawater S=35 PSU @ 15 C -> C(35,15)=42.914 mS/cm -> @ 25 C = 53.087 mS/cm = 53087 uS/cm
    r25 = ec_25 / 53087.0
    if r25 < 1e-5:
        return 0.0
    s_root = r25**0.5
    salinity = (
        0.0080
        - 0.1692 * s_root
        + 25.3851 * r25
        + 14.0941 * (r25**1.5)
        - 7.0261 * (r25**2.0)
        + 2.7081 * (r25**2.5)
    )
    return max(0.0, float(salinity))


def coppens_sound_speed_mps(
    temperature_c: float,
    salinity_psu: float = 0.0,
    depth_m: float = 0.0,
) -> float:
    """Compute underwater speed of sound v_sound(T, S, D) in m/s per Coppens (1981)."""
    t = float(temperature_c) / 10.0
    s_diff = max(0.0, float(salinity_psu)) - 35.0
    d_km = max(0.0, float(depth_m)) / 1000.0

    v0 = (
        1449.05
        + 45.7 * t
        - 5.21 * (t**2)
        + 0.23 * (t**3)
        + (1.333 - 0.126 * t + 0.009 * (t**2)) * s_diff
    )
    v = (
        v0
        + (16.23 + 0.253 * t) * d_km
        + (0.213 - 0.1 * t) * (d_km**2)
        + (0.016 + 0.0002 * s_diff) * s_diff * t * d_km
    )
    return float(v)


def coppens_sound_speed_mm_s(
    temperature_c: float,
    salinity_psu: float = 0.0,
    depth_m: float = 0.0,
) -> int:
    """Return Coppens speed of sound rounded to uint32 mm/s for Ping Protocol msg 1002."""
    return int(round(coppens_sound_speed_mps(temperature_c, salinity_psu, depth_m) * 1000.0))

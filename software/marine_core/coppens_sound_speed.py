"""Coppens (1981) sound velocity model, EC salinity conversion, and stratified cast integration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

PING2_MAX_OPERATING_TEMP_C = 30.0
STRATIFIED_FLOW_DEPTH_M = 5.0


@dataclass(frozen=True)
class EnvironmentalProbeReading:
    """In-situ temperature and salinity measurement from TSYS01/TMP119 + EC probe."""

    temperature_c: float
    ec_uS_cm: float
    depth_m: float = 0.0
    enclosure_temp_c: float | None = None

    @property
    def salinity_psu(self) -> float:
        return ec_uS_cm_to_salinity_psu(self.ec_uS_cm, self.temperature_c)

    @property
    def ping2_thermal_exceeded(self) -> bool:
        """Flag when water or canister temperature exceeds Ping2 0..30 C rated envelope."""
        t_check = max(
            self.temperature_c,
            self.enclosure_temp_c if self.enclosure_temp_c is not None else self.temperature_c,
        )
        return t_check > PING2_MAX_OPERATING_TEMP_C


@dataclass(frozen=True)
class SoundSpeedCastPoint:
    """Single depth sample from a periodic vertical CTD/EC cast in stratified (>5 m) flow."""

    depth_m: float
    temperature_c: float
    salinity_psu: float


def ec_uS_cm_to_salinity_psu(ec_uS_cm: float, temperature_c: float = 25.0) -> float:
    """Convert electrical conductivity (uS/cm) to practical salinity (PSU)."""
    ec = max(0.0, float(ec_uS_cm))
    if ec <= 0.0:
        return 0.0
    ec_25 = ec / (1.0 + 0.02 * (float(temperature_c) - 25.0))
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


def harmonic_mean_sound_speed_mps(
    cast_profile: Sequence[SoundSpeedCastPoint],
    target_depth_m: float,
) -> float:
    """Compute travel-time harmonic mean sound speed across a stratified salt-wedge cast.

    Surface EC probes are valid for well-mixed reaches (<5 m); deeper stratified salt-wedge
    estuaries integrate layer slownesses dz / v(z) down to `target_depth_m`.
    """
    if not cast_profile:
        raise ValueError("cast_profile must contain at least one depth sample")
    pts = sorted(cast_profile, key=lambda p: p.depth_m)
    z_max = max(float(target_depth_m), 1e-3)
    if len(pts) == 1 or z_max <= pts[0].depth_m:
        p0 = pts[0]
        return coppens_sound_speed_mps(p0.temperature_c, p0.salinity_psu, depth_m=z_max * 0.5)

    depths = [0.0] + [p.depth_m for p in pts]
    speeds = [coppens_sound_speed_mps(pts[0].temperature_c, pts[0].salinity_psu, depth_m=0.0)]
    speeds += [coppens_sound_speed_mps(p.temperature_c, p.salinity_psu, depth_m=p.depth_m) for p in pts]

    total_time = 0.0
    covered = 0.0
    for i in range(len(depths) - 1):
        z0, z1 = depths[i], min(depths[i + 1], z_max)
        if z1 <= z0:
            continue
        dz = z1 - z0
        v_mid = 0.5 * (speeds[i] + speeds[i + 1])
        total_time += dz / v_mid
        covered += dz
        if depths[i + 1] >= z_max:
            break

    if covered < z_max:
        dz = z_max - covered
        total_time += dz / speeds[-1]
        covered = z_max

    return float(covered / total_time)

"""Ping2 + BMI270 tilt + Coppens + ZED-F9P orthometric depth fusion (Eqs. 5 & 6)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from software.marine_core.coppens_sound_speed import (
    PING2_MAX_OPERATING_TEMP_C,
    STRATIFIED_FLOW_DEPTH_M,
    EnvironmentalProbeReading,
    SoundSpeedCastPoint,
    coppens_sound_speed_mps,
    harmonic_mean_sound_speed_mps,
)
from software.marine_core.ping2_driver import PingProfilePacket
from software.marine_core.rtk_f9p import RTKEpoch

MAX_VALID_TILT_DEG = 15.0
NOMINAL_SONAR_SOUND_SPEED_MPS = 1500.0


@dataclass(frozen=True)
class IMUAttitude:
    """Attitude from BMI270 IMU mounted on Visible PRU card (Node 0x2C)."""

    roll_deg: float
    pitch_deg: float


@dataclass(frozen=True)
class FusedSounding:
    """Fully georeferenced and calibrated acoustic sounding with safety/QA diagnostics."""

    accepted: bool
    rejection_reason: str | None
    v_sound_mps: float
    d_raw_m: float
    d_vert_m: float | None
    z_bed_m: float | None
    z_rtk_m: float
    l_ant_m: float
    roll_deg: float
    pitch_deg: float
    fluid_mud_flag: bool
    thermal_warning: bool = False
    thermal_message: str | None = None
    stratified_cast_recommended: bool = False


def compute_vertical_depth(
    d_raw_m: float,
    v_sound_mps: float,
    roll_deg: float,
    pitch_deg: float,
    max_tilt_deg: float = MAX_VALID_TILT_DEG,
) -> tuple[bool, float | None, str | None]:
    """Compute Eq. (5) tilt- and sound-speed-corrected vertical water depth."""
    if abs(roll_deg) > max_tilt_deg or abs(pitch_deg) > max_tilt_deg:
        return False, None, f"TILT_EXCEEDED_15DEG (roll={roll_deg:.2f}, pitch={pitch_deg:.2f})"
    if d_raw_m <= 0.0:
        return False, None, "NON_POSITIVE_RAW_RANGE"
    d_vert = (
        float(d_raw_m)
        * (float(v_sound_mps) / NOMINAL_SONAR_SOUND_SPEED_MPS)
        * math.cos(math.radians(roll_deg))
        * math.cos(math.radians(pitch_deg))
    )
    return True, d_vert, None


def fuse_ping_imu_rtk(
    ping: PingProfilePacket,
    imu: IMUAttitude,
    env: EnvironmentalProbeReading,
    rtk: RTKEpoch,
    l_ant_m: float = 0.500,
    require_rtk_fixed: bool = True,
    sound_speed_cast: Sequence[SoundSpeedCastPoint] | None = None,
) -> FusedSounding:
    """Apply Eqs. (5)-(6) with thermal (>30 C) & stratified (>5 m) cast checks."""
    d_raw_m = ping.distance_mm / 1000.0
    if sound_speed_cast and d_raw_m > STRATIFIED_FLOW_DEPTH_M:
        v_sound = harmonic_mean_sound_speed_mps(sound_speed_cast, d_raw_m)
        cast_needed = False
    else:
        v_sound = coppens_sound_speed_mps(env.temperature_c, env.salinity_psu, depth_m=d_raw_m * 0.5)
        cast_needed = d_raw_m > STRATIFIED_FLOW_DEPTH_M and not sound_speed_cast

    thermal_warn = env.ping2_thermal_exceeded
    thermal_msg = (
        f"PING2_TEMP_EXCEEDED_30C (water={env.temperature_c:.1f}C, enc={env.enclosure_temp_c})"
        if thermal_warn
        else None
    )

    ok_tilt, d_vert, reason = compute_vertical_depth(d_raw_m, v_sound, imu.roll_deg, imu.pitch_deg)
    if not ok_tilt or d_vert is None:
        return FusedSounding(
            accepted=False,
            rejection_reason=reason,
            v_sound_mps=v_sound,
            d_raw_m=d_raw_m,
            d_vert_m=None,
            z_bed_m=None,
            z_rtk_m=rtk.orthometric_height_m,
            l_ant_m=l_ant_m,
            roll_deg=imu.roll_deg,
            pitch_deg=imu.pitch_deg,
            fluid_mud_flag=ping.fluid_mud_flag,
            thermal_warning=thermal_warn,
            thermal_message=thermal_msg,
            stratified_cast_recommended=cast_needed,
        )
    if require_rtk_fixed and not rtk.is_rtk_fixed:
        return FusedSounding(
            accepted=False,
            rejection_reason=f"RTK_NOT_FIXED (fix={rtk.fix_quality.name}, age={rtk.diff_age_s:.1f}s)",
            v_sound_mps=v_sound,
            d_raw_m=d_raw_m,
            d_vert_m=d_vert,
            z_bed_m=None,
            z_rtk_m=rtk.orthometric_height_m,
            l_ant_m=l_ant_m,
            roll_deg=imu.roll_deg,
            pitch_deg=imu.pitch_deg,
            fluid_mud_flag=ping.fluid_mud_flag,
            thermal_warning=thermal_warn,
            thermal_message=thermal_msg,
            stratified_cast_recommended=cast_needed,
        )
    z_bed = float(rtk.orthometric_height_m) - float(l_ant_m) - d_vert
    return FusedSounding(
        accepted=True,
        rejection_reason=None,
        v_sound_mps=v_sound,
        d_raw_m=d_raw_m,
        d_vert_m=d_vert,
        z_bed_m=z_bed,
        z_rtk_m=rtk.orthometric_height_m,
        l_ant_m=l_ant_m,
        roll_deg=imu.roll_deg,
        pitch_deg=imu.pitch_deg,
        fluid_mud_flag=ping.fluid_mud_flag,
        thermal_warning=thermal_warn,
        thermal_message=thermal_msg,
        stratified_cast_recommended=cast_needed,
    )

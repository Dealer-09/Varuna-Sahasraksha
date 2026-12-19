"""Ping2 + BMI270 tilt + Coppens + ZED-F9P orthometric depth fusion (Eqs. 5 & 6).

Sound-speed correction contract (prevents double-correction):
- If the Ping2 stays at nominal 1500 m/s (`sonar_sound_speed_is_nominal=True`),
  software scales `d_raw_m * (v_sound_mps / 1500.0)`.
- If Ping Protocol msg 1002 (`set_speed_of_sound`) was already sent to the Ping2
  (`sonar_sound_speed_is_nominal=False`), only tilt projection `cos(roll) * cos(pitch)`
  is applied so sound speed is never corrected twice.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Sequence

from software.marine_core.coppens_sound_speed import (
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

QualityTier = Literal["VERIFIED_HARD_BED", "LOW_CONF_FLUID_MUD", "REJECTED"]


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
    quality_tier: QualityTier = "REJECTED"
    sound_speed_applied_in_sw: bool = True


def compute_vertical_depth(
    d_raw_m: float,
    v_sound_mps: float,
    roll_deg: float,
    pitch_deg: float,
    max_tilt_deg: float = MAX_VALID_TILT_DEG,
    sonar_sound_speed_is_nominal: bool = True,
) -> tuple[bool, float | None, str | None]:
    """Compute Eq. (5) tilt-projected vertical water depth without double-scaling sound speed."""
    if abs(roll_deg) > max_tilt_deg or abs(pitch_deg) > max_tilt_deg:
        return False, None, f"TILT_EXCEEDED_15DEG (roll={roll_deg:.2f}, pitch={pitch_deg:.2f})"
    if d_raw_m <= 0.0:
        return False, None, "NON_POSITIVE_RAW_RANGE"
    speed_factor = (
        float(v_sound_mps) / NOMINAL_SONAR_SOUND_SPEED_MPS
        if sonar_sound_speed_is_nominal
        else 1.0
    )
    d_vert = (
        float(d_raw_m)
        * speed_factor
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
    sonar_sound_speed_is_nominal: bool = True,
    reject_fluid_mud: bool = True,
    enforce_thermal_cutoff: bool = True,
) -> FusedSounding:
    """Apply Eqs. (5)-(6) with single sound-speed scaling, fluid-mud & thermal (>30 C) gating."""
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

    if enforce_thermal_cutoff and thermal_warn:
        return FusedSounding(
            accepted=False,
            rejection_reason=thermal_msg,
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
            quality_tier="REJECTED",
            sound_speed_applied_in_sw=sonar_sound_speed_is_nominal,
        )

    ok_tilt, d_vert, reason = compute_vertical_depth(
        d_raw_m,
        v_sound,
        imu.roll_deg,
        imu.pitch_deg,
        sonar_sound_speed_is_nominal=sonar_sound_speed_is_nominal,
    )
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
            quality_tier="REJECTED",
            sound_speed_applied_in_sw=sonar_sound_speed_is_nominal,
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
            quality_tier="REJECTED",
            sound_speed_applied_in_sw=sonar_sound_speed_is_nominal,
        )

    if ping.fluid_mud_flag and reject_fluid_mud:
        return FusedSounding(
            accepted=False,
            rejection_reason="FLUID_MUD_LUTOCLINE (broadened/dual-peak soft mud echo)",
            v_sound_mps=v_sound,
            d_raw_m=d_raw_m,
            d_vert_m=d_vert,
            z_bed_m=None,
            z_rtk_m=rtk.orthometric_height_m,
            l_ant_m=l_ant_m,
            roll_deg=imu.roll_deg,
            pitch_deg=imu.pitch_deg,
            fluid_mud_flag=True,
            thermal_warning=thermal_warn,
            thermal_message=thermal_msg,
            stratified_cast_recommended=cast_needed,
            quality_tier="LOW_CONF_FLUID_MUD",
            sound_speed_applied_in_sw=sonar_sound_speed_is_nominal,
        )

    z_bed = float(rtk.orthometric_height_m) - float(l_ant_m) - d_vert
    tier: QualityTier = "LOW_CONF_FLUID_MUD" if ping.fluid_mud_flag else "VERIFIED_HARD_BED"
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
        quality_tier=tier,
        sound_speed_applied_in_sw=sonar_sound_speed_is_nominal,
    )

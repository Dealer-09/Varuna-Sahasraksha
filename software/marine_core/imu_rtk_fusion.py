"""Ping2 + BMI270 tilt + Coppens + ZED-F9P orthometric depth fusion (Eqs. 5 & 6)."""

from __future__ import annotations

from dataclasses import dataclass
import math

from software.marine_core.coppens_sound_speed import (
    EnvironmentalProbeReading,
    coppens_sound_speed_mps,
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
    """Fully georeferenced and calibrated acoustic sounding."""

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


def compute_vertical_depth(
    d_raw_m: float,
    v_sound_mps: float,
    roll_deg: float,
    pitch_deg: float,
    max_tilt_deg: float = MAX_VALID_TILT_DEG,
) -> tuple[bool, float | None, str | None]:
    """Compute Eq. (5) tilt- and sound-speed-corrected vertical water depth.

    d_vert = d_raw * [v_sound(T, S, D) / 1500] * cos(phi) * cos(theta),
    rejecting any sounding where |roll| > 15 deg or |pitch| > 15 deg.
    """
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
) -> FusedSounding:
    """Apply Eqs. (5)-(6) to fuse Ping2 + BMI270 + Coppens + ZED-F9P RTK height."""
    d_raw_m = ping.distance_mm / 1000.0
    v_sound = coppens_sound_speed_mps(env.temperature_c, env.salinity_psu, depth_m=d_raw_m * 0.5)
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
        )
    # Eq. (6): Z_bed = Z_RTK - L_ant - d_vert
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
    )

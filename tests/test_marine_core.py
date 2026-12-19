"""Unit tests for salvaged OreSat-to-Varuna marine core avionics modules."""

from __future__ import annotations

import math
import struct

import pytest

from software.configs.registry import EXCLUDED_SPACE_MODULES, load_varuna_cards
from software.marine_core.coppens_sound_speed import (
    EnvironmentalProbeReading,
    SoundSpeedCastPoint,
    coppens_sound_speed_mm_s,
    coppens_sound_speed_mps,
    ec_uS_cm_to_salinity_psu,
    harmonic_mean_sound_speed_mps,
)
from software.marine_core.imu_rtk_fusion import IMUAttitude, compute_vertical_depth, fuse_ping_imu_rtk
from software.marine_core.ping2_driver import (
    MSG_PROFILE,
    MSG_SET_SPEED_OF_SOUND,
    analyze_fluid_mud_echo,
    build_set_speed_of_sound_packet,
    decode_ping_packet,
    decode_profile_packet,
    encode_ping_packet,
)
from software.marine_core.rtk_f9p import GNSSFixQuality, parse_nmea_gga, verify_nmea_checksum
from software.marine_core.usv_safety_cutoff import USVSafetyWatchdog


def _nmea(body: str) -> str:
    cs = 0
    for ch in body:
        cs ^= ord(ch)
    return f"${body}*{cs:02X}"


def test_varuna_card_registry_excludes_space_hardware() -> None:
    cards = load_varuna_cards()
    assert {"main_avionics", "battery_eps", "visible_pru_imu", "marine_payload"}.issubset(cards.keys())
    for excluded in EXCLUDED_SPACE_MODULES:
        assert excluded not in cards
    assert cards["main_avionics"].node_id == 1
    assert cards["battery_eps"].node_id == 4
    assert cards["visible_pru_imu"].node_id == 44


def test_coppens_sound_speed_fresh_and_marine() -> None:
    s_fresh = ec_uS_cm_to_salinity_psu(150.0, temperature_c=25.0)
    s_sea = ec_uS_cm_to_salinity_psu(53087.0, temperature_c=25.0)
    assert s_fresh < 0.2
    assert 34.5 <= s_sea <= 35.5

    c_fresh = coppens_sound_speed_mps(temperature_c=20.0, salinity_psu=0.0, depth_m=1.0)
    c_sea = coppens_sound_speed_mps(temperature_c=25.0, salinity_psu=35.0, depth_m=10.0)
    assert 1480.0 <= c_fresh <= 1486.0
    assert c_sea > c_fresh
    assert coppens_sound_speed_mm_s(25.0, 35.0, 10.0) == int(round(c_sea * 1000.0))


def test_ping2_binary_protocol_roundtrip_and_fluid_mud_flag() -> None:
    frame = build_set_speed_of_sound_packet(1524100, dst_device_id=1)
    assert frame[:2] == b"BR"
    msg_id, src, dst, payload = decode_ping_packet(frame)
    assert msg_id == MSG_SET_SPEED_OF_SOUND
    assert dst == 1
    assert struct.unpack("<I", payload)[0] == 1524100

    # Corrupt checksum byte
    bad = bytearray(frame)
    bad[-1] ^= 0xFF
    with pytest.raises(ValueError):
        decode_ping_packet(bytes(bad))

    # Crisp sand bed echo -> fluid_mud_flag False
    crisp_prof = bytes([10, 12, 240, 200, 15, 10, 8, 8, 8, 8])
    p_crisp = struct.pack("<IHHIIIIH", 4500, 95, 1200, 101, 0, 1524000, 1, len(crisp_prof)) + crisp_prof
    pkt_crisp = decode_profile_packet(encode_ping_packet(MSG_PROFILE, p_crisp))
    assert pkt_crisp.distance_mm == 4500
    assert pkt_crisp.fluid_mud_flag is False

    # Broad multi-peak low-confidence mud column -> fluid_mud_flag True
    broad_mud = bytes([40] * 4 + [200] * 12 + [30] * 8 + [175] * 12 + [20] * 8)
    flagged, fwhm, sec_ratio = analyze_fluid_mud_echo(broad_mud, confidence_pct=45)
    assert flagged is True
    assert fwhm >= 18.0 or sec_ratio >= 0.45

    p_mud = struct.pack("<IHHIIIIH", 3800, 45, 1500, 102, 0, 1500000, 3, len(broad_mud)) + broad_mud
    pkt_mud = decode_profile_packet(encode_ping_packet(MSG_PROFILE, p_mud))
    assert pkt_mud.fluid_mud_flag is True


def test_rtk_gga_and_imu_tilt_fusion() -> None:
    gga = _nmea("GNGGA,061530.00,1528.4521,N,07348.1204,E,4,18,0.6,1.250,M,-68.40,M,1.0,0000")
    assert verify_nmea_checksum(gga) is True
    assert verify_nmea_checksum(gga[:-2] + "00") is False

    rtk = parse_nmea_gga(gga)
    assert rtk.fix_quality == GNSSFixQuality.RTK_FIXED
    assert math.isclose(rtk.lat_deg, 15.0 + 28.4521 / 60.0, rel_tol=1e-6)
    assert math.isclose(rtk.lon_deg, 73.0 + 48.1204 / 60.0, rel_tol=1e-6)
    assert math.isclose(rtk.orthometric_height_m, 1.250, abs_tol=1e-6)

    ok, d_vert, _ = compute_vertical_depth(5.0, 1500.0, roll_deg=6.0, pitch_deg=0.0)
    assert ok is True
    assert math.isclose(d_vert, 5.0 * math.cos(math.radians(6.0)), abs_tol=1e-6)

    ok_bad, d_bad, reason = compute_vertical_depth(5.0, 1500.0, roll_deg=15.5, pitch_deg=2.0)
    assert ok_bad is False
    assert d_bad is None
    assert reason is not None

    prof = bytes([10, 220, 200, 12, 10])
    payload = struct.pack("<IHHIIIIH", 5000, 96, 1200, 10, 0, 1525000, 1, len(prof)) + prof
    ping = decode_profile_packet(encode_ping_packet(MSG_PROFILE, payload))
    env = EnvironmentalProbeReading(temperature_c=26.0, ec_uS_cm=48000.0, depth_m=5.0)

    fused = fuse_ping_imu_rtk(ping, IMUAttitude(roll_deg=3.0, pitch_deg=-4.0), env=env, rtk=rtk, l_ant_m=0.50)
    assert fused.accepted is True
    assert fused.d_vert_m is not None
    assert math.isclose(fused.z_bed_m, rtk.orthometric_height_m - 0.50 - fused.d_vert_m, abs_tol=1e-6)

    # Reject RTK Float when RTK Fixed is required
    gga_float = _nmea("GNGGA,061531.00,1528.4521,N,07348.1204,E,5,14,0.8,1.250,M,-68.40,M,2.0,0000")
    rtk_float = parse_nmea_gga(gga_float)
    rejected_rtk = fuse_ping_imu_rtk(ping, IMUAttitude(0.0, 0.0), env=env, rtk=rtk_float, require_rtk_fixed=True)
    assert rejected_rtk.accepted is False

    # Stratified >5 m flow cast + 32 C Ping2 thermal cutoff (rejects sounding by default)
    p8 = struct.pack("<IHHIIIIH", 8000, 95, 1200, 11, 0, 1525000, 1, len(prof)) + prof
    ping_deep = decode_profile_packet(encode_ping_packet(MSG_PROFILE, p8))
    env_hot = EnvironmentalProbeReading(temperature_c=32.0, ec_uS_cm=22000.0, depth_m=8.0, enclosure_temp_c=33.5)
    fused_hot = fuse_ping_imu_rtk(ping_deep, IMUAttitude(0.0, 0.0), env=env_hot, rtk=rtk)
    assert fused_hot.thermal_warning is True
    assert fused_hot.accepted is False
    assert fused_hot.stratified_cast_recommended is True

    cast = [
        SoundSpeedCastPoint(0.5, 32.0, 12.0),
        SoundSpeedCastPoint(4.0, 29.0, 24.0),
        SoundSpeedCastPoint(8.0, 26.5, 33.0),
    ]
    v_harm = harmonic_mean_sound_speed_mps(cast, 8.0)
    fused_cast = fuse_ping_imu_rtk(
        ping_deep, IMUAttitude(0.0, 0.0), env=env_hot, rtk=rtk, sound_speed_cast=cast, enforce_thermal_cutoff=False
    )
    assert fused_cast.stratified_cast_recommended is False
    assert math.isclose(fused_cast.v_sound_mps, v_harm, abs_tol=1e-6)

    # Prevent double sound-speed correction when Ping2 already updated via msg 1002
    fused_nominal = fuse_ping_imu_rtk(ping, IMUAttitude(0.0, 0.0), env=env, rtk=rtk, sonar_sound_speed_is_nominal=True)
    fused_precorr = fuse_ping_imu_rtk(ping, IMUAttitude(0.0, 0.0), env=env, rtk=rtk, sonar_sound_speed_is_nominal=False)
    assert fused_nominal.sound_speed_applied_in_sw is True
    assert fused_precorr.sound_speed_applied_in_sw is False
    assert math.isclose(fused_precorr.d_vert_m, 5.0, abs_tol=1e-6)
    assert fused_nominal.d_vert_m > fused_precorr.d_vert_m

    # Fluid-mud rejection (#26) & per-platform lever-arm configs (#11)
    broad_mud = bytes([40] * 4 + [200] * 12 + [30] * 8 + [175] * 12 + [20] * 8)
    p_mud = struct.pack("<IHHIIIIH", 3800, 45, 1500, 102, 0, 1500000, 3, len(broad_mud)) + broad_mud
    pkt_mud = decode_profile_packet(encode_ping_packet(MSG_PROFILE, p_mud))
    mud_rej = fuse_ping_imu_rtk(pkt_mud, IMUAttitude(0.0, 0.0), env=env, rtk=rtk)
    assert mud_rej.accepted is False
    assert mud_rej.z_bed_m is None
    assert mud_rej.quality_tier == "LOW_CONF_FLUID_MUD"
    mud_diag = fuse_ping_imu_rtk(pkt_mud, IMUAttitude(0.0, 0.0), env=env, rtk=rtk, reject_fluid_mud=False)
    assert mud_diag.accepted is True and mud_diag.quality_tier == "LOW_CONF_FLUID_MUD"

    from software.configs.platforms import load_platform_config
    assert math.isclose(load_platform_config("core_1u").l_ant_m, 0.500)
    assert math.isclose(load_platform_config("usv").l_ant_m, 0.932)
    assert math.isclose(load_platform_config("ferry").l_ant_m, 1.831)


def test_usv_safety_watchdog_2s_timeout() -> None:
    now = [10.0]
    gpio_log: list[bool] = []
    wd = USVSafetyWatchdog(timeout_s=2.0, clock=lambda: now[0], gpio_writer=gpio_log.append)

    # Starts safe / cut off before first heartbeat
    s0 = wd.evaluate(requested_pwm_us=1750)
    assert s0.cutoff_asserted is True
    assert s0.esc_pwm_us == 1500

    wd.feed_heartbeat(armed=True)
    now[0] = 11.8  # < 2.0s elapsed
    s1 = wd.evaluate(requested_pwm_us=1750)
    assert s1.cutoff_asserted is False
    assert s1.esc_pwm_us == 1750

    now[0] = 12.1  # 2.1s elapsed >= 2.0s -> cutoff asserts!
    s2 = wd.evaluate(requested_pwm_us=1750)
    assert s2.cutoff_asserted is True
    assert s2.esc_pwm_us == 1500

    wd.feed_heartbeat(armed=True)
    wd.disarm()
    s3 = wd.evaluate(requested_pwm_us=1750)
    assert s3.cutoff_asserted is True
    assert False in gpio_log and True in gpio_log

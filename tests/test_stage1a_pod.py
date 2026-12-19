"""Unit tests for Stage 1A tabletop bench pod and Varuna pod supervisor / PRU camera services."""

from __future__ import annotations

import math
import struct

import numpy as np

from software.marine_core.coppens_sound_speed import EnvironmentalProbeReading
from software.marine_core.imu_rtk_fusion import IMUAttitude
from software.marine_core.ping2_driver import MSG_PROFILE, decode_profile_packet, encode_ping_packet
from software.marine_core.rtk_f9p import parse_nmea_gga
from software.pod_services.pod_orchestrator import FRAMCheckpointStore, VarunaPodOrchestrator, VarunaPodState
from software.pod_services.prucam_frame_tagger import tag_ar0134_frame
from software.stage1a_bench.bench_logger import evaluate_stage1a_batch, run_bench_sample
from software.stage1a_bench.cpl_servo import CPLGlareController
from software.stage1a_bench.noir_turbidity_gate import TSM_EXTINCTION_THRESHOLD_G_M3, evaluate_noir_turbidity_gate
from software.stage1a_bench.sensors_tank import MPU6050Reader, VL53L1XReader


def _nmea(body: str) -> str:
    cs = 0
    for ch in body:
        cs ^= ord(ch)
    return f"${body}*{cs:02X}"


def test_cpl_servo_and_noir_turbidity_gate() -> None:
    pwm_writes: list[int] = []
    cpl = CPLGlareController(pwm_writer=pwm_writes.append)
    scan = cpl.sweep_minimum_glare(lambda a: ((a - 70.0) / 180.0) ** 2 + 0.03, step_deg=10.0)
    assert math.isclose(scan.optimal_angle_deg, 70.0, abs_tol=1e-6)
    assert scan.min_glare_fraction < 0.04
    assert len(pwm_writes) >= 19

    clear = evaluate_noir_turbidity_gate(np.full((12, 12), 130.0))
    assert clear.estimated_tsm_g_m3 <= TSM_EXTINCTION_THRESHOLD_G_M3
    assert clear.optical_valid is True

    turbid = evaluate_noir_turbidity_gate(np.full((12, 12), 900.0))
    assert turbid.estimated_tsm_g_m3 > TSM_EXTINCTION_THRESHOLD_G_M3
    assert turbid.optical_valid is False


def test_stage1a_bench_logger_batch() -> None:
    mpu = MPU6050Reader()
    mpu.set_mock_attitude(roll_deg=1.5, pitch_deg=-1.0)
    vl53 = VL53L1XReader(mock_distance_m=0.35)
    cpl = CPLGlareController()

    s1 = run_bench_sample(
        ground_truth_depth_m=0.80,
        apparent_depth_m=0.80 / 1.333,
        nir_frame_dn=np.full((8, 8), 140.0),
        mpu=mpu,
        vl53=vl53,
        cpl=cpl,
    )
    s2 = run_bench_sample(
        ground_truth_depth_m=1.20,
        apparent_depth_m=1.20 / 1.333,
        nir_frame_dn=np.full((8, 8), 950.0),
        mpu=mpu,
        vl53=vl53,
        cpl=cpl,
    )
    summary = evaluate_stage1a_batch([s1, s2])
    assert summary["n_total"] == 2
    assert summary["n_valid"] == 1
    assert summary["rmse_m"] < 1e-3


def test_pod_orchestrator_state_and_prucam_tagger() -> None:
    fram = FRAMCheckpointStore()
    orch = VarunaPodOrchestrator()
    fram.write_state({"state": "SURVEYING", "epoch": 12})
    assert fram.read_state() == {"state": "SURVEYING", "epoch": 12}

    nodes = orch.enable_payload_nodes()
    assert len(nodes) >= 2

    state_ok = orch.set_battery_voltages_mv(7400, 7350)
    assert state_ok != VarunaPodState.LOW_BATTERY_SAFE
    state_low = orch.set_battery_voltages_mv(6400, 6450)
    assert state_low == VarunaPodState.LOW_BATTERY_SAFE

    env = EnvironmentalProbeReading(26.0, 48000.0, 4.0)
    cal_pkt = orch.build_ping2_calibration_command(env)
    assert cal_pkt[:2] == b"BR"

    prof = bytes([10, 220, 200, 12, 10])
    payload = struct.pack("<IHHIIIIH", 4000, 95, 1200, 5, 0, 1525000, 1, len(prof)) + prof
    ping = decode_profile_packet(encode_ping_packet(MSG_PROFILE, payload))
    rtk = parse_nmea_gga(_nmea("GNGGA,061530.00,1528.4521,N,07348.1204,E,4,18,0.6,1.250,M,-68.40,M,1.0,0000"))

    orch.set_battery_voltages_mv(7600, 7600)
    sounding = orch.process_survey_epoch(ping, IMUAttitude(1.0, 1.0), env=env, rtk=rtk, telemetry_ok=True)
    assert sounding.accepted is True
    # Since build_ping2_calibration_command ran above, orchestrator avoided double sound-speed scaling
    assert sounding.sound_speed_applied_in_sw is False
    # >30 C inhibits Ping2 TX (returns False) & 45 C drops to STANDBY
    assert orch.check_thermal_budget(32.0, 34.0) is False
    assert orch.ping2_thermal_alert is True and orch.ping2_tx_inhibited is True
    assert orch.check_thermal_budget(32.0, 46.0) is False
    assert orch.state == VarunaPodState.STANDBY
    orch.save_state()
    assert orch.restore_state() in (VarunaPodState.SURVEY_ACTIVE, VarunaPodState.STANDBY)

    good_img = np.full((32, 32), 110, dtype=np.uint8)
    tagged_ok = tag_ar0134_frame(1, good_img, 100.5, IMUAttitude(3.0, -2.0))
    assert tagged_ok.usable_for_sfm is True

    glint_img = np.full((32, 32), 255, dtype=np.uint8)
    tagged_glint = tag_ar0134_frame(2, glint_img, 101.0, IMUAttitude(2.0, 0.0))
    assert tagged_glint.usable_for_sfm is False

    tagged_tilt = tag_ar0134_frame(3, good_img, 101.5, IMUAttitude(18.0, 0.0))
    assert tagged_tilt.usable_for_sfm is False

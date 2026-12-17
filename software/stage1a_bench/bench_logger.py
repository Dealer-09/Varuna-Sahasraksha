"""Synchronized Stage 1A tabletop tank trial runner and LE95 accuracy verifier."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from software.stage1a_bench.cpl_servo import CPLGlareController
from software.stage1a_bench.noir_turbidity_gate import (
    NoIRTurbidityDecision,
    evaluate_noir_turbidity_gate,
)
from software.stage1a_bench.sensors_tank import MPU6050Reader, VL53L1XReader


@dataclass(frozen=True)
class BenchTrialSample:
    """Single synchronized tank measurement record."""

    ground_truth_depth_m: float
    tof_standoff_m: float
    apparent_depth_m: float
    corrected_depth_m: float
    roll_deg: float
    pitch_deg: float
    cpl_angle_deg: float
    glare_fraction: float
    turbidity_decision: NoIRTurbidityDecision


def evaluate_stage1a_batch(samples: list[BenchTrialSample]) -> dict[str, float]:
    """Compute Stage 1A RMSE, LE95 (1.96 * RMSE), bias, and valid-sample counts."""
    valid = [s for s in samples if s.turbidity_decision.optical_valid]
    if not valid:
        return {"n_total": len(samples), "n_valid": 0, "rmse_m": math.nan, "le95_m": math.nan, "bias_m": math.nan}
    errs = np.array([s.corrected_depth_m - s.ground_truth_depth_m for s in valid], dtype=np.float64)
    rmse = float(np.sqrt(np.mean(errs**2)))
    return {
        "n_total": len(samples),
        "n_valid": len(valid),
        "rmse_m": rmse,
        "le95_m": float(1.96 * rmse),
        "bias_m": float(np.mean(errs)),
    }


def run_bench_sample(
    ground_truth_depth_m: float,
    apparent_depth_m: float,
    nir_frame_dn: np.ndarray,
    mpu: MPU6050Reader,
    vl53: VL53L1XReader,
    cpl: CPLGlareController,
    refractive_index_water: float = 1.333,
) -> BenchTrialSample:
    """Acquire one synchronized Stage 1A tank sample with tilt and refraction correction."""
    tilt = mpu.read_tilt()
    standoff = vl53.read_distance_m()
    turbidity = evaluate_noir_turbidity_gate(nir_frame_dn)
    # Two-media verticalized apparent depth correction (small incidence limit)
    corrected_depth = float(apparent_depth_m) * refractive_index_water * tilt.cos_tilt_factor
    return BenchTrialSample(
        ground_truth_depth_m=float(ground_truth_depth_m),
        tof_standoff_m=standoff,
        apparent_depth_m=float(apparent_depth_m),
        corrected_depth_m=corrected_depth,
        roll_deg=tilt.roll_deg,
        pitch_deg=tilt.pitch_deg,
        cpl_angle_deg=cpl.current_angle_deg,
        glare_fraction=0.0,
        turbidity_decision=turbidity,
    )

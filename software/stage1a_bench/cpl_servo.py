"""Stage 1A Circular Polarizer (CPL) micro-servo glare rejection controller."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable


@dataclass
class CPLScanResult:
    """Result of sweeping CPL rotation to minimize surface Fresnel reflection."""

    optimal_angle_deg: float
    min_glare_fraction: float
    duty_cycle_us: int


class CPLGlareController:
    """Controls PWM micro-servo rotating the Stage 1A circular polarizer (0-180 deg).

    Minimizes air-water specular glare before optical water-column acquisition
    on the Raspberry Pi 5 validation tank rig.
    """

    def __init__(
        self,
        min_pulse_us: int = 500,
        max_pulse_us: int = 2500,
        pwm_writer: Callable[[int], None] | None = None,
    ) -> None:
        self.min_pulse_us = min_pulse_us
        self.max_pulse_us = max_pulse_us
        self._pwm_writer = pwm_writer
        self.current_angle_deg: float = 0.0

    def angle_to_pulse_us(self, angle_deg: float) -> int:
        """Convert servo angle in [0, 180] degrees to PWM pulse width in microseconds."""
        clamped = max(0.0, min(180.0, float(angle_deg)))
        frac = clamped / 180.0
        return int(round(self.min_pulse_us + frac * (self.max_pulse_us - self.min_pulse_us)))

    def set_angle(self, angle_deg: float) -> int:
        """Command servo to angle_deg and return applied PWM pulse width (us)."""
        clamped = max(0.0, min(180.0, float(angle_deg)))
        pulse_us = self.angle_to_pulse_us(clamped)
        self.current_angle_deg = clamped
        if self._pwm_writer is not None:
            self._pwm_writer(pulse_us)
        return pulse_us

    def sweep_minimum_glare(
        self,
        glare_sampler: Callable[[float], float],
        step_deg: float = 10.0,
    ) -> CPLScanResult:
        """Sweep 0..180 deg and lock polarizer at minimum measured specular glare fraction."""
        if step_deg <= 0:
            raise ValueError("step_deg must be positive")
        best_angle = 0.0
        best_glare = math.inf
        angle = 0.0
        while angle <= 180.0 + 1e-9:
            self.set_angle(angle)
            glare = float(glare_sampler(self.current_angle_deg))
            if glare < best_glare:
                best_glare = glare
                best_angle = self.current_angle_deg
            angle += step_deg
        pulse_us = self.set_angle(best_angle)
        return CPLScanResult(
            optimal_angle_deg=best_angle,
            min_glare_fraction=best_glare,
            duty_cycle_us=pulse_us,
        )

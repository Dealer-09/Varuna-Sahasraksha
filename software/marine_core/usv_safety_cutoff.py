"""USV 2-second shoreline/base telemetry loss safety cutoff driving Main Avionics PIN7-OUT (J1.7)."""

from __future__ import annotations

from dataclasses import dataclass
from time import monotonic
from typing import Callable


@dataclass
class SafetyCutoffStatus:
    """State snapshot of the 2-second thruster ESC safety watchdog."""

    armed: bool
    cutoff_asserted: bool
    age_s: float
    esc_pwm_us: int


class USVSafetyWatchdog:
    """Enforces 2.0 s telemetry loss safety cutoff on thruster ESC commands.

    Drives USV_CUTOFF_N (Main Avionics Slot J2.7 -> Backplane J11.4 -> Pixhawk safety pin)
    LOW whenever shoreline telemetry age exceeds `timeout_s` (default 2.0 s).
    """

    NEUTRAL_ESC_PWM_US = 1500

    def __init__(
        self,
        timeout_s: float = 2.0,
        clock: Callable[[], float] = monotonic,
        gpio_writer: Callable[[bool], None] | None = None,
    ) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self.timeout_s = float(timeout_s)
        self._clock = clock
        self._gpio_writer = gpio_writer
        self._last_heartbeat_s: float | None = None
        self._armed = False

    def feed_heartbeat(self, armed: bool = True) -> None:
        """Record a valid telemetry heartbeat from shoreline / Pixhawk link."""
        self._last_heartbeat_s = float(self._clock())
        self._armed = bool(armed)
        self.evaluate()

    def disarm(self) -> None:
        """Immediately assert hardware cutoff."""
        self._armed = False
        self.evaluate()

    def evaluate(self, requested_pwm_us: int = NEUTRAL_ESC_PWM_US) -> SafetyCutoffStatus:
        """Check watchdog expiration and clamp thruster output to neutral if unsafe."""
        now = float(self._clock())
        if self._last_heartbeat_s is None:
            age = float("inf")
        else:
            age = max(0.0, now - self._last_heartbeat_s)
        cutoff = (not self._armed) or (age > self.timeout_s)
        # USV_CUTOFF_N is active-low hardware cutoff (False -> cutoff asserted / failsafe pulled low)
        if self._gpio_writer is not None:
            self._gpio_writer(not cutoff)
        safe_pwm = self.NEUTRAL_ESC_PWM_US if cutoff else int(requested_pwm_us)
        return SafetyCutoffStatus(
            armed=not cutoff,
            cutoff_asserted=cutoff,
            age_s=age,
            esc_pwm_us=safe_pwm,
        )

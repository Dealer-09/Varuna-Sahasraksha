"""USV 2-second shoreline/base telemetry loss safety cutoff driving Main Avionics PIN7-OUT (J1.7).

NOTE: A companion-side software watchdog (even with a background monitor thread) cannot
protect against kernel panics or hard CPU lockups. Before open-water deployment, back
`USV_CUTOFF_N` with an independent external hardware supervisor / retriggerable monoflop
AND Pixhawk native `FS_GCS_TIMEOUT`.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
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

    Drives USV_CUTOFF_N (Main Avionics Slot J1.7 -> Backplane J11.4 -> Pixhawk safety pin)
    LOW whenever shoreline telemetry age exceeds `timeout_s` (default 2.0 s).
    """

    NEUTRAL_ESC_PWM_US = 1500
    HARDWARE_WATCHDOG_REQUIRED = True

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
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._monitor_thread: threading.Thread | None = None

    def feed_heartbeat(self, armed: bool = True) -> None:
        """Record a valid telemetry heartbeat from shoreline / Pixhawk link."""
        with self._lock:
            self._last_heartbeat_s = float(self._clock())
            self._armed = bool(armed)
        self.evaluate()

    def disarm(self) -> None:
        """Immediately assert cutoff (active-low USV_CUTOFF_N pulled False)."""
        with self._lock:
            self._armed = False
        self.evaluate()

    def start_monitor(self, poll_interval_s: float = 0.10) -> None:
        """Start background daemon thread polling expiration independently of caller."""
        if self._monitor_thread is not None and self._monitor_thread.is_alive():
            return
        self._stop_evt.clear()

        def _loop() -> None:
            while not self._stop_evt.wait(poll_interval_s):
                self.evaluate()

        self._monitor_thread = threading.Thread(target=_loop, name="usv-watchdog-monitor", daemon=True)
        self._monitor_thread.start()

    def stop_monitor(self, disarm_on_stop: bool = True) -> None:
        """Stop background watchdog thread and optionally assert safe cutoff."""
        self._stop_evt.set()
        if self._monitor_thread is not None:
            self._monitor_thread.join(timeout=1.0)
            self._monitor_thread = None
        if disarm_on_stop:
            self.disarm()

    def evaluate(self, requested_pwm_us: int = NEUTRAL_ESC_PWM_US) -> SafetyCutoffStatus:
        """Check watchdog expiration and clamp thruster output to neutral if unsafe."""
        with self._lock:
            now = float(self._clock())
            age = float("inf") if self._last_heartbeat_s is None else max(0.0, now - self._last_heartbeat_s)
            cutoff = (not self._armed) or (age > self.timeout_s)
            if cutoff:
                self._armed = False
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

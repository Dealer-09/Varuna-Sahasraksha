"""Varuna Marine Pod State & Survey Orchestrator.

Manages FM24CL64B F-RAM state checkpoints, dual-2S Li-Ion undervoltage safe mode
(6500 mV cutoff), switched power-domain eFuse gating, Coppens sound-speed calibration,
and synchronized IMU-RTK-Sonar epoch logging with a 2 s USV ESC failsafe watchdog.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import json
from typing import Any

from software.configs.registry import VarunaCardConfig, load_varuna_cards
from software.marine_core.coppens_sound_speed import (
    PING2_MAX_OPERATING_TEMP_C,
    EnvironmentalProbeReading,
    SoundSpeedCastPoint,
    coppens_sound_speed_mm_s,
    harmonic_mean_sound_speed_mps,
)
from software.marine_core.imu_rtk_fusion import FusedSounding, IMUAttitude, fuse_ping_imu_rtk
from software.marine_core.ping2_driver import (
    PingProfilePacket,
    build_set_speed_of_sound_packet,
)
from software.marine_core.rtk_f9p import RTKEpoch
from software.marine_core.usv_safety_cutoff import USVSafetyWatchdog


class VarunaPodState(IntEnum):
    """Marine core operational state machine."""

    OFFLINE = 0
    BENCH_VALIDATION = 1
    STANDBY = 2
    SURVEY_ACTIVE = 3
    LOW_BATTERY_SAFE = 4


@dataclass
class FRAMCheckpointStore:
    """In-memory / mock-I2C FM24CL64B F-RAM state store (I2C bus 2, 0x50)."""

    bus_num: int = 2
    i2c_addr: int = 0x50
    mock_hw: bool = True
    _nv_bytes: bytearray = field(default_factory=lambda: bytearray(8192))

    def write_state(self, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        if len(raw) + 2 > len(self._nv_bytes):
            raise ValueError("Payload exceeds FM24CL64B capacity")
        self._nv_bytes[0:2] = len(raw).to_bytes(2, "little")
        self._nv_bytes[2 : 2 + len(raw)] = raw

    def read_state(self) -> dict[str, Any] | None:
        length = int.from_bytes(self._nv_bytes[0:2], "little")
        if length == 0 or length + 2 > len(self._nv_bytes):
            return None
        return json.loads(bytes(self._nv_bytes[2 : 2 + length]).decode("utf-8"))


class VarunaPodOrchestrator:
    """Coordinates Varuna switched power domains (Avionics, Battery EPS, Visible PRU) and fusion."""

    BAT_LEVEL_LOW_MV = 6500
    MAX_ENCLOSURE_TEMP_C = 45.0

    def __init__(self, l_ant_m: float = 0.500, mock_hw: bool = True) -> None:
        self.l_ant_m = float(l_ant_m)
        self.state = VarunaPodState.STANDBY
        self.cards: dict[str, VarunaCardConfig] = load_varuna_cards()
        self.fram = FRAMCheckpointStore(mock_hw=mock_hw)
        self.watchdog = USVSafetyWatchdog(timeout_s=2.0)
        self.vbatt_pack1_mv: int = 7800
        self.vbatt_pack2_mv: int = 7800
        self.enclosure_temp_c: float = 25.0
        self.ping2_thermal_alert: bool = False
        self.enabled_domains: set[str] = {
            name for name, cfg in self.cards.items() if cfg.always_on
        }

    def set_battery_voltages_mv(self, pack1_mv: int, pack2_mv: int) -> VarunaPodState:
        """Evaluate 2S pack threshold; enter LOW_BATTERY_SAFE below 6500 mV."""
        self.vbatt_pack1_mv = int(pack1_mv)
        self.vbatt_pack2_mv = int(pack2_mv)
        if min(self.vbatt_pack1_mv, self.vbatt_pack2_mv) < self.BAT_LEVEL_LOW_MV:
            self.state = VarunaPodState.LOW_BATTERY_SAFE
            self.watchdog.disarm()
            self.enabled_domains = {
                name for name, cfg in self.cards.items() if cfg.always_on
            }
        elif self.state == VarunaPodState.LOW_BATTERY_SAFE:
            self.state = VarunaPodState.STANDBY
        self.save_state()
        return self.state

    def enable_payload_nodes(self) -> list[str]:
        """Enable switched rails for Visible PRU + BMI270 (0x1C) and marine payload (0x19)."""
        if self.state == VarunaPodState.LOW_BATTERY_SAFE:
            raise RuntimeError("Cannot enable payload power domains in LOW_BATTERY_SAFE")
        self.enabled_domains.update({"visible_pru_imu", "marine_payload"})
        self.state = VarunaPodState.SURVEY_ACTIVE
        self.save_state()
        return sorted(self.enabled_domains)

    def build_ping2_calibration_command(
        self,
        env: EnvironmentalProbeReading,
        sound_speed_cast: list[SoundSpeedCastPoint] | None = None,
    ) -> bytes:
        """Generate Ping Protocol msg 1002 packet updated from TSYS01/EC or vertical cast."""
        if sound_speed_cast and env.depth_m > 5.0:
            speed_mm_s = int(round(harmonic_mean_sound_speed_mps(sound_speed_cast, env.depth_m) * 1000.0))
        else:
            speed_mm_s = coppens_sound_speed_mm_s(env.temperature_c, env.salinity_psu, env.depth_m)
        return build_set_speed_of_sound_packet(speed_mm_s)

    def check_thermal_budget(
        self,
        water_temp_c: float,
        enclosure_temp_c: float,
    ) -> bool:
        """Monitor 0..30 C Ping2 rating and 45 C internal enclosure ceiling."""
        self.enclosure_temp_c = float(enclosure_temp_c)
        self.ping2_thermal_alert = (
            float(water_temp_c) > PING2_MAX_OPERATING_TEMP_C
            or self.enclosure_temp_c > PING2_MAX_OPERATING_TEMP_C
        )
        if self.enclosure_temp_c >= self.MAX_ENCLOSURE_TEMP_C:
            self.watchdog.disarm()
            self.state = VarunaPodState.STANDBY
            self.save_state()
            return False
        return True

    def process_survey_epoch(
        self,
        ping: PingProfilePacket,
        imu: IMUAttitude,
        env: EnvironmentalProbeReading,
        rtk: RTKEpoch,
        telemetry_ok: bool = True,
        sound_speed_cast: list[SoundSpeedCastPoint] | None = None,
    ) -> FusedSounding:
        """Fuse one Ping2/BMI270/Coppens/ZED-F9P epoch and tick 2 s safety watchdog."""
        enc_t = env.enclosure_temp_c if env.enclosure_temp_c is not None else self.enclosure_temp_c
        thermal_safe = self.check_thermal_budget(env.temperature_c, enc_t)
        if telemetry_ok and thermal_safe and self.state == VarunaPodState.SURVEY_ACTIVE:
            self.watchdog.feed_heartbeat(armed=True)
        return fuse_ping_imu_rtk(
            ping,
            imu,
            env,
            rtk,
            l_ant_m=self.l_ant_m,
            sound_speed_cast=sound_speed_cast,
        )

    def save_state(self) -> None:
        self.fram.write_state(
            {
                "state": int(self.state),
                "enabled_domains": sorted(self.enabled_domains),
                "vbatt_mv": [self.vbatt_pack1_mv, self.vbatt_pack2_mv],
            }
        )

    def restore_state(self) -> VarunaPodState:
        saved = self.fram.read_state()
        if saved is None:
            return self.state
        self.state = VarunaPodState(int(saved["state"]))
        self.enabled_domains = set(saved.get("enabled_domains", []))
        return self.state

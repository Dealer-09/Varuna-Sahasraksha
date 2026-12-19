"""Varuna Marine Pod State & Survey Orchestrator.

Manages FM24CL64B F-RAM state checkpoints, dual-2S Li-Ion undervoltage safe mode
(6500 mV cutoff), switched power-domain eFuse gating, single-pass Coppens sound-speed
calibration, thermal gating (30 C Ping2 rating / 45 C enclosure limit), and
synchronized IMU-RTK-Sonar epoch logging with a 2 s USV ESC failsafe watchdog.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import json
from typing import Any

from software.configs.platforms import load_platform_config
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
    """Coordinates Varuna power domains, thermal gating, platform L_ant, and fusion."""

    BAT_LEVEL_LOW_MV = 6500
    MAX_ENCLOSURE_TEMP_C = 45.0

    def __init__(
        self,
        l_ant_m: float | None = None,
        platform: str = "core_1u",
        mock_hw: bool = True,
    ) -> None:
        cfg = load_platform_config(platform)
        self.platform = cfg.platform
        self.l_ant_m = float(cfg.l_ant_m if l_ant_m is None else l_ant_m)
        self.state = VarunaPodState.STANDBY
        self.cards: dict[str, VarunaCardConfig] = load_varuna_cards()
        self.fram = FRAMCheckpointStore(mock_hw=mock_hw)
        self.watchdog = USVSafetyWatchdog(timeout_s=2.0)
        self.vbatt_pack1_mv: int = 7800
        self.vbatt_pack2_mv: int = 7800
        self.enclosure_temp_c: float = 25.0
        self.ping2_thermal_alert: bool = False
        self.ping2_tx_inhibited: bool = False
        # Tracks whether Ping2 is still using nominal 1500 m/s (True) or updated via msg 1002 (False)
        self.sonar_sound_speed_is_nominal: bool = True
        self.ping2_configured_speed_mps: float = 1500.0
        self.enabled_domains: set[str] = {
            name for name, c in self.cards.items() if c.always_on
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
        """Enable switched rail for Visible PRU + BMI270 (0x1C) and register payload bridge."""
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
        """Generate Ping Protocol msg 1002 packet and record non-nominal mode to prevent double scaling."""
        if sound_speed_cast and env.depth_m > 5.0:
            speed_mm_s = int(round(harmonic_mean_sound_speed_mps(sound_speed_cast, env.depth_m) * 1000.0))
        else:
            speed_mm_s = coppens_sound_speed_mm_s(env.temperature_c, env.salinity_psu, env.depth_m)
        self.ping2_configured_speed_mps = speed_mm_s / 1000.0
        self.sonar_sound_speed_is_nominal = False
        return build_set_speed_of_sound_packet(speed_mm_s)

    def check_thermal_budget(
        self,
        water_temp_c: float,
        enclosure_temp_c: float,
    ) -> bool:
        """Monitor 0..30 C Ping2 rating (inhibits sonar TX) and 45 C enclosure ceiling (STANDBY)."""
        self.enclosure_temp_c = float(enclosure_temp_c)
        self.ping2_thermal_alert = (
            float(water_temp_c) > PING2_MAX_OPERATING_TEMP_C
            or self.enclosure_temp_c > PING2_MAX_OPERATING_TEMP_C
        )
        self.ping2_tx_inhibited = self.ping2_thermal_alert
        if self.enclosure_temp_c >= self.MAX_ENCLOSURE_TEMP_C:
            self.watchdog.disarm()
            self.state = VarunaPodState.STANDBY
            self.save_state()
            return False
        return not self.ping2_tx_inhibited

    def process_survey_epoch(
        self,
        ping: PingProfilePacket,
        imu: IMUAttitude,
        env: EnvironmentalProbeReading,
        rtk: RTKEpoch,
        telemetry_ok: bool = True,
        sound_speed_cast: list[SoundSpeedCastPoint] | None = None,
        reject_fluid_mud: bool = True,
        enforce_thermal_cutoff: bool = True,
    ) -> FusedSounding:
        """Fuse one Ping2/BMI270/Coppens/ZED-F9P epoch using single-pass sound speed and QA gates."""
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
            sonar_sound_speed_is_nominal=self.sonar_sound_speed_is_nominal,
            reject_fluid_mud=reject_fluid_mud,
            enforce_thermal_cutoff=enforce_thermal_cutoff,
        )

    def save_state(self) -> None:
        self.fram.write_state(
            {
                "platform": self.platform,
                "state": int(self.state),
                "enabled_domains": sorted(self.enabled_domains),
                "vbatt_mv": [self.vbatt_pack1_mv, self.vbatt_pack2_mv],
                "ping2_speed_mps": self.ping2_configured_speed_mps,
                "sonar_nominal": self.sonar_sound_speed_is_nominal,
            }
        )

    def restore_state(self) -> VarunaPodState:
        saved = self.fram.read_state()
        if saved is None:
            return self.state
        self.state = VarunaPodState(int(saved["state"]))
        self.enabled_domains = set(saved.get("enabled_domains", []))
        if "ping2_speed_mps" in saved:
            self.ping2_configured_speed_mps = float(saved["ping2_speed_mps"])
        if "sonar_nominal" in saved:
            self.sonar_sound_speed_is_nominal = bool(saved["sonar_nominal"])
        return self.state

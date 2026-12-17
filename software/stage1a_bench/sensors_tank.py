"""Hardware-mockable MPU6050 IMU and VL53L1X ToF readers for Stage 1A bench tank."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class TankTiltReading:
    """Six-axis tilt estimate from MPU6050 on the Stage 1A pod."""

    roll_deg: float
    pitch_deg: float

    @property
    def cos_tilt_factor(self) -> float:
        """Compute cos(phi) * cos(theta) vertical projection cosine factor."""
        return math.cos(math.radians(self.roll_deg)) * math.cos(math.radians(self.pitch_deg))


class MPU6050Reader:
    """Reads roll/pitch orientation from MPU6050 (I2C 0x68) with mock support."""

    I2C_ADDR = 0x68

    def __init__(self, i2c_bus: int = 1, mock_hw: bool = True) -> None:
        self.i2c_bus = i2c_bus
        self.mock_hw = mock_hw
        self._mock_roll_deg = 0.0
        self._mock_pitch_deg = 0.0

    def set_mock_attitude(self, roll_deg: float, pitch_deg: float) -> None:
        self._mock_roll_deg = float(roll_deg)
        self._mock_pitch_deg = float(pitch_deg)

    def read_tilt(self) -> TankTiltReading:
        if self.mock_hw:
            return TankTiltReading(roll_deg=self._mock_roll_deg, pitch_deg=self._mock_pitch_deg)
        try:
            import smbus2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("smbus2 required on RPi 5 when mock_hw=False") from exc
        with smbus2.SMBus(self.i2c_bus) as bus:
            bus.write_byte_data(self.I2C_ADDR, 0x6B, 0x00)  # wake PWR_MGMT_1
            raw = bus.read_i2c_block_data(self.I2C_ADDR, 0x3B, 6)
        ax = int.from_bytes(raw[0:2], "big", signed=True)
        ay = int.from_bytes(raw[2:4], "big", signed=True)
        az = int.from_bytes(raw[4:6], "big", signed=True)
        roll = math.degrees(math.atan2(ay, math.hypot(ax, az)))
        pitch = math.degrees(math.atan2(-ax, math.hypot(ay, az)))
        return TankTiltReading(roll_deg=roll, pitch_deg=pitch)


class VL53L1XReader:
    """Reads ToF water-surface standoff distance from VL53L1X (I2C 0x29)."""

    I2C_ADDR = 0x29

    def __init__(self, mock_hw: bool = True, mock_distance_m: float = 0.35) -> None:
        self.mock_hw = mock_hw
        self._mock_distance_m = float(mock_distance_m)

    def set_mock_distance(self, distance_m: float) -> None:
        self._mock_distance_m = float(distance_m)

    def read_distance_m(self) -> float:
        if self.mock_hw:
            return self._mock_distance_m
        raise NotImplementedError("VL53L1X hardware driver expects RPi 5 vl53l1x sysfs/i2c bridge")

"""BlueRobotics Ping2 100 m echosounder protocol codec (msg 1002/1300) and fluid-mud flagger."""

from __future__ import annotations

from dataclasses import dataclass
import struct
import numpy as np

PING_START_BYTES = b"BR"
MSG_SET_SPEED_OF_SOUND = 1002
MSG_DISTANCE_SIMPLE = 1211
MSG_PROFILE = 1300


@dataclass(frozen=True)
class PingProfilePacket:
    """Decoded Ping2 1300 acoustic profile return and fluid-mud lutocline analysis."""

    distance_mm: int
    confidence_pct: int
    transmit_duration_us: int
    ping_number: int
    scan_start_mm: int
    scan_length_mm: int
    gain_setting: int
    profile_data: bytes
    fluid_mud_flag: bool
    echo_fwhm_bins: float
    secondary_peak_ratio: float


def encode_ping_packet(
    msg_id: int,
    payload: bytes = b"",
    src_device_id: int = 0,
    dst_device_id: int = 0,
) -> bytes:
    """Encode a BlueRobotics Ping Protocol v1 binary frame with 16-bit additive checksum."""
    header = struct.pack("<2sHHBB", PING_START_BYTES, len(payload), msg_id, src_device_id, dst_device_id)
    body = header + payload
    checksum = sum(body) & 0xFFFF
    return body + struct.pack("<H", checksum)


def build_set_speed_of_sound_packet(speed_mm_s: int, dst_device_id: int = 1) -> bytes:
    """Build Ping Protocol message 1002 (`set_speed_of_sound`) payload."""
    if speed_mm_s <= 0:
        raise ValueError("speed_mm_s must be positive")
    payload = struct.pack("<I", int(speed_mm_s))
    return encode_ping_packet(MSG_SET_SPEED_OF_SOUND, payload, src_device_id=0, dst_device_id=dst_device_id)


def decode_ping_packet(frame: bytes) -> tuple[int, int, int, bytes]:
    """Validate 'BR' sync & checksum and return (msg_id, src_id, dst_id, payload)."""
    if len(frame) < 10:
        raise ValueError("Frame too short for Ping Protocol header + checksum")
    if frame[:2] != PING_START_BYTES:
        raise ValueError(f"Invalid Ping sync header: {frame[:2]!r}")
    payload_len, msg_id, src_id, dst_id = struct.unpack("<HHBB", frame[2:8])
    expected_len = 8 + payload_len + 2
    if len(frame) != expected_len:
        raise ValueError(f"Frame length mismatch: got {len(frame)}, expected {expected_len}")
    expected_crc = sum(frame[:-2]) & 0xFFFF
    (actual_crc,) = struct.unpack("<H", frame[-2:])
    if actual_crc != expected_crc:
        raise ValueError(f"Ping checksum mismatch: got {actual_crc:#06x}, expected {expected_crc:#06x}")
    return msg_id, src_id, dst_id, frame[8:-2]


def analyze_fluid_mud_echo(
    profile_bytes: bytes,
    confidence_pct: int,
    broad_fwhm_bins: float = 18.0,
    min_secondary_ratio: float = 0.45,
) -> tuple[bool, float, float]:
    """Detect broadened low-confidence dual-peak/lutocline fluid-mud echoes.

    Consolidated sand/rock beds produce a sharp high-confidence single impulse;
    soft lutocline layers broaden the full-width-at-half-maximum and depress
    leading return confidence or generate a delayed hard-bed sub-bottom echo.
    """
    arr = np.frombuffer(profile_bytes, dtype=np.uint8).astype(np.float64)
    if arr.size == 0:
        return True, 0.0, 0.0
    peak = float(arr.max())
    if peak <= 1.0:
        return True, float(arr.size), 0.0
    half_mask = arr >= (0.5 * peak)
    fwhm_bins = float(np.sum(half_mask))
    peak_idx = int(np.argmax(arr))
    # Search secondary lobe separated by at least 10 bins from primary peak
    tail = np.concatenate([arr[: max(0, peak_idx - 10)], arr[min(arr.size, peak_idx + 10) :]])
    secondary_ratio = float(tail.max() / peak) if tail.size > 0 else 0.0
    flag = bool(
        (fwhm_bins >= broad_fwhm_bins)
        or (confidence_pct < 75 and secondary_ratio >= min_secondary_ratio)
    )
    return flag, fwhm_bins, secondary_ratio


def decode_profile_packet(frame: bytes) -> PingProfilePacket:
    """Decode Ping2 msg 1300 (`profile`) frame and compute fluid-mud diagnostic flag."""
    msg_id, _, _, payload = decode_ping_packet(frame)
    if msg_id != MSG_PROFILE:
        raise ValueError(f"Expected msg_id {MSG_PROFILE}, got {msg_id}")
    # Ping1D/2 profile fixed header is 6*uint32 + uint16 = 26 bytes before variable array
    # Struct: <IIIIIH + H + B... -> standard Ping Protocol:
    # distance(u32), confidence(u16), transmit_duration(u16), ping_number(u32),
    # scan_start(u32), scan_length(u32), gain_setting(u32), profile_data_length(u16) = 26 bytes
    if len(payload) < 26:
        raise ValueError(f"Profile payload too short: {len(payload)} bytes")
    (
        distance_mm,
        confidence_pct,
        transmit_duration_us,
        ping_number,
        scan_start_mm,
        scan_length_mm,
        gain_setting,
        data_len,
    ) = struct.unpack("<IHHIIIIH", payload[:26])
    profile_data = payload[26 : 26 + data_len]
    flag, fwhm, sec_ratio = analyze_fluid_mud_echo(profile_data, confidence_pct)
    return PingProfilePacket(
        distance_mm=distance_mm,
        confidence_pct=confidence_pct,
        transmit_duration_us=transmit_duration_us,
        ping_number=ping_number,
        scan_start_mm=scan_start_mm,
        scan_length_mm=scan_length_mm,
        gain_setting=gain_setting,
        profile_data=profile_data,
        fluid_mud_flag=flag,
        echo_fwhm_bins=fwhm,
        secondary_peak_ratio=sec_ratio,
    )

"""u-blox ZED-F9P RTK NMEA GGA parser and vertical orthometric datum helper."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class GNSSFixQuality(IntEnum):
    INVALID = 0
    GPS_SPP = 1
    DGPS = 2
    PPS = 3
    RTK_FIXED = 4
    RTK_FLOAT = 5


@dataclass(frozen=True)
class RTKEpoch:
    """Parsed NMEA GGA epoch from u-blox ZED-F9P rover."""

    utc_hhmmss: str
    lat_deg: float
    lon_deg: float
    fix_quality: GNSSFixQuality
    num_sats: int
    hdop: float
    orthometric_height_m: float  # MSL / EGM elevation Z_RTK
    geoid_sep_m: float
    diff_age_s: float

    @property
    def is_rtk_fixed(self) -> bool:
        return self.fix_quality == GNSSFixQuality.RTK_FIXED and self.diff_age_s <= 10.0


def _nmea_degmin_to_decimal(field: str, hemi: str) -> float:
    val = float(field)
    deg = int(val // 100)
    minutes = val - deg * 100.0
    dec = deg + minutes / 60.0
    return -dec if hemi in ("S", "W") else dec


def verify_nmea_checksum(sentence: str) -> bool:
    """Verify '$...*HH' XOR NMEA-0183 checksum if '*' is present."""
    s = sentence.strip()
    if "*" not in s:
        return True
    body, cksum_hex = s[1:].split("*", 1)
    calc = 0
    for ch in body:
        calc ^= ord(ch)
    return int(cksum_hex[:2], 16) == calc


def parse_nmea_gga(sentence: str) -> RTKEpoch:
    """Parse an NMEA GGA sentence (GNGGA / GPGGA) from ZED-F9P into an RTKEpoch."""
    s = sentence.strip()
    if not verify_nmea_checksum(s):
        raise ValueError("NMEA GGA checksum invalid")
    core = s.split("*", 1)[0]
    parts = core.split(",")
    if len(parts) < 14 or not parts[0].endswith("GGA"):
        raise ValueError(f"Unsupported NMEA sentence: {parts[0] if parts else ''}")
    utc = parts[1]
    lat = _nmea_degmin_to_decimal(parts[2], parts[3]) if parts[2] else 0.0
    lon = _nmea_degmin_to_decimal(parts[4], parts[5]) if parts[4] else 0.0
    fix = GNSSFixQuality(int(parts[6] or 0))
    sats = int(parts[7] or 0)
    hdop = float(parts[8] or 99.9)
    ortho_m = float(parts[9] or 0.0)
    geoid_m = float(parts[11] or 0.0)
    diff_age = float(parts[13] or 0.0)
    return RTKEpoch(
        utc_hhmmss=utc,
        lat_deg=lat,
        lon_deg=lon,
        fix_quality=fix,
        num_sats=sats,
        hdop=hdop,
        orthometric_height_m=ortho_m,
        geoid_sep_m=geoid_m,
        diff_age_s=diff_age,
    )

"""Deployment-specific mechanical lever-arm (L_ant) platform configuration loader."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal

PlatformName = Literal["core_1u", "usv", "ferry"]

PLATFORMS_DIR = Path(__file__).with_name("platforms")


@dataclass(frozen=True)
class PlatformLeverArmConfig:
    """Measured or CAD-derived coaxial vertical offset between RTK antenna and Ping2 sonar."""

    platform: str
    l_ant_m: float
    assembly_file: str
    measurement_basis: str
    phase_center_verified: bool
    notes: str = ""


def load_platform_config(platform: PlatformName | str) -> PlatformLeverArmConfig:
    """Load deployment lever-arm profile (`core_1u`, `usv`, or `ferry`) from JSON."""
    path = PLATFORMS_DIR / f"{platform}.json"
    if not path.is_file():
        available = sorted(p.stem for p in PLATFORMS_DIR.glob("*.json"))
        raise ValueError(f"Unknown platform {platform!r}; available profiles: {available}")
    data = json.loads(path.read_text(encoding="utf-8"))
    l_ant_m = float(data["l_ant_m"])
    if l_ant_m <= 0.0:
        raise ValueError(f"l_ant_m must be positive, got {l_ant_m}")
    return PlatformLeverArmConfig(
        platform=str(data["platform"]),
        l_ant_m=l_ant_m,
        assembly_file=str(data["assembly_file"]),
        measurement_basis=str(data["measurement_basis"]),
        phase_center_verified=bool(data["phase_center_verified"]),
        notes=str(data.get("notes", "")),
    )

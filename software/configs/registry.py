"""CANopen node and power-domain configuration registry for Varuna Sahasraksha."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class VarunaCardConfig:
    """Configuration entry for an active Varuna Sahasraksha marine bus node."""

    name: str
    node_id: int
    power_domain_addr: int
    always_on: bool
    processor: str
    role: str


DEFAULT_CARDS_CSV = Path(__file__).with_name("varuna_cards.csv")

EXCLUDED_SPACE_MODULES = frozenset(
    {
        "adcs",
        "rw_1",
        "rw_2",
        "rw_3",
        "rw_4",
        "space_gps",
        "star_astrometry",
        "uhf_radio",
        "lband_radio",
    }
)


def load_varuna_cards(csv_path: Path | None = None) -> dict[str, VarunaCardConfig]:
    """Load active Varuna CANopen & power-domain node configurations from CSV."""
    path = csv_path or DEFAULT_CARDS_CSV
    cards: dict[str, VarunaCardConfig] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        lines = [line for line in handle if line.strip() and not line.lstrip().startswith("#")]
    reader = csv.DictReader(lines)
    for row in reader:
        name = row["name"].strip()
        cards[name] = VarunaCardConfig(
            name=name,
            node_id=int(row["node_id"].strip(), 16),
            power_domain_addr=int(row["power_domain_addr"].strip(), 16),
            always_on=row["always_on"].strip().lower() == "true",
            processor=row["processor"].strip(),
            role=row["role"].strip(),
        )
    return cards

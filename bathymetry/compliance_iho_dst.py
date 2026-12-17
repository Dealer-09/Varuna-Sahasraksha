"""IHO S-44 Ed. 6.2.0 TVU_max / LE95 (Eq. 2) and India DST 2021 geospatial compliance checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

IHOOrder = Literal["exclusive", "special", "order_1a", "order_1b", "order_2"]

IHO_S44_ORDERS: dict[IHOOrder, tuple[float, float]] = {
    "exclusive": (0.15, 0.0075),
    "special": (0.25, 0.0075),
    "order_1a": (0.50, 0.013),
    "order_1b": (0.50, 0.013),
    "order_2": (1.00, 0.023),
}

_APPROVED_DATUMS = {"WGS84", "EGM2008", "MSL", "CHART_DATUM", "LAT", "ITRF2014"}
_APPROVED_FORMATS = {"GeoTIFF", "NetCDF", "CSV", "LAS", "LAZ", "GeoJSON", "GeoPackage"}


@dataclass(frozen=True)
class IHOEvaluationReport:
    """IHO S-44 Ed. 6.2.0 vertical accuracy evaluation across soundings."""

    order: IHOOrder
    n_samples: int
    rmse_m: float
    mae_m: float
    bias_m: float
    le95_m: float
    mean_tvu_max_m: float
    pointwise_pass_rate: float
    compliant: bool


@dataclass(frozen=True)
class DST2021Report:
    """India National Geospatial Policy (DST 2021) compliance check summary."""

    datum_ok: bool
    crs_ok: bool
    provenance_ok: bool
    format_ok: bool
    sovereign_boundary_clear: bool
    compliant: bool
    violations: list[str]


def tvu_max_m(depth_m: np.ndarray | float, order: IHOOrder = "order_1b") -> np.ndarray | float:
    """Compute Eq. (2) IHO S-44 Ed. 6.2.0 maximum allowable Total Vertical Uncertainty (95%).

    TVU_max(d) = sqrt(a^2 + (b * d)^2)
    """
    if order not in IHO_S44_ORDERS:
        raise ValueError(f"Unknown IHO order {order!r}; valid orders: {tuple(IHO_S44_ORDERS)}")
    a, b = IHO_S44_ORDERS[order]
    d = np.maximum(np.asarray(depth_m, dtype=np.float64), 0.0)
    tvu = np.sqrt((a ** 2) + ((b * d) ** 2))
    if np.ndim(depth_m) == 0:
        return float(tvu.item())
    return tvu


def evaluate_iho_s44(
    pred_depth_m: np.ndarray,
    truth_depth_m: np.ndarray,
    order: IHOOrder = "order_1b",
) -> IHOEvaluationReport:
    """Evaluate predicted bathymetry against Eq. (2) TVU_max(d) and LE95 = 1.96 * RMSE."""
    pred = np.asarray(pred_depth_m, dtype=np.float64).ravel()
    truth = np.asarray(truth_depth_m, dtype=np.float64).ravel()
    if pred.shape != truth.shape or pred.size == 0:
        raise ValueError("pred_depth_m and truth_depth_m must be non-empty matching arrays")

    err = pred - truth
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    le95 = 1.96 * rmse

    allowed = np.asarray(tvu_max_m(truth, order=order), dtype=np.float64)
    pass_rate = float(np.mean(np.abs(err) <= allowed))
    mean_tvu = float(np.mean(allowed))
    median_tvu = float(np.median(allowed))

    # Compliant at 95% confidence when >= 95% of soundings lie inside TVU_max(d) and LE95 <= median TVU_max
    compliant = bool(pass_rate >= 0.95 and le95 <= median_tvu)
    return IHOEvaluationReport(
        order=order,
        n_samples=int(pred.size),
        rmse_m=rmse,
        mae_m=mae,
        bias_m=bias,
        le95_m=le95,
        mean_tvu_max_m=mean_tvu,
        pointwise_pass_rate=pass_rate,
        compliant=compliant,
    )


def validate_dst_2021_compliance(
    vertical_datum: str,
    crs_epsg: int,
    has_gnss_provenance: bool,
    export_format: str,
    includes_restricted_defense_zone: bool = False,
) -> DST2021Report:
    """Validate DST 2021 geospatial guidelines (datum, EPSG, provenance, open format, security zone)."""
    violations: list[str] = []

    datum_ok = vertical_datum.upper() in _APPROVED_DATUMS
    if not datum_ok:
        violations.append(f"Unsupported vertical datum {vertical_datum!r}")

    crs_ok = isinstance(crs_epsg, int) and (crs_epsg == 4326 or 32601 <= crs_epsg <= 32760 or 7755 <= crs_epsg <= 7800)
    if not crs_ok:
        violations.append(f"EPSG:{crs_epsg} is not WGS84/UTM/India NRF metric EPSG")

    provenance_ok = bool(has_gnss_provenance)
    if not provenance_ok:
        violations.append("Missing GNSS/RTK + Ping2 sensor provenance metadata")

    format_ok = export_format in _APPROVED_FORMATS
    if not format_ok:
        violations.append(f"Non-interoperable export format {export_format!r}")

    sovereign_clear = not includes_restricted_defense_zone
    if not sovereign_clear:
        violations.append("Survey track intersects restricted negative-list/defense area")

    compliant = datum_ok and crs_ok and provenance_ok and format_ok and sovereign_clear
    return DST2021Report(
        datum_ok=datum_ok,
        crs_ok=crs_ok,
        provenance_ok=provenance_ok,
        format_ok=format_ok,
        sovereign_boundary_clear=sovereign_clear,
        compliant=compliant,
        violations=violations,
    )

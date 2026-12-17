"""IHO S-44 Ed. 6.2.0 / B-13 uncertainty & India DST 2021 / DGCA geospatial compliance."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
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

# Approximate Kolkata Hooghly Airport AAI/DGCA Red Zone corridor [lat_min, lat_max, lon_min, lon_max]
_KOLKATA_AAI_RED_BOX = (22.58, 22.74, 88.36, 88.53)
# Approximate Indian coastal/estuarine waters simplified shoreline distance check bounding box
_TERRITORIAL_COASTAL_BOX = (6.0, 24.5, 68.0, 97.5)


@dataclass(frozen=True)
class IHOEvaluationReport:
    """IHO S-44 Ed. 6.2.0 & IHO B-13 separated bias/random vertical accuracy report."""

    order: IHOOrder
    n_samples: int
    rmse_m: float
    mae_m: float
    bias_m: float
    sigma_m: float
    le95_m: float
    le95_random_m: float
    mean_tvu_max_m: float
    pointwise_pass_rate: float
    b13_bias_ok: bool
    compliant: bool


@dataclass(frozen=True)
class DST2021Report:
    """India DST 2021 Geospatial & DGCA/AAI Airspace compliance check summary."""

    datum_ok: bool
    crs_ok: bool
    provenance_ok: bool
    format_ok: bool
    sovereign_boundary_clear: bool
    entity_clearance_ok: bool
    airspace_clear: bool
    open_export_allowed: bool
    compliant: bool
    violations: list[str]


def tvu_max_m(depth_m: np.ndarray | float, order: IHOOrder = "order_1b") -> np.ndarray | float:
    """Compute Eq. (2) IHO S-44 Ed. 6.2.0 maximum allowable Total Vertical Uncertainty (95%)."""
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
    """Evaluate predicted bathymetry separating systematic bias vs 1.96 * sigma per IHO B-13."""
    pred = np.asarray(pred_depth_m, dtype=np.float64).ravel()
    truth = np.asarray(truth_depth_m, dtype=np.float64).ravel()
    if pred.shape != truth.shape or pred.size == 0:
        raise ValueError("pred_depth_m and truth_depth_m must be non-empty matching arrays")

    err = pred - truth
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    sigma = float(np.std(err, ddof=1 if err.size > 1 else 0))
    le95 = 1.96 * rmse
    le95_random = 1.96 * sigma

    allowed = np.asarray(tvu_max_m(truth, order=order), dtype=np.float64)
    pass_rate = float(np.mean(np.abs(err) <= allowed))
    mean_tvu = float(np.mean(allowed))
    median_tvu = float(np.median(allowed))
    b13_bias_ok = bool(abs(bias) <= 0.25 * median_tvu)

    compliant = bool(pass_rate >= 0.95 and le95 <= median_tvu)
    return IHOEvaluationReport(
        order=order,
        n_samples=int(pred.size),
        rmse_m=rmse,
        mae_m=mae,
        bias_m=bias,
        sigma_m=sigma,
        le95_m=le95,
        le95_random_m=le95_random,
        mean_tvu_max_m=mean_tvu,
        pointwise_pass_rate=pass_rate,
        b13_bias_ok=b13_bias_ok,
        compliant=compliant,
    )


def validate_dst_2021_compliance(
    vertical_datum: str,
    crs_epsg: int,
    has_gnss_provenance: bool,
    export_format: str,
    includes_restricted_defense_zone: bool = False,
    is_indian_entity: bool = True,
    horizontal_res_m: float = 10.0,
    vertical_accuracy_m: float = 0.5,
    distance_from_shore_m: float | None = None,
    survey_bbox_latlon: tuple[float, float, float, float] | None = None,
    aerial_survey_planned: bool = False,
    india_server_storage: bool = True,
) -> DST2021Report:
    """Validate DST 2021 Para. 8(iv)(a)(1) marine/inland thresholds and DGCA/AAI red zones."""
    violations: list[str] = []

    datum_ok = vertical_datum.upper() in _APPROVED_DATUMS
    if not datum_ok:
        violations.append(f"Unsupported vertical datum {vertical_datum!r}")

    crs_ok = isinstance(crs_epsg, int) and (
        crs_epsg == 4326 or 32601 <= crs_epsg <= 32760 or 7755 <= crs_epsg <= 7800
    )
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

    # Territorial waters check (500 m shoreline buffer or offshore) requires Indian entity & India server
    is_territorial_survey = distance_from_shore_m is not None and (
        distance_from_shore_m < 500.0 or vertical_accuracy_m < 10.0
    )
    entity_clearance_ok = bool(is_indian_entity) and (bool(india_server_storage) or not is_territorial_survey)
    if not entity_clearance_ok:
        violations.append("DST 2021 Para 8(iv)(a)(1): Indian entity & India-located server required")

    # Check AAI/DGCA Kolkata Hooghly corridor overlap if aerial survey planned
    airspace_clear = True
    if aerial_survey_planned and survey_bbox_latlon is not None:
        lat_min, lat_max, lon_min, lon_max = survey_bbox_latlon
        r_lat_min, r_lat_max, r_lon_min, r_lon_max = _KOLKATA_AAI_RED_BOX
        overlaps_red = not (
            lat_max < r_lat_min or lat_min > r_lat_max or lon_max < r_lon_min or lon_min > r_lon_max
        )
        if overlaps_red:
            airspace_clear = False
            violations.append("Aerial UAV/aerostat flight intersects DGCA/AAI red zone without clearance")

    # General 1 m H / 3 m V threshold check before open external API export
    above_fine_threshold = (horizontal_res_m >= 1.0) and (vertical_accuracy_m >= 3.0)
    coastal_gated = distance_from_shore_m is not None and vertical_accuracy_m < 10.0
    open_export_allowed = bool(above_fine_threshold and not coastal_gated and sovereign_clear)

    compliant = (
        datum_ok
        and crs_ok
        and provenance_ok
        and format_ok
        and sovereign_clear
        and entity_clearance_ok
        and airspace_clear
    )
    return DST2021Report(
        datum_ok=datum_ok,
        crs_ok=crs_ok,
        provenance_ok=provenance_ok,
        format_ok=format_ok,
        sovereign_boundary_clear=sovereign_clear,
        entity_clearance_ok=entity_clearance_ok,
        airspace_clear=airspace_clear,
        open_export_allowed=open_export_allowed,
        compliant=compliant,
        violations=violations,
    )


def export_bathymetry_csv_with_provenance(
    output_path: Path,
    x_coord: np.ndarray,
    y_coord: np.ndarray,
    z_bed_m: np.ndarray,
    dst_report: DST2021Report,
    crs_epsg: int = 32645,
    vertical_datum: str = "EGM2008",
) -> Path:
    """Export DST-2021 gated bathymetric soundings to CSV with embedded provenance header."""
    if not dst_report.compliant:
        raise PermissionError(f"DST 2021 gate blocked export: {dst_report.violations}")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# Varuna Sahasraksha Bathymetry Export\n"
        f"# CRS: EPSG:{crs_epsg} | VerticalDatum: {vertical_datum} | "
        f"OpenExternalExportAllowed: {dst_report.open_export_allowed}\n"
        f"x,y,z_bed_m"
    )
    arr = np.column_stack([np.asarray(x_coord).ravel(), np.asarray(y_coord).ravel(), np.asarray(z_bed_m).ravel()])
    np.savetxt(output_path, arr, delimiter=",", fmt="%.6f", header=header, comments="")
    return output_path

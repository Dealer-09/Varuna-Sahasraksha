"""Varuna Sahasraksha multi-stage bathymetric inversion and routing package."""

from bathymetry.compliance_iho_dst import (
    IHO_S44_ORDERS,
    DST2021Report,
    IHOEvaluationReport,
    evaluate_iho_s44,
    tvu_max_m,
    validate_dst_2021_compliance,
)
from bathymetry.regime_router import (
    RegimeRoute,
    WaterClusterResult,
    cluster_swot_water_dbscan,
    compute_mndwi,
    estimate_tsm_from_red_nir,
    route_bathymetric_regime,
)
from bathymetry.snell_sfm import (
    N_AIR,
    N_WATER_DIETRICH,
    N_WATER_FRESH,
    N_WATER_MARINE,
    SnellCorrectionResult,
    apply_snell_sfm_correction,
    snell_refraction_depth,
)
from bathymetry.stage1_altimetry import (
    NISARInundationResult,
    SWOTDrawdownProfile,
    classify_nisar_inundation,
    estimate_swot_drawdown_bathymetry,
)
from bathymetry.stage2_optical_sdb import (
    ModelComparisonSummary,
    PSOResult,
    build_53_features,
    compare_stage2_models,
    make_spatial_block_folds,
    optimize_lgbm_pso,
    virtual_band_613_landsat9,
)
from bathymetry.stage3_hydrodynamic_fusion import (
    LSPIVContinuityResult,
    UBathyResult,
    invert_ubathy_dispersion,
    screen_lspiv_continuity,
)

__all__ = [
    "DST2021Report",
    "IHOEvaluationReport",
    "IHO_S44_ORDERS",
    "LSPIVContinuityResult",
    "ModelComparisonSummary",
    "NISARInundationResult",
    "N_AIR",
    "N_WATER_DIETRICH",
    "N_WATER_FRESH",
    "N_WATER_MARINE",
    "PSOResult",
    "RegimeRoute",
    "SWOTDrawdownProfile",
    "SnellCorrectionResult",
    "UBathyResult",
    "WaterClusterResult",
    "apply_snell_sfm_correction",
    "build_53_features",
    "classify_nisar_inundation",
    "cluster_swot_water_dbscan",
    "compare_stage2_models",
    "compute_mndwi",
    "estimate_swot_drawdown_bathymetry",
    "estimate_tsm_from_red_nir",
    "evaluate_iho_s44",
    "invert_ubathy_dispersion",
    "make_spatial_block_folds",
    "optimize_lgbm_pso",
    "route_bathymetric_regime",
    "screen_lspiv_continuity",
    "snell_refraction_depth",
    "tvu_max_m",
    "validate_dst_2021_compliance",
    "virtual_band_613_landsat9",
]

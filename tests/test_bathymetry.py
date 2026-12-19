"""Unit & integration tests for Varuna Sahasraksha bathymetry stages I-III and IHO/DST compliance."""

from __future__ import annotations

import math

import numpy as np
import pytest

from bathymetry.compliance_iho_dst import evaluate_iho_s44, tvu_max_m, validate_dst_2021_compliance
from bathymetry.end_to_end_benchmark import _generate_synthetic_reef_scene
from bathymetry.regime_router import cluster_swot_water_dbscan, compute_mndwi, route_bathymetric_regime
from bathymetry.snell_sfm import apply_snell_sfm_correction, compute_multiview_snell_depth, snell_refraction_depth
from bathymetry.stage1_altimetry import (
    classify_nisar_inundation,
    estimate_swot_drawdown_bathymetry,
    tie_nisar_contours_to_tide_gauge,
)
from bathymetry.stage2_optical_sdb import (
    build_53_features,
    compare_stage2_models,
    gram_schmidt_pansharpen,
    make_spatial_block_folds,
    virtual_band_613_landsat9,
)
from bathymetry.stage3_hydrodynamic_fusion import (
    GRAVITY_MPS2,
    detect_lspiv_shoal_constrictions,
    extract_ubathy_dispersion_from_video,
    invert_ubathy_dispersion,
    screen_lspiv_continuity,
)


def test_negative_control_tsm_router_and_dbscan() -> None:
    assert math.isclose(compute_mndwi(0.12, 0.04), (0.12 - 0.04) / (0.12 + 0.04))

    r_turbid = route_bathymetric_regime(mndwi=0.45, tsm_g_m3=50.5)
    assert r_turbid.regime == "TURBID_ACOUSTIC"
    assert r_turbid.optical_sdb_allowed is False

    r_clear = route_bathymetric_regime(mndwi=0.45, tsm_g_m3=12.0)
    assert r_clear.regime == "CLEAR_OPTICAL"
    assert r_clear.optical_sdb_allowed is True

    r_land = route_bathymetric_regime(mndwi=-0.10, tsm_g_m3=2.0)
    assert r_land.regime == "LAND_MASKED"
    assert r_land.optical_sdb_allowed is False

    rng = np.random.default_rng(11)
    water_xy = rng.uniform(0.0, 400.0, size=(30, 2))
    canopy_xy = rng.uniform(600.0, 750.0, size=(12, 2))
    xy = np.vstack([water_xy, canopy_xy])
    wse = np.concatenate([2.0 + rng.normal(0.0, 0.03, 30), 7.5 + rng.normal(0.0, 0.12, 12)])
    mndwi = np.concatenate([np.full(30, 0.4), np.full(12, -0.3)])

    res = cluster_swot_water_dbscan(xy, wse, mndwi=mndwi)
    assert np.all(res.water_mask[:30])
    assert not np.any(res.water_mask[30:])
    assert math.isclose(res.median_water_wse_m, 2.0, abs_tol=0.15)


def test_stage1_swot_drawdown_and_nisar_inundation() -> None:
    tidal_wse = np.array([0.4, 1.0, 1.6, 2.2])
    # Pixel 0 always dry, Pixel 1 wets between 1.0 & 1.6 -> bed~1.3, Pixel 2 wets between 0.4 & 1.0 -> bed~0.7
    mndwi_series = np.array(
        [
            [-0.3, -0.2, -0.1],
            [-0.3, -0.1, 0.2],
            [-0.2, 0.3, 0.4],
            [-0.2, 0.4, 0.5],
        ]
    )
    prof = estimate_swot_drawdown_bathymetry(tidal_wse, mndwi_series, channel_width_m=120.0)
    assert prof.width_screened is True
    assert list(prof.valid_mask) == [False, True, True]
    assert math.isclose(prof.bed_elevation_m[1], 1.3, abs_tol=1e-6)
    assert math.isclose(prof.bed_elevation_m[2], 0.7, abs_tol=1e-6)

    # Channel < 40 m rejected by SWOT width screening
    prof_narrow = estimate_swot_drawdown_bathymetry(tidal_wse, mndwi_series, channel_width_m=25.0)
    assert prof_narrow.width_screened is False
    assert not np.any(prof_narrow.valid_mask)

    nisar = classify_nisar_inundation(
        sigma0_hh_db=np.array([-18.0, -6.0, -11.0, -11.0]),
        sigma0_hv_db=np.array([-24.0, -13.5, -13.5, -15.5]),
        interferometric_coherence=np.array([0.1, 0.2, 0.85, 0.20]),
    )
    assert nisar.classes.tolist() == [0, 1, 2, 3]
    assert bool(nisar.double_bounce_mangrove_mask[1]) is True
    assert bool(nisar.coherence_flat_mask[3]) is True

    tied = tie_nisar_contours_to_tide_gauge(mndwi_series > 0.0, tidal_wse)
    assert math.isclose(tied.bed_elevation_m[1], 1.3, abs_tol=1e-6)


def test_eq1_eq3_spectral_features_and_snell_sfm() -> None:
    # Eq. (1) Landsat-9 613 nm virtual band (Castagna et al. updated weights)
    assert math.isclose(
        virtual_band_613_landsat9(0.068, 0.10, 0.05),
        2.2861 * 0.068 - 0.9467 * 0.10 - 0.1989 * 0.05,
        abs_tol=1e-12,
    )

    bands_l9 = {
        "coastal": np.array([0.05, 0.04, 0.03]),
        "blue": np.array([0.06, 0.05, 0.035]),
        "green": np.array([0.07, 0.045, 0.03]),
        "pan": np.array([0.062, 0.040, 0.025]),
        "red": np.array([0.02, 0.015, 0.01]),
        "nir": np.array([0.005, 0.004, 0.003]),
    }
    # Verify L9 (613 nm virtual band) vs S2 (native 705 nm red_edge) pipelines stay strictly distinct
    bands_s2 = {
        "coastal": np.array([0.05, 0.04, 0.03]),
        "blue": np.array([0.06, 0.05, 0.035]),
        "green": np.array([0.07, 0.045, 0.03]),
        "red_edge": np.array([0.03, 0.022, 0.014]),
        "red": np.array([0.02, 0.015, 0.01]),
        "nir": np.array([0.005, 0.004, 0.003]),
    }
    x_l9, names_l9 = build_53_features(bands_l9, sensor="landsat9")
    x_s2, names_s2 = build_53_features(bands_s2, sensor="sentinel2")
    assert x_l9.shape == (3, 53) and len(names_l9) == 53
    assert x_s2.shape == (3, 53) and len(names_s2) == 53
    assert np.all(np.isfinite(x_l9)) and np.all(np.isfinite(x_s2))
    assert names_l9[0].startswith("landsat9_")
    assert names_s2[0].startswith("sentinel2_")
    assert any("yellow613" in n for n in names_l9) and not any("yellow613" in n for n in names_s2)
    assert any("red_edge" in n for n in names_s2)

    # Sentinel-2 must reject missing native red_edge instead of synthesizing yellow613
    bands_s2_no_re = {k: v for k, v in bands_s2.items() if k != "red_edge"}
    with pytest.raises(KeyError):
        build_53_features(bands_s2_no_re, sensor="sentinel2")

    with pytest.raises(ValueError):
        build_53_features(bands_s2, sensor="worldview")  # type: ignore[arg-type]

    # Eq. (3) Dietrich pyBathySfM refraction (h_p,c = h_a * tan(r_c) / tan(i_c), n_w=1.337)
    assert math.isclose(snell_refraction_depth(4.0, 0.0), 4.0 * 1.337 / 1.000293, abs_tol=1e-9)
    z25 = snell_refraction_depth(4.0, 25.0, n_water=1.337, n_air=1.000293)
    i_c = math.asin((1.000293 / 1.337) * math.sin(math.radians(25.0)))
    expected_25 = 4.0 * (math.tan(math.radians(25.0)) / math.tan(i_c))
    assert math.isclose(z25, expected_25, abs_tol=1e-12)

    snell_res = apply_snell_sfm_correction(
        z_app_m=np.array([0.8, 0.8, 0.8]),
        incidence_angle_deg=np.array([15.0, 20.0, 50.0]),
        glint_index=np.array([0.05, 0.60, 0.05]),
    )
    assert snell_res.valid_mask.tolist() == [True, False, False]

    # Multi-view sigma_Snell ensemble: point 0 converges after refraction; point 1 locks on water surface -> high sigma_Snell
    angles = np.array([10.0, 25.0, 35.0])
    h_true_pt0 = 1.60
    h_a_convergent = h_true_pt0 * (np.tan(np.arcsin((1.000293 / 1.337) * np.sin(np.deg2rad(angles)))) / np.tan(np.deg2rad(angles)))
    h_a_glint = np.array([0.05, 0.90, 2.20])
    mv = compute_multiview_snell_depth(np.column_stack([h_a_convergent, h_a_glint]), angles, max_sigma_snell_m=0.25)
    assert mv.valid_mask.tolist() == [True, False]
    assert math.isclose(mv.mean_corrected_depth_m[0], h_true_pt0, abs_tol=1e-6)

    # Gram-Schmidt pan-sharpening preserves spatial correlation & shapes
    pan = rng_img = np.linspace(0.05, 0.12, 64).reshape(8, 8)
    gs = gram_schmidt_pansharpen({"blue": pan * 0.9, "green": pan * 1.1}, pan + 0.005 * np.eye(8))
    assert gs["blue"].shape == (8, 8) and np.all(np.isfinite(gs["blue"]))


def test_stage2_spatial_cv_zero_leakage_beats_baselines() -> None:
    from scipy.ndimage import label as cc_label

    bands, depth_true, xy, grid_shape = _generate_synthetic_reef_scene(n_grid=18, seed=42)
    # Verify exact 10.0 m pixel spacing (18 points over 170 m, not 1700 m / 100 m!)
    xs_u = np.unique(xy[:, 0])
    assert math.isclose(xs_u[1] - xs_u[0], 10.0, abs_tol=1e-9)

    folds = make_spatial_block_folds(xy, n_splits=5)
    assert len(folds) == 5
    for tr, va in folds:
        assert set(tr.tolist()).isdisjoint(va.tolist())
        assert len(va) > 0
        mask = np.zeros(grid_shape, dtype=int)
        mask.ravel()[va] = 1
        _, n_comp = cc_label(mask)
        assert n_comp == 1, f"Validation fold split into {n_comp} disconnected regions"

    x53, names = build_53_features(bands, sensor="sentinel2", grid_shape=grid_shape)
    summary = compare_stage2_models(
        x53,
        names,
        depth_true,
        xy,
        sensor="sentinel2",
        n_splits=5,
        pso_particles=4,
        pso_iters=3,
        random_state=42,
    )
    assert summary.results["LGBM_PSO"].oof_rmse_m < summary.results["NaiveMean"].oof_rmse_m
    assert summary.results["LGBM_PSO"].oof_rmse_m < summary.results["StumpfRidge"].oof_rmse_m
    assert summary.results["LGBM_PSO"].oof_r2 > 0.85
    assert (
        summary.results["LGBM_PSO"].rmse_ci95_low_m
        <= summary.results["LGBM_PSO"].oof_rmse_m
        <= summary.results["LGBM_PSO"].rmse_ci95_high_m
    )


def test_eq4_ubathy_lspiv_and_iho_s44_dst2021() -> None:
    # Eq. (4) forward dispersion relation at h_true = 4.5 m, k = 0.08 rad/m
    h_true = 4.5
    k = 0.08
    omega = math.sqrt(GRAVITY_MPS2 * k * math.tanh(k * h_true))
    res = invert_ubathy_dispersion(omega, k)
    assert res.valid_mask is True
    assert math.isclose(res.depth_m, h_true, abs_tol=1e-9)

    # Deep-water limit rejection (omega^2 / (g*k) -> 1.0)
    deep = invert_ubathy_dispersion(omega_rad_s=2.0, wavenumber_rad_m=0.40)
    assert deep.valid_mask is False

    # LSPIV continuity + 2D shoal constriction detection
    lspiv_ok = screen_lspiv_continuity(102.0, 1.0, 30.0, alpha_surface_to_mean=0.85, acoustic_depth_m=4.0)
    assert math.isclose(lspiv_ok.estimated_depth_m, 4.0, abs_tol=1e-6)
    assert lspiv_ok.consistent is True

    u_grid = np.full((6, 6), 0.8)
    u_grid[:, 4:] = 2.0  # constriction acceleration
    v_grid = np.zeros_like(u_grid)
    shoal = detect_lspiv_shoal_constrictions(u_grid, v_grid, dx_m=5.0, dy_m=5.0, lad_anchor_m=1.5)
    assert np.all(shoal.shoal_constriction_mask[:, 4:]) and not np.any(shoal.shoal_constriction_mask[:, :3])

    # uBathy 3D video FFT wave extractor on synthetic propagating plane wave
    t_arr = np.arange(32)[:, None, None] * 0.5
    y_arr = np.arange(24)[None, :, None] * 4.0
    x_arr = np.arange(24)[None, None, :] * 4.0
    k_w = (2.0 * math.pi) / 32.0
    h_vid = 4.0
    w_w = math.sqrt(GRAVITY_MPS2 * k_w * math.tanh(k_w * h_vid))
    video = np.cos(k_w * x_arr + 0.0 * y_arr - w_w * t_arr)
    vid_res = extract_ubathy_dispersion_from_video(video, dx_m=4.0, dy_m=4.0, fps_hz=2.0)
    assert vid_res.valid is True
    assert 2.0 <= vid_res.depth_m <= 7.0

    # Eq. (2) IHO S-44 Ed. 6.2.0 + B-13 + DST 2021 geospatial + AAI red-zone check
    assert math.isclose(tvu_max_m(10.0, order="order_1b"), math.sqrt(0.50**2 + (0.013 * 10.0) ** 2), abs_tol=1e-9)
    truth = np.linspace(1.0, 12.0, 60)
    good_pred = truth + np.linspace(-0.18, 0.18, 60)
    rep_ok = evaluate_iho_s44(good_pred, truth, order="order_1b")
    assert rep_ok.compliant is True and rep_ok.b13_bias_ok is True
    assert math.isclose(rep_ok.le95_m, 1.96 * rep_ok.rmse_m, abs_tol=1e-12)

    bad_pred = truth + 1.5
    rep_bad = evaluate_iho_s44(bad_pred, truth, order="order_1b")
    assert rep_bad.compliant is False and rep_bad.b13_bias_ok is False

    # DST 2021 compliance + Kolkata AAI red zone gate
    dst_ok = validate_dst_2021_compliance("EGM2008", 32643, True, "GeoTIFF")
    assert dst_ok.compliant is True and dst_ok.violations == []
    assert dst_ok.open_export_allowed is False  # vertical_accuracy=0.5m < 3.0m open threshold

    dst_airspace = validate_dst_2021_compliance(
        "EGM2008", 32645, True, "GeoTIFF", survey_bbox_latlon=(22.60, 22.65, 88.38, 88.42), aerial_survey_planned=True
    )
    assert dst_airspace.airspace_clear is False and dst_airspace.compliant is False

    dst_bad = validate_dst_2021_compliance("UNKNOWN", 9999, False, "SHP", includes_restricted_defense_zone=True)
    assert dst_bad.compliant is False and len(dst_bad.violations) == 5

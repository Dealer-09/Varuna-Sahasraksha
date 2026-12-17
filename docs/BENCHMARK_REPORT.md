# Varuna Sahasraksha — End-to-End Verification Benchmark Report

Generated strictly from verified executions (`bathymetry/end_to_end_benchmark.py`).

## 1. Stage 1A Bench Pod & Marine Core Telemetry
- **CPL Glare Control:** min glare `0.040` at `60 deg` (`duty=1167 us`); tank valid samples `1/2`, clear RMSE `0.0012 m`, `LE95=0.0024 m` (turbid 850 nm frame optical_valid=`False`).
- **Coppens Sound Speed:** `T=26.5 C`, `S=30.62 PSU`, `d=6.0 m` -> `1533.29 m/s` (`1533293 mm/s`, Ping2 msg `1002` roundtrip verified).
- **IMU-RTK Sounding Fusion:** at `3.0 deg` roll / `-2.0 deg` pitch -> `accepted=True`, `d_vert=6.243 m`, `z_bed=-5.493 m`; at `17.5 deg` roll (>15 deg limit) -> `accepted=False` (`TILT_EXCEEDED_15DEG (roll=17.50, pitch=0.00)`).
- **Pod Supervisor & AR0134 Tagger:** enabled nodes `['battery_eps', 'main_avionics', 'marine_payload', 'visible_pru_imu']`, `orch_accepted=True`, USV watchdog `armed_pwm=1650 us` -> timeout (`2.5 s`) `cutoff_asserted=True` (`esc_pwm=1500 us`), AR0134 `usable_for_sfm=True`.

## 2. Negative Control & Stage I / III Hydrodynamic Checks
- **Estuarine Negative Control (TSM = 82.0 g/m^3):** `regime=TURBID_ACOUSTIC`, `optical_sdb_allowed=False`.
- **Clear Reef Routing (TSM = 4.2 g/m^3):** `regime=CLEAR_OPTICAL`, `optical_sdb_allowed=True`.
- **SWOT DBSCAN Clutter Filter:** rejected elevated canopy points (`clutter_fraction=0.267`, `median_water_wse=2.099 m`).
- **SWOT Drawdown Hypsometry:** valid pixels `3/4`, NISAR classes `[0, 1, 2]` (0=open water, 1=flooded mangrove, 2=dry land).
- **Eq. (3) Snell SfM Glint Gate:** `2/3` accepted; high-glint pixel (`glint=0.62`) rejected (`glint_rejected=[False, False, True]`).
- **Eq. (4) uBathy Dispersion:** shallow (`k=0.065`) -> `h=10.74 m` (`valid=True`); deep-water (`k=0.330`) -> `valid=False` (`Deep-water / breaking limit reached (omega^2/(g*k)=1.0012 >= 0.985)`).
- **RIVeR LSPIV Continuity:** `est_depth=4.28 m` vs Ping2 `4.20 m` (`rel_err=1.9%`, `consistent=True`).
- **Eq. (1) Landsat-9 Virtual Band 613 nm Check:** `rho_613(Pan=0.068, G=0.082, R=0.041) = 0.069670`.

## 3. Stage II Spatial Block Cross-Validation (Sentinel-2 10 m, 53 Features, N=324, 5 Folds)
All preprocessing (`StandardScaler`) and PSO hyperparameter tuning ran strictly inside each training fold (zero spatial leakage).

| Model | OOF RMSE (m) | 95% Bootstrap CI (m) | OOF MAE (m) | OOF R2 | LE95 (m) |
|---|---:|---:|---:|---:|---:|
| `NaiveMean` | 4.2494 | [3.9910, 4.4771] | 3.5462 | -0.2312 | 8.3289 |
| `StumpfRidge` | 1.2167 | [1.1183, 1.3137] | 0.9406 | 0.8991 | 2.3848 |
| `MLPRegressor` | 0.7554 | [0.6670, 0.8411] | 0.5278 | 0.9611 | 1.4805 |
| `LGBM_PSO` | 0.6654 | [0.5761, 0.7543] | 0.4322 | 0.9698 | 1.3041 |

- **LGBM-PSO Depth-Slice RMSE:** 0-2m: 0.219 m, 2-5m: 0.273 m, 5-10m: 0.344 m, >10m: 1.337 m
- **LGBM-PSO Final Fold Params:** `{'max_depth': 4, 'num_leaves': 16, 'learning_rate': 0.1443, 'n_estimators': 254, 'min_child_samples': 5, 'colsample_bytree': 0.78, 'subsample': 0.85, 'subsample_freq': 1, 'random_state': 42, 'verbosity': -1, 'n_jobs': 1}`

## 4. Eq. (2) IHO S-44 Ed. 6.2.0 & India DST 2021 Compliance
- **IHO Order 1a/1b:** `RMSE=0.665 m`, `LE95=1.304 m`, `mean TVU_max=0.509 m`, pointwise pass rate `77.5%`, `compliant=False`.
- **IHO Order 2:** `RMSE=0.665 m`, `LE95=1.304 m`, `mean TVU_max=1.015 m`, pointwise pass rate `88.0%`, `compliant=False`.
- **DST 2021 Compliance:** `compliant=True` (`EPSG:32643`, `EGM2008`, `GeoTIFF`, GNSS provenance logged).

![Stage II Spatial CV Comparison](figures/stage2_cv_comparison.png)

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

## 3. Stage II Spatial Block Cross-Validation (Synthetic Sentinel-2 10 m Spacing, 170×170 m, 53 Features, N=324, 5 Contiguous Folds)
Preprocessing (`StandardScaler`), contiguous 1-component spatial stripe folds, and fold-internal feature ranking + PSO hyperparameter tuning run strictly inside each training split (zero outer or inner leakage).

| Model | OOF RMSE (m) | 95% Bootstrap CI (m) | OOF MAE (m) | OOF R2 | LE95 (m) |
|---|---:|---:|---:|---:|---:|
| `NaiveMean` | 4.4206 | [4.1766, 4.6431] | 3.8047 | -0.3324 | 8.6643 |
| `StumpfRidge` | 0.9787 | [0.9098, 1.0454] | 0.8057 | 0.9347 | 1.9183 |
| `MLPRegressor` | 0.4544 | [0.4123, 0.4980] | 0.3429 | 0.9859 | 0.8906 |
| `LGBM_PSO` | 0.4075 | [0.3541, 0.4620] | 0.2780 | 0.9887 | 0.7986 |

- **LGBM-PSO Depth-Slice RMSE:** 0-2m: 0.120 m, 2-5m: 0.185 m, 5-10m: 0.336 m, >10m: 0.724 m
- **LGBM-PSO Final Fold Params:** `{'max_depth': 4, 'num_leaves': 16, 'learning_rate': 0.1609, 'n_estimators': 229, 'min_child_samples': 5, 'colsample_bytree': 0.818, 'subsample': 0.85, 'subsample_freq': 1, 'random_state': 42, 'verbosity': -1, 'n_jobs': 1}`

## 4. Eq. (2) IHO S-44 Ed. 6.2.0 & India DST 2021 Compliance
- **IHO Order 1a/1b:** `RMSE=0.407 m`, `LE95=0.799 m`, `mean TVU_max=0.509 m`, pointwise pass rate `84.9%`, `compliant=False`.
- **IHO Order 2:** `RMSE=0.407 m`, `LE95=0.799 m`, `mean TVU_max=1.015 m`, pointwise pass rate `96.0%`, `compliant=True`.
- **DST 2021 Compliance:** `compliant=True` (`EPSG:32643`, `EGM2008`, `GeoTIFF`, GNSS provenance logged).

![Stage II Spatial CV Comparison](figures/stage2_cv_comparison.png)

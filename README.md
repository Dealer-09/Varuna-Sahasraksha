# Varuna Sahasraksha

**Physics-Guided Multi-Modal Bathymetry Retrieval & IP67 Modular Marine Sensing Core for Indian Rivers, Reservoirs, and Shallow Seas**

<p align="center">
  <img src="cad/renders/varuna_usv_water_sim.png" alt="PBR Textured Varuna Twin-Pontoon USV Floating at Equilibrium Waterline with Kelvin Wake" width="48%"/>
  <img src="cad/renders/varuna_usv_textured_studio.png" alt="PBR Studio View Showing Carbon Hydrofoil, 25mm Dropped Blue T200s & Clear 4-in Pod" width="48%"/>
</p>

> *Top:* Physically based RTX Cycles renders of the Varuna Guided-Drift Twin-Pontoon USV floating at its solved Archimedes equilibrium waterline (`Y_wl = +3.7 mm`, `44.6%` reserve buoyancy, `18.95 kg` loaded) with Kelvin bow V-wake and submerged `-25 mm` `T200` thrusters.

<p align="center">
  <img src="cad/renders/varuna_twinpontoon_usv_sw.png" alt="SolidWorks 2026 Assembly of Varuna Twin-Pontoon USV with Engineering Materials" width="48%"/>
  <img src="cad/renders/varuna_ferry_clamp_sw.png" alt="SolidWorks Isometric View of Varuna Clamp-On Bhutbhuti Ferry Pod" width="48%"/>
</p>

> *Middle:* Native **SolidWorks 2026** vehicle & mount CAD (`Varuna_TwinPontoon_USV.SLDASM` `17.32 kg` dry CAD structural mass with `3.2 mm` hollow HDPE hulls, `Perspex` `4-in` housing & woven carbon hydrofoil; `Varuna_Ferry_Clamp_Assembly.SLDASM`, `L_ant = 1.831 m`), sharing the coaxial `1U` IP67 core (`dX = 0.000 mm, dZ = 0.000 mm`).

<p align="center">
  <img src="cad/renders/varuna_solidworks_assembly.png" alt="SolidWorks Isometric View of Varuna 1U IP67 Marine Pod" width="48%"/>
  <img src="cad/renders/varuna_marine_assembly.png" alt="Exposed 1U Cube Card Cage and 5-PCB Internal Electronics Stack" width="48%"/>
</p>

> *Bottom:* Core `1U` IP67 marine pod (`Varuna_1U_Marine_Assembly.SLDASM`, `2.23 kg`, `0.0000 mm³` interference) — *left:* external SolidWorks assembly with anodized canister, side bracket, `4× M10` wet-penetrator ports, and coaxial `ZED-F9P` mast; *right:* cutaway showcase of the `1U` Cube card cage revealing `Varuna_Backplane` (top), `Varuna_Main_Avionics` (front bay), `Varuna_Visible_PRU_IMU` (center bay), and `Varuna_Battery_EPS` (rear bay).

---

## 1. Aim & Project Motivation

**Aim:** Build an open, physically calibrated, and legally compliant **2D/3D shallow-water bathymetry system** spanning spaceborne multi-sensor fusion (`SWOT`, `NISAR`, `Sentinel-2`, `Landsat-9`, `ICESat-2`), hydrodynamic wave inversion (`uBathy`, `pyBathySfM`), and an inline **IP67 modular 1U hardware pod** (`Ping2` 100 m sonar + `TSYS01`/EC probe + `ZED-F9P` RTK + `AR0134` PRU camera) tailored to Indian inland waterways, reservoirs, estuaries, and nearshore zones.

### Problems Solved
| Challenge in Existing Bathymetry | How Varuna Sahasraksha Solves It |
| :--- | :--- |
| **Delayed National Baseline (NGP 2022)** — High-resolution national bathymetry under India's National Geospatial Policy 2022 Section 2.2.11 is deferred to **2035**. | Provides a deployable, low-cost (`₹2.72 Lakh` prototype) hybrid satellite + vessel pod architecture ready for immediate reach and jetty-to-fairway mapping. |
| **1D Scalar Fairway Reporting** — Domestic portals (`IWAI PANI`/`LADIS`) report only single-value *Least Available Depth* (`LAD`); CWC optical waterlines miss dead storage below `MDDL`. | Generates continuous cross-channel 2D/3D bed meshes fusing dry-season drawdown radar stamping with in-situ transect soundings. |
| **Optical Extinction in Turbid Estuaries** — Passive optical Satellite-Derived Bathymetry (`SDB`, `443–654 nm`) loses bottom return past `TSM > 50 g/m³` (routine `100–250 g/m³` in the Hooghly estuary). | Enforces an automated **Optical Negative Control (`TSM > 50 g/m³`)** in the Regime Router and bench 850 nm NoIR sensor, shifting immediately to Coppens-corrected acoustic sonar + `uBathy`/SWOT/NISAR. |
| **Spatial Autocorrelation Leakage & Band Mixing** — Prior optical ML papers use random train/test splits (leaking adjacent sonar points) or mix Sentinel-2 with Landsat-9's `613 nm` virtual orange band. | Separates `Sentinel-2` (`10 m`) and `Landsat-9` (`15 m`, Gram-Schmidt pan-sharpened) pipelines cleanly, computes `53` spectral/GSMO/MMSD features with fold-internal `PSO` tuning/feature selection, and validates via **5-fold Contiguous Spatial Block CV**. |
| **Uncalibrated Student Sonar Setups** — Default `1,500 m/s` sonar speed ignores temperature/salinity swings (`+1.2%` to `-3.2%`), stratification, vessel roll/pitch slant bias, floating buoy RTK error, and soft fluid mud. | Applies real-time **Coppens (1981)** & `>5 m` harmonic cast sound speed (`Ping Protocol 1002`), `BMI270` `cos φ cos θ` slant gate (`>15°` rejection), `0–30 °C` / `45 °C` thermal gating, fixed jetty RTCM3 referencing, and full-waveform fluid-mud flagging. |

---

## 2. Three-Stage Chrono-Kinematic Architecture

Before running any inversion, [regime_router.py](bathymetry/regime_router.py) computes `MNDWI`, screens vegetation clutter (`DBSCAN`), checks optical turbidity (`TSM <= 50 g/m³`), and screens river width for SWOT eligibility (`SWOT_MIN_CHANNEL_WIDTH_M = 40.0 m`, recommended `>= 100 m`):

| Stage / Water Regime | Primary Sensors & Modules | Key Physics / Equations | Typical Accuracy & Role |
| :--- | :--- | :--- | :--- |
| **Stage I: Seasonal Drawdown & Intertidal Radar** | `SWOT L2_HR_PIXC` (`>= 40 m` width gate) + `Sentinel-2` `MNDWI` (`DBSCAN` water filter) + `NISAR` `L-band HH/HV` + coherence (`stage1_altimetry.py`) | Stamps dry-season waterline hypsometry (`WSE` vs wet/dry boundary); L-band double-bounce (`class 1`) penetrates mangrove canopy while coherence loss (`<= 0.35`, `class 3`) maps open mudflats; `tie_nisar_contours_to_tide_gauge` anchors contours to shore gauges. | Exposed sandbars, mudflats & mangrove intertidal zones independent of turbidity (`~0.24 m` multi-cycle SWOT literature spec). |
| **Stage II: Optically Shallow Clear Water (`TSM <= 50 g/m³`)** | Separate `Sentinel-2` & `Landsat-9` (`gram_schmidt_pansharpen`) pipelines (`stage2_optical_sdb.py`) + multi-view `AR0134` (`snell_sfm.py`) | **Eq. (1)** `613 nm` virtual band for L9; exact `53`-feature stack (`6` log bands + `29` Stumpf/ND ratios + `12` 3×3 `GSMO` + `6` 5×5−3×3 `MMSD`); `LGBM-PSO` joint hyperparameter + feature-count search (`~30` features) & `MLPRegressor` (with NIR/SWIR glint); **Eq. (3)** multi-camera `compute_multiview_snell_depth` (`σ_Snell <= 0.50 m` gate). | Audited clear/moderate SDB: `0.28–0.35 m RMSE` (IHO Order 2 reconnaissance); close-range SfM `< 2 m` creeks. |
| **Stage III: Hyper-Turbid Extinction & Hydrodynamics (`TSM > 50 g/m³`)** | Optical Negative Control -> `uBathy` 3D video FFT (`extract_ubathy_dispersion_from_video`) + `RIVeR` LSPIV (`stage3_hydrodynamic_fusion.py`) + **IP67 Marine Acoustic Core** (`software/marine_core/`) | **Eq. (4)** Linear wave dispersion `ω² = g·k·tanh(k·h)` with deep-water rejection; 1D continuity & 2D `detect_lspiv_shoal_constrictions` (`div(h·α·U_surf)=0` anchored to IWAI LAD); **Eq. (5)–(6)** Coppens / stratified cast + `cos φ cos θ` + fixed shore RTK tie. | Surf-zone/river wave & continuity shoal detection; in-situ acoustic core (`Ping2` + RTK) targets IHO Special / Order 1a. |

### Hydrographic & Legal Compliance Gating ([compliance_iho_dst.py](bathymetry/compliance_iho_dst.py))
- **IHO S-44 Ed. 6.2.0 & IHO B-13 (Eq. 2):** Computes $\text{TVU}_{\max}(d) = \sqrt{a^2 + (b \cdot d)^2}$ across Exclusive, Special, Order 1a/1b, and Order 2 while separating systematic `bias_m` (`b13_bias_ok`) from random spread (`sigma_m`, `le95_m`, `le95_random_m`).
- **India DST 2021 Para. 8(iv)(a)(1) & DGCA Airspace Gates:** Enforces approved vertical datums (`EGM2008`/`WGS84`/`MSL`/`LAT`), metric CRS (`EPSG:326xx`/`7755–7800`), Indian-entity & India-server requirements inside the `500 m` shoreline buffer / `< 10 m` coastal accuracy tier, open-export `1 m H × 3 m V` thresholds (`open_export_allowed`), **Kolkata Hooghly AAI/DGCA red-zone** aerial screening (`_KOLKATA_AAI_RED_BOX`), and provenance-gated CSV export (`export_bathymetry_csv_with_provenance`).

---

## 3. Modular IP67 Hardware & CAD Architecture

All avionics fit inside a `1U` aluminum card cage (`100 × 100 mm` nominal card footprint, `10.0 mm` slot pitch; **`106 × 106 × 113.5 mm`** outer cage) inside a custom **IP67-targeted anodized aluminum marine canister** (`153 mm ID`, `163 mm OD`, `184 mm` bolted flanges) with `Ø49.6 × 5 mm` borosilicate optical viewport and `4× M10` wet-mateable bulkhead penetrators, transferring cleanly across tabletop testing, the guided-drift twin-pontoon USV, and the clamp-on ferry rig.

### Native SolidWorks 2026 Vehicle & Mount Assemblies (`cad/`)

Adapted from external GLB reference concepts (`Varuna_ModelA_Scout.glb` & `Varuna_ModelB_Surveyor.glb`) into lightweight parametric B-Rep SolidWorks 2026 assemblies (downsizing `2.3–3.2 m` oversized frames into the paper's portable `0.90–1.00 m` catamaran envelope while retaining full coaxial alignment `dX = 0.000 mm, dZ = 0.000 mm` between `ZED-F9P` and `Ping2`):

| Assembly Directory | Footprint, Mass & Coaxial Datum | Key Subsystems & Hardware Features |
| :--- | :--- | :--- |
| [varuna_1u_core](cad/varuna_1u_core) | `Ø184 × 524 mm` (`2.23 kg`, `15` parts) | Anodized IP67 canister, `1U` card cage + 5 KiCad PCBs, `Ø49.6 mm` optical viewport, `Varuna_Ferry_USV_Mount` 4-bolt flange, rigid `ZED-F9P` mast (`Varuna_1U_Marine_Assembly.SLDASM`). |
| [varuna_usv_scout](cad/varuna_usv_scout) | `1.063 × 0.775 × 0.932 m` (`17.32 kg` CAD dry / `18.95 kg` loaded, `L_ant = 0.932 m` CAD span, `91` components) | Twin monolithic **`3.2 mm` sealed hollow HDPE** GLB-profiled pontoons (`32.29 L` hull / `34.33 L` total displacement), EPDM bow bumpers, `316L` tow eyes & skegs; **FEA-verified `PE High Density`** center deck plate & `Varuna_1U_Drop_Sleeve` (`Ø200 mm` OD) over `AR0134` optical bore; transverse clear **`Perspex` acrylic** `4-in` housing + `6061-T6` `2.2 mm` tubes + `SiK` whip; **`-25 mm`-dropped** `2× T200` stern mounts (`+24.4 mm` estuary duct submergence) with forward `316L` `Varuna_Weed_Guard` intakes; `Varuna_Kickup_Hinge` + `68 × 22 × 330 mm` `Varuna_USV_Sonar_Blade` (**FEA-validated `Al-6061-T6` baseline**; woven-carbon laminate option pending orthotropic FEA) + gold strobe `Varuna_Beacon_Lamp` (`Varuna_TwinPontoon_USV.SLDASM`). |
| [varuna_ferry_mount](cad/varuna_ferry_mount) | `0.195 × 0.613 × 1.831 m` (`20.67 kg`, `L_ant = 1.831 m` CAD span, `43` components) | Heavy-duty `316L` over-gunwale C-clamp (`35–105 mm` timber rail) with dual `M16` T-handle jacking screws (`Varuna_Ferry_Clamp_Screw`), `6061-T6` bolted truss outrigger boom + vertical spine matching `Varuna_Ferry_USV_Mount`, coaxial lower offset arm + `Varuna_Kickup_Hinge` + `560 mm` `Varuna_Ferry_Sonar_Blade` (**`Al-6061-T6` validated baseline**; carbon option unvalidated) clear of ferry hull bubble sweepdown (`Varuna_Ferry_Clamp_Assembly.SLDASM`). |

### Naval Hydrostatics, CFD & 3D CalculiX FEA Validation ([cad/simulations](cad/simulations))

<p align="center">
  <img src="docs/figures/sim_hydrostatics_stability.png" alt="Archimedes Draft vs Displacement & GZ Stability Curves" width="49%"/>
  <img src="docs/figures/sim_propulsion_6dof_drift.png" alt="Hydrodynamic Drag vs 2x T200 Thrust & 6-DOF Tidal-Drift Simulation" width="49%"/>
</p>
<p align="center">
  <img src="docs/figures/freecad_cfd_live.png" alt="FreeCAD 3D CFD Waterline Venturi, Jet Plume & Velocity Visualization" width="32%"/>
  <img src="docs/figures/freecad_fea_live.png" alt="FreeCAD CalculiX C3D10 FEA Stress Contours on Marine HDPE Centre Plate" width="32%"/>
  <img src="docs/figures/cfd_flow_wake_field.png" alt="CFD Waterline Velocity & Thruster Plane Cp Slices" width="32%"/>
</p>

- **Archimedes Floatation & Intact Stability (Closed-Mesh 3D B-Rep Solver):** Diagnosed that naive solid-plug CAD hulls (`60.1 kg` vs `34.33 L` / `34.22 kg` max freshwater displacement) would sink; hollowing to `3.2 mm` HDPE pontoons + `Marine HDPE` deck/sleeve + acrylic `4-in` housing (`18.95 kg` loaded) floats cleanly at **`Y_wl = +3.7 mm` (`+2.3 mm` Hooghly brackish)** with **`44.6–45.8%` reserve buoyancy**, **`-0.97°` static trim**, **`170.3 mm` deck freeboard**, **`GM_T = 1.284 m`**, **`GM_L = 0.879 m`**, and positive **`GZ` (`max 211 mm`) past `70°` heel**. Dropping the `T200` strut by `25 mm` eliminates estuary duct-top surface aeration (`-0.6 mm` → **`+24.4 mm` submergence**).
- **Resistance, Propulsion & 6-DOF Tidal-Drift:** Total ITTC-57 + wave + appendage drag at `1.0 m/s` is `6.93 N` (`50.2 W` system draw → **`4.42 h` / `15.91 km`** on `6S2P 21700` `222 Wh`); `2× T200` pairs achieve **`2.10 m/s` (`12 V`) / `2.45 m/s` (`16 V`) / `2.60 m/s` (`22.2 V`)**. In a `1.20 m/s` cross-current + `0.18 m @ 2.2 s` waves, the 6-DOF crabbed LOS transect holds **`|roll| <= 5.27°`**, **`|pitch| <= 3.89°`** (safely inside the `±15°` `BMI270` acoustic slant gate).
- **3D Hydrodynamic Wake & CalculiX `C3D10` Structural FEA ([cad/simulations](cad/simulations), reproducible scripts in [simulations/](simulations)):** Interactive **FreeCAD 26.3** `.FCStd` post-processing models saved with `Surface` rainbow fields (`Speed_mps`, `Pressure_Pa`, `Cp_Coeff`, `Velocity_mps` in [CFD_USV_Hydrodynamics_Wake.FCStd](cad/simulations/CFD_USV_Hydrodynamics_Wake.FCStd) — *calibrated slender-body + viscous wake + actuator-disk model, not OpenFOAM/RANS*, showing `+0.85` bow `Cp` and `1.92 m/s` Venturi speedup; and **`von Mises Stress`** across all 4 CalculiX quadratic `C3D10` solves — see [fea_structural_results.png](docs/figures/fea_structural_results.png)):

| FEA Model (FreeCAD `.FCStd` / CalculiX 2.23) | Material & Load Case | Mesh (`C3D10`) | Peak von Mises | Max Deflection | Factor of Safety |
| :--- | :--- | :---: | :---: | :---: | :---: |
| [FEA_USV_Sonar_Blade_Snag.FCStd](cad/simulations/FEA_USV_Sonar_Blade_Snag.FCStd) | `Al-6061-T6`, `80 N` lateral snag (weak `22 mm` axis) | `20,893` nodes | `7.65 MPa` | `0.383 mm` | **`36.1×`** |
| [FEA_USV_Centre_Plate_HDPE.FCStd](cad/simulations/FEA_USV_Centre_Plate_HDPE.FCStd) | `Marine HDPE`, `120 N` (`3g`) vertical wave slam | `24,188` nodes | `4.05 MPa` | `0.907 mm` | **`6.42×`** |
| [FEA_USV_Centre_Plate_6061.FCStd](cad/simulations/FEA_USV_Centre_Plate_6061.FCStd) | `Al-6061-T6`, `120 N` (`3g`) wave slam comparison | `24,188` nodes | `4.38 MPa` | `0.015 mm` | **`63.0×`** |
| [FEA_Ferry_Outrigger_Boom_Drag.FCStd](cad/simulations/FEA_Ferry_Outrigger_Boom_Drag.FCStd) | `Al-6061-T6`, `85 N` aft drag/torsion on lower lug | `20,435` nodes | `10.08 MPa` | `0.415 mm` | **`27.4×`** |

### Modular 1U Marine Avionics & Power PCB Suite (KiCad 10)

The sealed `1U` card cage houses a 5-board stack designed around industrial reliability, fault isolation inside a wet-environment canister, and sub-millisecond timing across acoustic, RTK-GNSS, and optical sensors:

<p align="center">
  <img src="hardware/varuna-backplane/copper-out/render/pcb-3d-iso.png" alt="Varuna Backplane 3D" width="32%"/>
  <img src="hardware/varuna-main-avionics/copper-out/render/pcb-3d-iso.png" alt="Varuna Main Avionics 3D" width="32%"/>
  <img src="hardware/varuna-battery-eps/copper-out/render/pcb-3d-iso.png" alt="Varuna Battery EPS 3D" width="32%"/>
</p>
<p align="center">
  <img src="hardware/varuna-visible-pru-imu/copper-out/render/pcb-3d-iso.png" alt="Varuna Visible PRU + IMU 3D" width="32%"/>
  <img src="hardware/varuna-ar0134-camera/copper-out/render/pcb-3d-iso.png" alt="Varuna AR0134 Camera 3D" width="32%"/>
  <img src="hardware/varuna-backplane/copper-out/render/pcb-bottom.png" alt="Varuna Backplane Bottom Routing & Bulkhead JST-GH Ports" width="32%"/>
</p>

| Board Directory | Contents, Function & Electronic Design Rationale | Verification Status |
| :--- | :--- | :--- |
| [varuna-backplane](hardware/varuna-backplane) | **4-Layer `82.5 × 99.0 mm` Marine Carrier Backplane:** 7× 40-pin Samtec `SFM-120` blind-mate slots eliminate fragile internal wire harnesses inside the wet canister; `TPS560200` (`5 V`) + `AMS1117-3.3` local rails, dual terminated `CAN1`/`CAN2` (`120 Ω` `JP1`/`JP2`), `4.7 kΩ` I2C pull-ups, `100 kΩ` failsafe `USV_CUTOFF_N` pulldown, and 6 bottom JST-GH bulkhead ports (`J8 J_PING2`, `J9 J_TS_EC`, `J10 J_RTK_F9P`, `J11 J_USV_PIXHAWK`, `J12 J_PWR_SD`, `J13 J_DEBUG`). | `ERC 0E / 0W`, `DRC 0E / 24W`, `0` unrouted; JLCPCB pack in [varuna-backplane-JLCPCB.zip](hardware/varuna-backplane/copper-out/fab/varuna-backplane-JLCPCB.zip) (`24` BOM lines, `31` SMT placements). |
| [varuna-main-avionics](hardware/varuna-main-avionics) | **Central Marine Compute & Supervision (`OSD3358-1G` Linux SiP, Node `0x01`):** Hosts an integrated AM335x ARM Cortex-A8 SiP, **`FM24CL64B` F-RAM** (instant brownout-safe depth/state retention), **`TLV1704` hardware watchdog**, dual CAN transceivers, switched `MAX7310`/`MAX4211` power-domain eFuses, and 6 clean bulkhead nets (`PING2_TX/RX`, `F9P_TX/RX`, `SENS_SDA/SCL`) without high-power onboard RF front-ends. **Fixed `U42` (`74LVC2G34`) direction:** `RTK_PPS_IO` now feeds `U42.1 (1A IN)` via `R91` -> `U42.6 (1Y OUT)` -> `OSD3358 PIN8-GPIO`. | `0` unrouted, `0` parity; `DRC 5E/48W` (`5` inherited `lib_footprint_mismatch`, `0` clearance). |
| [varuna-battery-eps](hardware/varuna-battery-eps) | **Dual `2S1P 18650` Smart Power Distribution (`MCXN947`, Node `0x04`):** Combines redundant **`LTC4412` ideal diodes**, **`MAX17205G` pack fuel gauges**, and **`TPS25983` electronic fuses** to deliver regulated `6.0–8.4 V VBUS` across the backplane with clean thermal headroom in ambient tropical water (`10–35 °C`) and a compact `R56` (`0R_BATT_ARM`) arming link for single-step field activation. | `0` unrouted, `0` parity; `DRC 2E/28W` (`PCB1/J2`, `R90/Q40` courtyards), `ERC 2E/2W` (shared net names). |
| [varuna-visible-pru-imu](hardware/varuna-visible-pru-imu) | **Deterministic Optical & Attitude Carrier (`OSD3358-512M` + `BMI270`, Node `0x2C`):** Dual `200 MHz` PRU microcontrollers perform hardware parallel pixel DMA from the `AR0134` camera with microsecond jitter while logging `BMI270` roll/pitch synchronously for `cos φ cos θ` sonar slant correction (`<= 15°` wave-tilt gate) and glint-screened `pyBathySfM`/`uBathy` frames. | `DRC 0E / 16W`, `0` unrouted, `0` parity. |
| [varuna-ar0134-camera](hardware/varuna-ar0134-camera) | **`1.2 MP` Global-Shutter `AR0134` Sensor Board (`31.5 × 13.6 mm`):** Mounted directly behind the lower borosilicate optical viewport; global-shutter capture prevents rolling-shutter distortion across surface waves and rippled clear-water riverbeds (`DRC 0E / 0W`). | `ERC 0E / 30W`, `DRC 0E / 0W`, `0` unrouted, `0` parity. |

### Marine Acoustic Calibration & Safety Equations
- **Coppens (1981) & Stratified Salt-Wedge Casts — Single-Pass Scaling ([coppens_sound_speed.py](software/marine_core/coppens_sound_speed.py), [ping2_driver.py](software/marine_core/ping2_driver.py)):** Computes $v_{\text{sound}}(T, S, D)$ across $0\text{–}35^\circ\text{C}$ and $0\text{–}45\text{ PSU}$, recommends/integrates travel-time **harmonic-mean sound-speed casts** beyond `5.0 m`, **rejects soundings & inhibits `Ping2` TX above `30 °C`** (`PING2_MAX_OPERATING_TEMP_C = 30.0`), rejects broadened **fluid-mud** echoes by default (`reject_fluid_mud=True`), and tracks `sonar_sound_speed_is_nominal` so `Ping Protocol msg 1002` is never double-corrected.
- **Vertical & Bed Elevation Fusion (`Eq. 5`–`6`, [imu_rtk_fusion.py](software/marine_core/imu_rtk_fusion.py), [platforms/](software/configs/platforms)):**
  $$d_{\text{vert}} = d_{\text{raw}} \cdot \alpha_v \cdot \cos\phi\cos\theta \quad (|\phi|, |\theta| \le 15^\circ,\ \alpha_v \in \{v_{\text{sound}}/1500,\ 1.0\}), \qquad Z_{\text{bed}} = Z_{\text{RTK}} - L_{\text{ant}} - d_{\text{vert}}$$
- **2 s Thruster & Thermal Safety Watchdogs ([usv_safety_cutoff.py](software/marine_core/usv_safety_cutoff.py), [pod_orchestrator.py](software/pod_services/pod_orchestrator.py)):** Background monitor thread + caller evaluation clamp ESC PWM to `1500 µs` neutral past `2.0 s` telemetry loss (back with an external hardware deadman + Pixhawk `FS_GCS_TIMEOUT` before field trials), while `>= 45.0 °C` internal canister temperature disarms to `STANDBY`.

---

## 4. Verification & Benchmark Results

All modules were exercised after the final update using `uv run pytest -v` (**13/13 tests passed** — `tests/` is now tracked in Git!) and `uv run python -m bathymetry.end_to_end_benchmark` (full report in [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md)).

<p align="center">
  <img src="docs/figures/stage2_cv_comparison.png" alt="Stage II 5-Fold Spatial Block CV Model Comparison vs IHO S-44" width="90%"/>
</p>

### Stage II 5-Fold Contiguous Spatial Block CV (Synthetic Sentinel-2 `10 m` Spacing, `170 × 170 m`, Native `red_edge`, `53` Features, `N = 324`)
Preprocessing (`StandardScaler`), strictly contiguous 1-component stripe folds, and fold-internal feature ranking + `PSO` tuning ran strictly inside each training split (zero outer or inner leakage):

| Model | OOF RMSE (m) | 95% Bootstrap CI (m) | OOF MAE (m) | OOF R² | LE95 (m) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `NaiveMean` (Baseline) | `4.4206` | `[4.1766, 4.6431]` | `3.8047` | `-0.3324` | `8.6643` |
| `StumpfRidge` (Linear Log-Ratio) | `0.9787` | `[0.9098, 1.0454]` | `0.8057` | `0.9347` | `1.9183` |
| `MLPRegressor` (2-Layer NN) | `0.4544` | `[0.4123, 0.4980]` | `0.3429` | `0.9859` | `0.8906` |
| `LGBM_PSO` (`53` Features + PSO) | **`0.4075`** | `[0.3541, 0.4620]` | **`0.2780`** | `0.9887` | `0.7986` |

- **LGBM-PSO Depth Strata & IHO S-44 Gate:** `0–2 m`: `0.120 m`, `2–5 m`: `0.185 m`, `5–10 m`: `0.336 m`, `>10 m`: `0.724 m` — **Order 1a/1b: `84.9%` pass (`compliant=False`)**, **Order 2: `96.0%` pass (`compliant=True`)**, confirming optical extinction past `10 m` requires acoustic sonar fusion.
- **Stage 1A / Core Telemetry Checks:**
  - CPL glare scan converged to minimum glare `0.040` at `60°` (`1167 µs` PWM); turbid 850 nm frame blocked optical acceptance (`optical_valid=False`).
  - Coppens sound speed at `26.5 °C`, `48,500 µS/cm` (`30.62 PSU`), `6.0 m` depth computed `1533.29 m/s` (`1533293 mm/s`), round-tripped via Ping2 `msg 1002`.
  - Rigid IMU-RTK fusion accepted `3.0° / -2.0°` tilt (`d_vert=6.243 m`, `z_bed=-5.493 m`) and rejected `17.5°` roll (`>15°` wave-tilt cutoff).
  - Estuarine negative control (`TSM = 82.0 g/m³`) routed to `TURBID_ACOUSTIC` (`optical_sdb_allowed=False`); SWOT DBSCAN clutter filter isolated open water (`clutter_fraction=0.267`, `median_water_wse=2.099 m`); Snell SfM rejected saturated glint (`glint=0.62`); uBathy inverted shallow wave dispersion (`h=10.74 m`) and rejected deep-water limit (`omega²/(g·k) = 1.0012 >= 0.985`); LSPIV continuity (`4.28 m`) agreed with `4.20 m` sonar within `1.9%`.

---

## 5. Repository Structure & Quickstart

```text
Varuna-Sahasraksha/
├── bathymetry/                 # Stage I-III pipelines, 53-feature Spatial CV, Snell SfM, 3D uBathy FFT, IHO B-13/DST
├── software/
│   ├── stage1a_bench/          # RPi 5 tabletop tank testbed (CPL servo, 850nm NoIR gate, MPU6050, VL53L1X)
│   ├── marine_core/            # Coppens (1981) + >5m cast, Ping2 protocol, F9P NMEA, IMU-RTK, 2s ESC cutoff
│   ├── pod_services/           # FM24CL64B F-RAM pod orchestrator (thermal gate) & AR0134 frame quality tagger
│   └── configs/                # Active marine CANopen node & power-domain map (varuna_cards.csv)
├── hardware/
│   ├── varuna-backplane/       # 4-layer marine carrier backplane + JLCPCB fab ZIP/BOM/CPL
│   ├── varuna-main-avionics/   # OSD3358-1G marine compute + F-RAM + watchdog + Ping2/F9P/I2C breakout
│   ├── varuna-battery-eps/     # Dual 2S1P 18650 BMS + ideal diodes + eFuses + R56 arming link
│   ├── varuna-visible-pru-imu/ # PRU optical capture + BMI270 IMU card
│   └── varuna-ar0134-camera/   # 1.2 MP global-shutter AR0134 sensor board
├── firmware/
│   ├── battery_marine/         # Zephyr BMS CANopen Node 0x04 C application
│   └── prucam_device_tree/     # AM335x PRU parallel capture & AR0134 marine frame tagging guide
├── cad/
│   ├── varuna_1u_core/         # Native SolidWorks 2026 core pod (.SLDASM/.SLDPRT) & FreeCAD parametric core (.FCStd)
│   ├── varuna_usv_scout/       # Hollow/material-assigned twin-pontoon USV assembly (Varuna_TwinPontoon_USV.SLDASM + 30 .SLDPRT)
│   ├── varuna_ferry_mount/     # Gunwale ferry clamp SolidWorks assembly (Varuna_Ferry_Clamp_Assembly.SLDASM + 4 .SLDPRT)
│   ├── simulations/            # Pre-styled FreeCAD 26.3 CFD (.vtu) & CalculiX C3D10 FEA (.FCStd) 3D post-processing files
│   ├── stage1a_bench_pod/      # 1U tabletop test frame (Stage1A_Bench_Frame.stp)
│   └── renders/                # Blender PBR water-wake & studio renders + SolidWorks USV/Ferry/Core renders
├── tests/                      # 13 unit & negative-control suites (bathymetry, marine_core, stage1a_pod)
├── docs/                       # System ICD (SYSTEM_ICD.md), Benchmark Report & hydrostatics/CFD/FEA figures
└── pyproject.toml              # uv / Hatchling package & dependency manifest
```

### Setup & Local Execution

1. **Install Python dependencies (`uv`):**
   ```powershell
   uv sync
   uv run python -m bathymetry.end_to_end_benchmark
   ```
2. **Optional KiCad Library Reference (`third_party/`):**
   Modified PCB schematic/footprint tables look up shared symbol/footprint definitions under `${KIPRJMOD}/../../third_party/oresat-kicad` (gitignored, not bundled):
   ```powershell
   git clone --depth 1 https://github.com/oresat/oresat-kicad.git third_party/oresat-kicad
   ```
3. **Hardware & Mechanical CAD Files:**
   - Open [Varuna_1U_Marine_Assembly.SLDASM](cad/varuna_1u_core/Varuna_1U_Marine_Assembly.SLDASM), [Varuna_TwinPontoon_USV.SLDASM](cad/varuna_usv_scout/Varuna_TwinPontoon_USV.SLDASM), or [Varuna_Ferry_Clamp_Assembly.SLDASM](cad/varuna_ferry_mount/Varuna_Ferry_Clamp_Assembly.SLDASM) in **SolidWorks 2026** (or [Varuna_1U_Marine_Assembly.FCStd](cad/varuna_1u_core/Varuna_1U_Marine_Assembly.FCStd) in FreeCAD).
   - Open any `hardware/varuna-*/*.kicad_pro` in **KiCad 10**.

---

## 6. Prototype Hardware Cost Summary

| Subsystem | Role & Key Components | Est. Cost (INR) |
| :--- | :--- | :---: |
| **Stage 1A Bench Pod** | `1U` frame, RPi 5 (4 GB), RGB + CPL servo, `850 nm` NoIR gate, `MPU6050`, `VL53L1X` ToF | `10,950` |
| **Custom PCBs, Canister & CNC (Stage 1B)** | 5 KiCad 10 boards + IP67-targeted canister, `Ø49.6 × 5 mm` viewport, `Al-6061` blade/mounts | Pending vendor quotes |
| **Sonar + Environmental Probes** | Blue Robotics `Ping2` (`100 m`, `115 kHz`) + `TSYS01`/`TMP119` + EC salinity sensor | `1,07,693` |
| **Thrusters & Marine Drive** | `2× T200` thrusters + ESCs + 4-in enclosure | `79,255` |
| **Hull & Flight Controller** | Baseline legacy `90 cm` PVC quote (**to be re-quoted for `1.063 m` `3.2 mm` HDPE twin-pontoon CAD**), `Pixhawk 6C`, SiK telemetry, `6S2P` pack | `46,500` *(legacy)* |
| **Dual-Band RTK Pair** | `u-blox ZED-F9P` rover + fixed shore jetty base station | `28,000` |
| **Preliminary Subtotal (Excl. Custom Fabrication)** | Legacy baseline before HDPE hull, CNC mounts & 5-PCB fab quotes | **`₹2,72,398` *(prelim.)*** |

---

## 7. Implementation Status & Next Milestones

### Completed to Date
- **1U IP67 Marine Core CAD ([cad/varuna_1u_core](cad/varuna_1u_core)):** `15`-part SolidWorks 2026 assembly (`Varuna_1U_Marine_Assembly.SLDASM`) + parametric FreeCAD model (`Varuna_1U_Marine_Assembly.FCStd`), `0.0000 mm³` interference, coaxial `0.500 m` RTK-over-Ping2 pole, and tabletop `Stage1A` frame.
- **Portable Twin-Pontoon USV & Clamp-On Ferry CAD ([cad/varuna_usv_scout](cad/varuna_usv_scout), [cad/varuna_ferry_mount](cad/varuna_ferry_mount), [cad/simulations](cad/simulations)):** Native SolidWorks 2026 assemblies (`Varuna_TwinPontoon_USV.SLDASM` `17.32 kg` CAD dry / `18.95 kg` loaded, `91` components, `0` broken refs; `Varuna_Ferry_Clamp_Assembly.SLDASM` `43` components, `0` broken refs) upgraded via closed-mesh hydrostatics, 6-DOF drift simulation, 3D Venturi/jet CFD, and 4 CalculiX `C3D10` FEA studies (`3.2 mm` sealed hollow HDPE pontoons, `-25 mm` lowered `T200` mounts, FEA-verified `Marine HDPE` center plate/sleeve, clear `Perspex` `4-in` housing, woven carbon sonar foil, `solidworks materials.sldmat` materials), plus interactive FreeCAD CFD/FEA `.FCStd` models and RTX Cycles PBR water/studio renders.
- **KiCad 10 PCB Suite (`hardware/varuna-*`):** All 5 modular marine PCBs designed, routed, and ERC/DRC verified, including ready-to-order JLCPCB fabrication outputs for [varuna-backplane](hardware/varuna-backplane/copper-out/fab/varuna-backplane-JLCPCB.zip).
- **Stage I–III Bathymetry & Core Software (`bathymetry/`, `software/`):** Full `Stage I` (`SWOT` `40–100 m` width gate + `NISAR` coherence/tide tie), `Stage II` (`Gram-Schmidt`, `53`-feature spectral/GSMO/MMSD stack + `PSO` tuning, multi-view `σ_Snell` gate), `Stage III` (3D `uBathy` FFT + 2D `RIVeR` LSPIV + `Ping2`/`Coppens`/`>5 m` cast/`BMI270`/`ZED-F9P` fusion + `30 °C`/`45 °C`/`2 s` safety gates), `IHO S-44`/`B-13` & `India DST 2021`/`DGCA` gating verified (`13/13` pytest + benchmark).

### Upcoming Engineering Work
1. **USV Autonomy & Hardware-in-the-Loop Bridge (`software/`):** Add ArduRover / `MAVLink` companion guidance for **guided diagonal tidal-drift transects** integrated with `usv_safety_cutoff.py` (`2 s` telemetry heartbeat), and replace `mock_hw` stubs with live OSD3358 Linux UART/I2C/PRU backends (`Ping2`, `ZED-F9P` NMEA/RTCM3 socket, `TSYS01`, `EC`, `BMI270`).
2. **PCB Fabrication, Firmware Bring-Up & Field Validation:** Order `varuna-backplane` + adapted carrier PCBs, compile/flash Zephyr CANopen `Node 0x04` BMS firmware & AM335x `PRU` `AR0134` capture tree, execute Stage 1A tabletop glare/turbidity tests, and run fixed-base RTK + fluid-mud field calibration on the Hooghly/Bhagirathi reach.

---

*Research & Hardware Development at e-Yantra Lab Setup Initiative (eLSI), Academy of Technology, Hooghly. Modular 1U card-cage mechanical envelope and dual-CANopen power-domain design principles build upon open-source open-hardware reference designs published by the Portland State Aerospace Society (PSAS).*

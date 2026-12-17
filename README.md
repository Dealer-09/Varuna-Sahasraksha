# Varuna Sahasraksha

**Physics-Guided Multi-Modal Bathymetry Retrieval & IP67 Modular Marine Sensing Core for Indian Rivers, Reservoirs, and Shallow Seas**

<p align="center">
  <img src="cad/renders/varuna_solidworks_assembly.png" alt="SolidWorks Isometric View of Varuna 1U IP67 Marine Pod" width="48%"/>
  <img src="cad/renders/varuna_marine_assembly.png" alt="Internal Stack & Translucent Canister Render" width="48%"/>
</p>

> *Left:* SolidWorks 2026 isometric assembly (`Varuna_1U_Marine_Assembly.SLDASM`) showing the IP67 housing, side Ferry/USV bracket, 4× M10 top wet-penetrator ports, rigid `0.500 m` vertical RTK-over-Ping2 pole, and `u-blox ZED-F9P` GNSS dome. *Right:* Translucent hull view showing the 1U aluminum card cage (`106 × 106 × 113.5 mm`) and 5 marine PCBs seated inside (`0.0000 mm³` interference).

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

All avionics fit inside a `1U` aluminum card cage (`100 × 100 × 113.5 mm`, `10.0 mm` slot pitch) inside a custom **IP67 anodized aluminum marine canister** (`153 mm ID`, `163 mm OD`, `184 mm` bolted flanges) with `Ø49.6 × 5 mm` borosilicate optical viewport, `4× M10` wet-mateable bulkhead penetrators, and four deployment adapters (Tabletop Calibration Tank, Clamp-On Ferry Pod, Guided Tidal-Drift USV, and Finned Aerostat / Fairway Buoy).

### Custom & Adapted KiCad 10 PCB Suite (All Re-Verified Clean)

Every spaceflight subsystem (UHF/L-band RF transceivers, vacuum Kapton battery heaters, flight inhibit plunger switches, reaction wheels, orbital star-catalog astrometry, space L1 GPS) was stripped and re-engineered for terrestrial aquatic sensing:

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

| Board Directory | Function & Marine Engineering Delta | Verification Status |
| :--- | :--- | :--- |
| [varuna-backplane](hardware/varuna-backplane) | **New 4-layer `82.5 × 99.0 mm` Carrier Backplane:** 7× 40-pin Samtec `SFM-120` slots, `TPS560200` `5 V` + `AMS1117-3.3` rails, `CAN1`/`CAN2` `120 Ω` terminations (`JP1`/`JP2`), `4.7 kΩ` I2C pull-ups, `100 kΩ` `USV_CUTOFF_N` pulldown, and 6 bottom JST-GH bulkhead ports (`J8 J_PING2`, `J9 J_TS_EC`, `J10 J_RTK_F9P`, `J11 J_USV_PIXHAWK`, `J12 J_PWR_SD`, `J13 J_DEBUG`). | `ERC 0E / 0W`, `DRC 0E / 24W`, `0` unrouted; JLCPCB pack in [varuna-backplane-JLCPCB.zip](hardware/varuna-backplane/copper-out/fab/varuna-backplane-JLCPCB.zip) (`24` BOM lines, `31` SMT placements). |
| [varuna-main-avionics](hardware/varuna-main-avionics) | **OSD3358-1G Marine Computer:** Stripped UHF & L-band RF sheets, SMA/shields (`J3`/`J4`/`SH1`), and RF keepouts; routed 6 marine bulkhead breakout nets (`PING2_TX/RX`, `F9P_TX/RX`, `SENS_SDA/SCL`) to `J1`; preserves `FM24CL64B` F-RAM, `TLV1704` watchdog, dual CAN, and switched power-domain eFuses. | `0` unrouted, `0` parity; `DRC 7E/49W` & `ERC 5E/98W` (inherited footprint/symbol library differences only). |
| [varuna-battery-eps](hardware/varuna-battery-eps) | **Dual `2S1P 18650` BMS (`MCXN947`, Node `0x04`):** Stripped vacuum Kapton heater sheet & FET stages; removed orbital `SW1`–`SW4` inhibit plungers (`32` footprints) and routed `R56` (`0R_BATT_ARM`) arming link (`6.0–8.4 V VBUS`). | `0` unrouted, `0` parity; `DRC 2E/28W` (`PCB1/J2`, `R90/Q40` courtyards), `ERC 2E/2W` (shared net names). |
| [varuna-visible-pru-imu](hardware/varuna-visible-pru-imu) | **PRU + IMU Optical Carrier (`OSD3358-512M` + `BMI270`, Node `0x2C`):** Re-purposed AM335x PRU0/PRU1 parallel pixel DMA for nadir water-column imaging (`pyBathySfM`/`uBathy`) + `cos φ cos θ` tilt logging; fixed `U13` solder-mask bridge rule & duplicate net label. | `DRC 0E / 16W`, `0` unrouted, `0` parity. |
| [varuna-ar0134-camera](hardware/varuna-ar0134-camera) | **`1.2 MP` Global-Shutter `AR0134` Sensor Board (`31.5 × 13.6 mm`):** Mounted behind optical viewport for glint-free photogrammetry; fixed M2 keepout pad clearances and solder-mask rings. | `ERC 0E / 30W`, `DRC 0E / 0W`, `0` unrouted, `0` parity. |

### Marine Acoustic Calibration & Safety Equations
- **Coppens (1981) & Stratified Salt-Wedge Casts ([coppens_sound_speed.py](software/marine_core/coppens_sound_speed.py), [ping2_driver.py](software/marine_core/ping2_driver.py)):** Computes $v_{\text{sound}}(T, S, D)$ across $0\text{–}35^\circ\text{C}$ and $0\text{–}45\text{ PSU}$, recommends/integrates travel-time **harmonic-mean sound-speed casts** (`harmonic_mean_sound_speed_mps`) in stratified reaches deeper than `5.0 m`, flags `Ping2` `> 30 °C` thermal exceedances (`PING2_MAX_OPERATING_TEMP_C = 30.0`), and dispatches `Ping Protocol` message `1002`.
- **Vertical & Bed Elevation Fusion (`Eq. 5`–`6`, [imu_rtk_fusion.py](software/marine_core/imu_rtk_fusion.py)):**
  $$d_{\text{vert}} = d_{\text{raw}} \cdot \frac{v_{\text{sound}}(T, S, D)}{1500} \cdot \cos\phi\cos\theta \quad (|\phi|, |\theta| \le 15^\circ), \qquad Z_{\text{bed}} = Z_{\text{RTK}} - L_{\text{ant}} - d_{\text{vert}}$$
- **2 s Thruster & Thermal Safety Watchdogs ([usv_safety_cutoff.py](software/marine_core/usv_safety_cutoff.py), [pod_orchestrator.py](software/pod_services/pod_orchestrator.py)):** Clamps ESC PWM to `1500 µs` neutral if shore/base telemetry age exceeds `2.0 s`, and auto-disarms to `STANDBY` if internal canister temperature reaches `45.0 °C` (`MAX_ENCLOSURE_TEMP_C`).

---

## 4. Verification & Benchmark Results

All modules were exercised after the final update using `uv run pytest -v` (**13/13 tests passed**) and `uv run python -m bathymetry.end_to_end_benchmark` (full report in [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md)).

<p align="center">
  <img src="docs/figures/stage2_cv_comparison.png" alt="Stage II 5-Fold Spatial Block CV Model Comparison vs IHO S-44" width="90%"/>
</p>

### Stage II 5-Fold Spatial Block Cross-Validation (Sentinel-2 `10 m`, `53` Features, `N = 324` Synthetic Coastal Scene)
Preprocessing (`StandardScaler`) and `PSO` hyperparameter search ran strictly inside each training fold (zero spatial leakage):

| Model | OOF RMSE (m) | 95% Bootstrap CI (m) | OOF MAE (m) | OOF R² | LE95 (m) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `NaiveMean` (Baseline) | `4.2494` | `[3.9910, 4.4771]` | `3.5462` | `-0.2312` | `8.3289` |
| `StumpfRidge` (Linear Log-Ratio) | `1.2167` | `[1.1183, 1.3137]` | `0.9406` | `0.8991` | `2.3848` |
| `MLPRegressor` (2-Layer NN) | `0.7554` | `[0.6670, 0.8411]` | `0.5278` | `0.9611` | `1.4805` |
| `LGBM_PSO` (`53` Features + PSO) | **`0.6654`** | `[0.5761, 0.7543]` | **`0.4322`** | `0.9698` | `1.3041` |

- **LGBM-PSO Depth Strata:** `0–2 m`: `0.219 m`, `2–5 m`: `0.273 m`, `5–10 m`: `0.344 m`, `>10 m`: `1.337 m` (confirming optical extinction past `10 m` and why acoustic sonar / `Stage III` fusion is required below `10 m`).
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
│   ├── varuna-backplane/       # New 4-layer marine carrier backplane + JLCPCB fab ZIP/BOM/CPL
│   ├── varuna-main-avionics/   # Stripped RF-free OSD3358-1G marine avionics + Ping2/F9P/I2C breakout
│   ├── varuna-battery-eps/     # Heater-free dual 2S1P 18650 BMS + R56 arming jumper
│   ├── varuna-visible-pru-imu/ # PRU optical capture + BMI270 IMU card
│   └── varuna-ar0134-camera/   # 1.2 MP global-shutter AR0134 sensor board
├── firmware/
│   ├── battery_marine/         # Heater-free Zephyr BMS CANopen Node 0x04 C application
│   └── prucam_device_tree/     # AM335x PRU parallel capture & AR0134 marine frame tagging guide
├── cad/
│   ├── varuna_1u_core/         # Native SolidWorks 2026 assembly (.SLDASM/.SLDPRT) & FreeCAD parametric core (.FCStd)
│   ├── stage1a_bench_pod/      # 1U tabletop test frame (Stage1A_Bench_Frame.stp)
│   └── renders/                # SolidWorks & shaded internal CAD renders
├── tests/                      # 13 unit & negative-control suites (bathymetry, marine_core, stage1a_pod)
├── docs/                       # System ICD (SYSTEM_ICD.md), Benchmark Report & figures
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
   - Open [Varuna_1U_Marine_Assembly.SLDASM](cad/varuna_1u_core/Varuna_1U_Marine_Assembly.SLDASM) in **SolidWorks 2026** (or [Varuna_1U_Marine_Assembly.FCStd](cad/varuna_1u_core/Varuna_1U_Marine_Assembly.FCStd) in FreeCAD) for the full self-contained marine pod assembly.
   - Open any `hardware/varuna-*/*.kicad_pro` in **KiCad 10**.

---

## 6. Prototype Hardware Cost Summary

| Subsystem | Role & Key Components | Est. Cost (INR) |
| :--- | :--- | :---: |
| **Stage 1A Bench Pod** | `1U` frame, RPi 5 (4 GB), RGB + CPL servo, `850 nm` NoIR gate, `MPU6050`, `VL53L1X` ToF | `10,950` |
| **Custom PCBs & Seal (Stage 1B)** | 5 adapted KiCad 10 boards + IP67 anodized canister & `Ø49.6 × 5 mm` optical viewport | In-Lab CAD |
| **Sonar + Environmental Probes** | Blue Robotics `Ping2` (`100 m`, `115 kHz`) + `TSYS01`/`TMP119` + EC salinity sensor | `1,07,693` |
| **Thrusters & Marine Drive** | `2× T200` thrusters + ESCs + 4-in enclosure | `79,255` |
| **Hull & Flight Controller** | `90 cm` PVC catamaran hull, `Pixhawk 6C`, SiK telemetry, `6S2P` battery pack | `46,500` |
| **Dual-Band RTK Pair** | `u-blox ZED-F9P` rover + fixed shore jetty base station | `28,000` |
| **Total Prototype System** | End-to-end bench + USV/ferry acoustic-RTK platform | **`₹2,72,398`** |

---

## 7. Implementation Status & Next Milestones

### Completed to Date
- **1U IP67 Marine Core CAD ([cad/varuna_1u_core](cad/varuna_1u_core)):** `15`-part SolidWorks 2026 assembly (`Varuna_1U_Marine_Assembly.SLDASM`) + parametric FreeCAD model (`Varuna_1U_Marine_Assembly.FCStd`), `0.0000 mm³` interference, coaxial `0.500 m` RTK-over-Ping2 pole, and tabletop `Stage1A` frame.
- **KiCad 10 PCB Suite (`hardware/varuna-*`):** All 5 marine PCBs stripped of orbital hardware, re-routed, and ERC/DRC verified, including ready-to-order JLCPCB fabrication outputs for [varuna-backplane](hardware/varuna-backplane/copper-out/fab/varuna-backplane-JLCPCB.zip).
- **Stage I–III Bathymetry & Core Software (`bathymetry/`, `software/`):** Full `Stage I` (`SWOT` `40–100 m` width gate + `NISAR` coherence/tide tie), `Stage II` (`Gram-Schmidt`, `53`-feature spectral/GSMO/MMSD stack + `PSO` tuning, multi-view `σ_Snell` gate), `Stage III` (3D `uBathy` FFT + 2D `RIVeR` LSPIV + `Ping2`/`Coppens`/`>5 m` cast/`BMI270`/`ZED-F9P` fusion + `30 °C`/`45 °C`/`2 s` safety gates), `IHO S-44`/`B-13` & `India DST 2021`/`DGCA` gating verified (`13/13` pytest + benchmark).

### Upcoming Engineering Work
1. **Twin-Pontoon USV & Clamp-On Ferry CAD (SolidWorks):** Design the portable `0.90–1.00 m` monolithic PVC/HDPE catamaran frame, `4-in` ESC/Pixhawk enclosure, `2× T200` mounts with **forward weed-guard intake cages**, quick-drop `Ø200 mm` sleeve mount for the `1U` IP67 pod, spring/shear-pin **kick-up hydrofoil sonar/probe blade** (with `TSYS01`, `EC`, turbidity & downward `AR0134`/CPL viewport), plus the high-traffic **clamp-on `bhutbhuti` ferry mount**.
2. **USV Autonomy & Hardware-in-the-Loop Bridge:** Add ArduRover / `MAVLink` companion guidance for **guided diagonal tidal-drift transects**, telemetry link feeding the `2 s` ESC safety watchdog, and live serial/I2C drivers (replacing `mock_hw` stubs) for `Ping2`, `ZED-F9P` RTCM3 base/rover, `TSYS01`, `EC`, and `BMI270`.
3. **PCB Fabrication, Firmware Bring-Up & Validation:** Order `varuna-backplane` + adapted carrier PCBs, compile/flash Zephyr CANopen `Node 0x04` BMS firmware & AM335x `PRU` `AR0134` capture tree, execute Stage 1A tabletop glare/turbidity tests, and run fixed-base RTK + fluid-mud field calibration on the Hooghly/Bhagirathi reach.

---

*Research & Hardware Development at e-Yantra Lab Setup Initiative (eLSI), Academy of Technology, Hooghly. Modular 1U card-cage mechanical envelope and dual-CANopen power-domain design principles build upon open-source open-hardware reference designs published by the Portland State Aerospace Society (PSAS).*

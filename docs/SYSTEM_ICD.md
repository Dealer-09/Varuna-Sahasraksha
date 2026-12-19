# Varuna Sahasraksha — System Interface Control Document (ICD)

## 1. Modular Marine Avionics & Sensing Architecture

Varuna Sahasraksha packages a sealed `1U` card-cage avionics core (`100 × 100 mm` nominal card footprint, `10.0 mm` pitch; **`106 × 106 × 113.5 mm`** outer frame-cage bounding box) inside an `IP67`-targeted anodized aluminum marine canister (`153 mm ID`, `163 mm OD`), uniting five purpose-built electronic modules around blind-mate backplane interconnects and isolated power supervision:

- **Core Subsystems:** `OSD3358-1G` Linux avionics (`varuna-main-avionics`) with `FM24CL64B` F-RAM (non-volatile brownout-safe depth/state retention) and `TLV1704` watchdog, dual `CAN1`/`CAN2`, smart `MAX7310`/`MAX4211` power-domain eFuses (isolating stalled sensor cards), `MCXN947VKLT` + `MAX17205G` + `TPS25983` + `LTC4412` dual `2S1P 18650` BMS (`varuna-battery-eps`), `AR0134` global-shutter optical PRU camera (`varuna-ar0134-camera`, **36-pin FFC** `TE_3-1734742-6` ↔ `TE_3-1734592-6`) + `BMI270` IMU (`varuna-visible-pru-imu`), `u-blox ZED-F9P` dual-band RTK rover, and the custom 4-layer [varuna-backplane](../hardware/varuna-backplane).

---

## 2. 40-Pin Backplane Bus (`TFM-120-01-L-D-RA` <-> `SFM-120-01-S-D-LC`)

| Pins | Net | Direction / Role |
| :--- | :--- | :--- |
| 1–6 | Marine Sensor IO | `PING2_TX/RX`, `F9P_TX/RX`, `SENS_SDA/SCL` on `varuna-main-avionics` (`J1`) |
| 7 | `USV_CUTOFF_N` | Active-low companion cutoff output (`PIN7-GPIO -> U42.3/U42.4 -> R94 -> J1.7 -> Backplane J11.4`); back with external hardware monoflop + Pixhawk `FS_GCS_TIMEOUT` before field trials |
| 8 | `RTK_PPS_IO` | `ZED-F9P` `1PPS` input (`Backplane J10.4 -> J2.8 -> J1.8 /PIN8-OUT -> R91 -> U42.1 (1A IN) -> U42.6 (1Y OUT) -> OSD3358 PIN8-GPIO`) |
| 9–10 | Reserved | Unconnected on standard slots |
| 11–12 | `OPD_SDA` | Shared switched power-domain I2C data (`MAX7310`) |
| 13–14 | `OPD_SCL` | Shared switched power-domain I2C clock |
| 15–16 | `OPD_PWR` | Power-domain logic pull-up rail |
| 17–18 | `CAN2_H` | Payload / imaging CANopen bus high |
| 19–20 | `CAN2_L` | Payload / imaging CANopen bus low |
| 21–22 | Reserved | Unconnected on standard slots |
| 23–26 | `VBUS` | Main `6.0–8.4 V` 2S Li-Ion power bus from `varuna-battery-eps` |
| 27–30 | `GND` | Common ground return |
| 31–32 | Reserved | Unconnected on standard slots |
| 33–34 | `CAN1_H` | Primary EPS / housekeeping CANopen bus high |
| 35–36 | `CAN1_L` | Primary EPS / housekeeping CANopen bus low |
| 37 | `MAIN-UART-TX` | Shared console / telemetry UART TX |
| 38 | `MAIN-UART-RX` | Shared console / telemetry UART RX |
| 39–40 | `VARUNA_nSD` | System shutdown control |

---

## 3. CANopen Node & Power-Domain Assignment

Defined in [software/configs/varuna_cards.csv](../software/configs/varuna_cards.csv):

| Subsystem | Node ID | Domain Addr | Always-On | Processor | Varuna Role |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `main_avionics` | `0x01` | `0x00` | `true` | `OSD3358-1G` | Central logger, Regime Router, sonar-RTK fusion, power-domain master |
| `battery_eps` | `0x04` | `0x18` | `true` | `MCXN947VKLT` | Dual `2S1P 18650` BMS + `VBUS` distribution (`6.0–8.4 V`, `R56` arming link) |
| `visible_pru_imu` | `0x2C` | `0x1C` | `false` | `OSD3358-512M` | `AR0134` PRU optical capture (`36-pin FFC`) + `BMI270` IMU (`cos phi cos theta`) |
| `marine_payload` | `0x34` | `0x00` | `true` | Avionics Bridge | `Ping2` (`J8`), `TSYS01`+EC (`J9`), `ZED-F9P` (`J10`), USV 2 s cutoff (`J11`) — currently unswitched `VBUS`; Rev B TODO: add `0x19` I2C load switch on backplane |

---

## 4. Per-Platform Lever-Arm Profiles (`software/configs/platforms/`)

| Platform | Config File | CAD `L_ant` | Status |
| :--- | :--- | :---: | :--- |
| Standalone `1U` Core Pod | `core_1u.json` | `0.500 m` | CAD datum (`phase_center_verified: false`) |
| Twin-Pontoon USV | `usv.json` | `0.932 m` | CAD dome-to-face span (`phase_center_verified: false`) |
| Clamp-On Ferry Rig | `ferry.json` | `1.831 m` | CAD assembly span (`phase_center_verified: false`) |

---

## 5. Marine Calibration Equations & Safety Gates

1. **Coppens Sound Speed (1981) — Single-Pass Contract:** Compute $v_{\text{sound}}(T, S, D)$ across $T \in [0, 35]\ ^\circ\text{C}$ and $S \in [0, 45]\ \text{PSU}$ (`software/marine_core/coppens_sound_speed.py`). **Never double-correct:** if Ping2 remains at `1500 m/s` (`sonar_sound_speed_is_nominal=True`), software multiplies by $v_{\text{sound}} / 1500$; if Ping Protocol `msg 1002` (`set_speed_of_sound`) was sent (`sonar_sound_speed_is_nominal=False`), only $\cos\phi\cos\theta$ is applied.
2. **IMU Slant-Range Compensation (`Eq. 5`):**
   $$d_{\text{vert}} = d_{\text{raw}} \cdot \alpha_v \cdot \cos\phi \cos\theta, \quad |\phi|,|\theta| \le 15^\circ, \quad \alpha_v \in \{v_{\text{sound}}/1500,\ 1.0\}.$$
3. **Orthometric Bed Elevation (`Eq. 6`):**
   $$Z_{\text{bed}} = Z_{\text{RTK}} - L_{\text{ant}} - d_{\text{vert}},$$
   using the platform-specific `L_ant` profile referenced to a fixed jetty `u-blox ZED-F9P` RTK base broadcasting RTCM3.
4. **Fluid-Mud Gate (Rejected by Default):** `analyze_fluid_mud_echo()` flags broadened/dual-peak lutocline returns; `fuse_ping_imu_rtk(..., reject_fluid_mud=True)` sets `accepted=False`, `z_bed_m=None`, `quality_tier="LOW_CONF_FLUID_MUD"`.
5. **Thermal Gating (`30 °C` Ping2 / `45 °C` Enclosure):** `> 30 °C` water or enclosure temperature triggers `ping2_tx_inhibited=True` and rejects soundings (`enforce_thermal_cutoff=True`). `>= 45 °C` enclosure drops the pod to `STANDBY` and disarms the USV watchdog.
6. **USV Watchdog (`2.0 s`):** `USVSafetyWatchdog` asserts active-low `USV_CUTOFF_N` via background monitor thread + caller evaluation when telemetry stalls. **Hardware requirement:** pair with an external hardware deadman/monoflop and Pixhawk `FS_GCS_TIMEOUT` before open-water deployment.
7. **Optical Negative Control (`TSM > 50 g/m^3`):** Disables Stage II optical SDB / ATL24 and routes surveys to acoustic sonar + Stage I/III altimetry & hydrodynamic fallback.

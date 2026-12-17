# Varuna Sahasraksha — System Interface Control Document (ICD)

## 1. Design Principle: Terrestrial / Marine Adaptation

Varuna Sahasraksha packages a sealed `1U` (`100 × 100 × 113.5 mm`) aluminum card-cage avionics core inside an `IP67` marine canister (`153 mm ID`, `163 mm OD`), dropping all spaceflight subsystems and retaining only aquatic/bathymetric sensing primitives:

- **Kept & Adapted:** `OSD3358-1G` Linux avionics (`varuna-main-avionics`) + `FM24CL64B` F-RAM + `TLV1704` watchdog, dual `CAN1`/`CAN2`, smart `MAX7310`/`MAX4211` power-domain eFuses, `MCXN947` + `MAX17205G` + `TPS25983` + `LTC4412` dual `2S1P 18650` BMS (`varuna-battery-eps`), `AR0134` global-shutter optical PRU camera (`varuna-ar0134-camera`) + `BMI270` IMU (`varuna-visible-pru-imu`), and the custom 4-layer [varuna-backplane](../hardware/varuna-backplane).
- **Removed:** Space UHF/L-band RF transceivers, burnwire/antenna deployers, vacuum Kapton battery heaters, flight inhibit switches, reaction wheels/magnetorquers, space L1 GPS (replaced by `u-blox ZED-F9P` dual-band RTK), and star-catalog astrometry.

---

## 2. 40-Pin Backplane Bus (`TFM-120-01-L-D-RA` <-> `SFM-120-01-S-D-LC`)

| Pins | Net | Direction / Role |
| :--- | :--- | :--- |
| 1–10 | Slot Breakout / Marine IO | `PING2_TX/RX`, `F9P_TX/RX`, `SENS_SDA/SCL`, `USV_CUTOFF_N` on `varuna-main-avionics` (`J1`) |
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

## 3. CANopen Node & Switched Power-Domain Assignment

Defined in [software/configs/varuna_cards.csv](../software/configs/varuna_cards.csv):

| Subsystem | Node ID | Domain Addr | Processor | Varuna Role |
| :--- | :--- | :--- | :--- | :--- |
| `main_avionics` | `0x01` | `0x00` | `OSD3358-1G` | Central logger, Regime Router, sonar-RTK fusion, power-domain master |
| `battery_eps` | `0x04` | `0x18` (always-on) | `MCXN947` | Dual `2S1P 18650` BMS + `VBUS` distribution (no vacuum heater) |
| `visible_pru_imu` | `0x2C` | `0x1C` | `OSD3358-512M` | `AR0134` PRU optical capture + `BMI270` IMU (`cos phi cos theta`) |
| `marine_payload` | `0x34` | `0x19` | Avionics Bridge | `Ping2` 100 m sonar (`J8`), `TSYS01`+EC (`J9`), `ZED-F9P` (`J10`), USV 2 s cutoff (`J11`) |

---

## 4. Marine Calibration Equations & Safety Gates

1. **Coppens Sound Speed (1981):** Compute $v_{\text{sound}}(T, S, D)$ across $T \in [0, 35]\ ^\circ\text{C}$ and $S \in [0, 45]\ \text{PSU}$ (`software/marine_core/coppens_sound_speed.py`) and push updates via Ping Protocol `msg 1002` (`set_speed_of_sound`).
2. **IMU Slant-Range Compensation (`Eq. 5`):**
   $$d_{\text{vert}} = d_{\text{raw}} \times \frac{v_{\text{sound}}(T, S, D)}{1500} \times \cos\phi \cos\theta, \quad |\phi|,|\theta| \le 15^\circ.$$
3. **Orthometric Bed Elevation (`Eq. 6`):**
   $$Z_{\text{bed}} = Z_{\text{RTK}} - L_{\text{ant}} - d_{\text{vert}}, \quad L_{\text{ant}} = 0.500\ \text{m},$$
   referenced to a fixed jetty `u-blox ZED-F9P` RTK base broadcasting RTCM3.
4. **Fluid-Mud Gate:** `analyze_fluid_mud_echo()` logs the full Ping2 echo-strength profile envelope and flags broadened/multi-peak low-confidence lutocline returns (`fluid_mud_flag`).
5. **USV Watchdog (`2.0 s`):** `USVSafetyWatchdog` asserts `USV_CUTOFF_N` and clamps ESC output to `1500 us` neutral whenever base telemetry stalls.
6. **Optical Negative Control (`TSM > 50 g/m^3`):** Disables Stage II optical SDB / ATL24 and routes surveys to acoustic sonar + Stage I/III altimetry & hydrodynamic fallback.

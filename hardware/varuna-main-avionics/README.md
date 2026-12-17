# Varuna Main Avionics Board (`varuna-main-avionics`)

![3D Render of Varuna Main Avionics](copper-out/render/pcb-3d-iso.png)

Core marine compute and power-domain supervisory board hosting an `OSD3358-1G` ARM Cortex-A8 Linux SiP, `FM24CL64B` 8 KB F-RAM, `TLV1704` hardware watchdog, dual CAN transceivers, and smart I2C power-domain switches (`MAX7310` / `MAX4211`).

## Hardware Architecture & Component Choices
- **Low-Noise Non-RF Compute Carrier:** Integrates the full AM335x compute core, RAM, and PMIC inside a compact `1U` SiP footprint without high-power onboard RF front-ends, keeping the electromagnetic noise floor clean beside sensitive acoustic sonar, EC conductivity, and dual-band RTK receivers inside the sealed aluminum canister.
- **Brownout & Fault Resilience:** Pairs `FM24CL64B` F-RAM (instant non-volatile logging on sudden battery drop) with `TLV1704` watchdog reset supervision and per-slot smart eFuses that can power-cycle any stalled sensor card independently.
- **Marine Peripheral Breakout (`J1`):** Routes six dedicated signals directly to the backplane bulkhead harness for `Ping2` sonar (`PING2_TX`, `PING2_RX`), `ZED-F9P` RTK (`F9P_TX`, `F9P_RX`), and water temperature/conductivity probes (`SENS_SDA`, `SENS_SCL`).
- **Role in Varuna Sahasraksha:** Executes `VarunaPodOrchestrator`, Coppens (`1981`) speed-of-sound updates (`Ping Protocol msg 1002`), IMU-RTK bed elevation fusion (`Eq. 5`–`6`), fluid-mud profile logging, and the `2.0 s` USV safety cutoff watchdog (`USV_CUTOFF_N`).

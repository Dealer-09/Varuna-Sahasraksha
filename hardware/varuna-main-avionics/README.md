# Varuna Main Avionics Board (`varuna-main-avionics`)

![3D Render of Varuna Main Avionics](copper-out/render/pcb-3d-iso.png)

Core marine compute and power-domain controller derived from open-source PSAS modular avionics (`OSD3358-1G` ARM Cortex-A8 Linux SiP, `FM24CL64B` 8 KB F-RAM, `TLV1704` hardware watchdog, dual CAN transceivers, and smart I2C power-domain switches).

## Terrestrial / Marine Adaptations
- **Space RF Stripped:** Removed UHF (`oresat-c3-sch-uhf-band`) and L-band (`oresat-c3-sch-l-band`) transceivers, RF shielding/SMA connectors (`J3`, `J4`, `SH1`), and RF copper keepouts; migrated PCB outline to no-RF card variant (`ORESAT-CARD-V1.3-0RF`).
- **Marine Peripheral Breakout:** Wired and routed six breakout signals to `J1` for `Ping2` sonar (`PING2_TX`, `PING2_RX`), `ZED-F9P` RTK (`F9P_TX`, `F9P_RX`), and water temperature/conductivity probes (`SENS_SDA`, `SENS_SCL`).
- **Role in Varuna Sahasraksha:** Executes `VarunaPodOrchestrator`, Coppens (`1981`) speed-of-sound updates (`Ping Protocol msg 1002`), IMU-RTK bed elevation fusion (`Eq. 5`–`6`), fluid-mud profile logging, and the `2.0 s` USV safety cutoff watchdog (`USV_CUTOFF_N`).

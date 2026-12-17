# Varuna Marine 1U Backplane & Payload Hub (`varuna-backplane`)

![3D Render of Varuna Marine Backplane](copper-out/render/pcb-3d-iso.png)

Custom 4-layer marine carrier backplane (`82.5 × 99.0 mm`) interfacing the IP67 pod's modular card stack with external underwater acoustic, environmental, RTK-GNSS, and USV telemetry harnesses.

## Key Hardware Features
- **Card Cage Interconnect (`J1`–`J7`):** Seven 40-pin Samtec `SFM-120` sockets aligned to the mechanical card pitch (`10.0 mm` spacing).
- **On-Board Power Conditioning:** `TPS560200DBVR` (`5 V` buck rail at `4.985 V`) and `AMS1117-3.3` linear regulator feeding local pull-ups and external breakout telemetry.
- **Dual CANopen Buses + Termination:** Isolated `CAN1` (EPS/housekeeping) and `CAN2` (payload/imaging) buses with solder-jumper selectable `120 Ω` termination resistors (`JP1`, `JP2`).
- **Bottom-Side Marine JST-GH Breakout Connectors:**
  - `J8 (J_PING2)`: UART link to Blue Robotics Ping2 100 m echosounder (`115 kHz`)
  - `J9 (J_TS_EC)`: Shared `SENS_SDA` / `SENS_SCL` I2C bus (`4.7 kΩ` pull-ups) for `TSYS01`/`TMP119` temperature and electrical conductivity (EC) probes
  - `J10 (J_RTK_F9P)`: UART + `1PPS` interface for u-blox `ZED-F9P` dual-band RTK rover
  - `J11 (J_USV_PIXHAWK)`: Thruster ESC watchdog `USV_CUTOFF_N` line with `100 kΩ` failsafe pulldown
  - `J12 (J_PWR_SD)`: Main power/shutdown trunk
  - `J13 (J_DEBUG)`: Console UART debug port

## Fabrication Artifacts
- **Manufacturing Pack:** [varuna-backplane-JLCPCB.zip](copper-out/fab/varuna-backplane-JLCPCB.zip) (`24` BOM lines, `31` SMT placements).

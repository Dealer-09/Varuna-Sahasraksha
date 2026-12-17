# Varuna Dual-2S Battery EPS (`varuna-battery-eps`)

![3D Render of Varuna Battery EPS](copper-out/render/pcb-3d-iso.png)

Dual `2S1P 18650` Li-Ion electrical power subsystem (`MCXN947` MCU / CANopen Node `0x04`, `MAX17205G` fuel gauges, `TPS25983` eFuses, and `LTC4412` ideal-diode load sharing) delivering regulated `6.0–8.4 V VBUS` across the backplane.

## Hardware Architecture & Component Choices
- **Redundant Ideal-Diode Power Path:** `LTC4412` controllers automatically OR-combine both `2S1P 18650` packs with minimal voltage drop, while `TPS25983` programmable eFuses protect the `1U` card stack against wet-harness shorts or downstream overcurrent.
- **Coulomb Counting & Ambient Marine Arming:** Dual `MAX17205G` fuel gauges report pack state-of-charge, voltage, and pack temperatures (`10–35 °C` estuarine ambient operation without parasitic cell heaters), and a compact zero-ohm marine arming link (`R56`, `0R_BATT_ARM`) ties `/NEG-BATT-DISC-COM` to `/INH-NEG-BATT_DISC` for sealed single-step deployment.
- **Firmware:** Paired with [firmware/battery_marine](../../firmware/battery_marine) (`CONFIG_VARUNA_MARINE_NO_HEATER=y`, `BAT_LEVEL_LOW = 6500 mV`).

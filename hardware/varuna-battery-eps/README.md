# Varuna Dual-2S Battery EPS (`varuna-battery-eps`)

![3D Render of Varuna Battery EPS](copper-out/render/pcb-3d-iso.png)

Dual `2S1P 18650` Li-Ion electrical power subsystem (`MCXN947` MCU / CANopen Node `0x04`, `MAX17205G` fuel gauges, `TPS25983` eFuses, and `LTC4412` ideal-diode load sharing) delivering `6.0–8.4 V VBUS` across the backplane.

## Terrestrial / Marine Adaptations
- **Vacuum Heaters Stripped:** Removed the spaceflight Kapton heater sheet (`oresat-batteries-sch-heater`), FET stages, and associated thermal components not needed in tropical/estuarine marine deployments.
- **Flight Inhibit Switches Replaced:** Removed orbital spring-plunger inhibit switches (`SW1`–`SW4`) and added a direct marine arming jumper (`R56`, `0R_BATT_ARM`) linking `/NEG-BATT-DISC-COM` to `/INH-NEG-BATT_DISC`.
- **Firmware:** Paired with [firmware/battery_marine](../../firmware/battery_marine) (`CONFIG_VARUNA_MARINE_NO_HEATER=y`, `BAT_LEVEL_LOW = 6500 mV`).

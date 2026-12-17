# Varuna Sahasraksha — Marine Battery-EPS Zephyr App (`battery_marine`)

Heater-free CANopen Node `0x04` BMS polling application for [varuna-battery-eps](../../hardware/varuna-battery-eps) (`nucleo_f091rc` / STM32F091RC).

## Marine Modifications
- **No Heater Control:** `CONFIG_VARUNA_MARINE_NO_HEATER=y` enforces heater-free compilation matching the stripped `varuna-battery-eps` hardware and `R56` (`0R_BATT_ARM`) jumper.
- **BMS Telemetry & Cutoff Alignment:** Retains CANopenNode v4 PDO mapping (`board_sensors_init` / `board_sensors_fill_od`) and matches `BAT_LEVEL_LOW_MV = 6500` in [pod_orchestrator.py](../../software/pod_services/pod_orchestrator.py).

## Build Status Note
`west` and `arm-none-eabi-gcc` are not installed on this Windows host (`C:\Users\ASUS`), so ELF binary compilation was not run locally. Build inside a Zephyr SDK environment linked with the CANopen common module (`ZEPHYR_EXTRA_MODULES`).

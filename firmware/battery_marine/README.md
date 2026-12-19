# Varuna Sahasraksha — Marine Battery-EPS Zephyr App (`battery_marine`)

Marine CANopen Node `0x04` BMS polling application for [varuna-battery-eps](../../hardware/varuna-battery-eps) (**NXP `MCXN947VKLT`**, 100-HLQFP — aligned with the PCB schematic and layout).

## Key Firmware Settings
- **Target MCU Alignment:** Uses `MCXN947` / `CONFIG_VARUNA_BATTERY_NODE_ID=0x04` (removed legacy `STM32F091RC` / `nucleo_f091rc` `FLASH->OBR` guards).
- **Ambient Marine Power Profile:** `CONFIG_VARUNA_MARINE_NO_HEATER=y` matches the dual `2S1P 18650` `varuna-battery-eps` carrier and `R56` (`0R_BATT_ARM`) direct arming link.
- **BMS Telemetry & Cutoff Alignment:** Retains CANopenNode v4 PDO mapping (`board_sensors_init` / `board_sensors_fill_od`) and matches `BAT_LEVEL_LOW_MV = 6500` in [pod_orchestrator.py](../../software/pod_services/pod_orchestrator.py).

## External Dependencies & Build Status Note
- External Zephyr CANopenNode module (`VARUNA_CANOPEN_MODULES`), Object Dictionary (`OD.h`), `board_sensors.h/.c`, and MCXN947 Zephyr board devicetree overlay are **not yet bundled** in this repository.
- `west` and `arm-none-eabi-gcc` are not installed on this Windows workstation, so ELF compilation has not yet been executed locally.

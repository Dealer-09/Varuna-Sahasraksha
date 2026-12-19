# Varuna Visible PRU + IMU Acquisition Node (`varuna-visible-pru-imu`)

![3D Render of Varuna Visible PRU and IMU](copper-out/render/pcb-3d-iso.png)

Real-time optical capture and inertial attitude card (`OSD3358-512M` dual `200 MHz` Programmable Real-Time Units + `BMI270` 6-DOF IMU + **`36-pin` FFC interface**, `TE_3-1734592-6`, 36 signal + 2 shield pads) mounted inside the Varuna IP67 marine canister (`CANopen Node 0x2C`, smart power domain `0x1C`).

## Hardware Architecture & Component Choices
- **Deterministic PRU Nadir Photogrammetry:** Uses the AM335x's dedicated hardware PRU parallel pixel-clock DMA engine (`prudev-00A0.dtso`) instead of USB webcams so `1.2 MP` global-shutter frames from the `AR0134` daughterboard are captured with sub-millisecond timing locked to RTK `1PPS` for clear-water multi-view `pyBathySfM` (`Eq. 3`) and `uBathy` wave dispersion (`Eq. 4`).
- **Synchronized Tilt Telemetry:** Combines optical capture with a low-drift `BMI270` IMU on the same carrier card, streaming roll and pitch directly to `imu_rtk_fusion.py` (`Eq. 5` slant-range compensation & `> 15 deg` wave-tilt rejection) and `prucam_frame_tagger.py`.
- **Clean Layout Verification:** Verified clean `0` unrouted nets and `0` parity (`DRC 0E / 16W`, resolved `U13` solder-mask bridge constraints and schematic labels).

# Varuna Visible PRU + IMU Acquisition Node (`varuna-visible-pru-imu`)

![3D Render of Varuna Visible PRU and IMU](copper-out/render/pcb-3d-iso.png)

Real-time optical capture and inertial attitude card (`OSD3358-512M` dual `200 MHz` Programmable Real-Time Units + 6-DOF IMU + `30-pin` FFC interface) mounted inside the Varuna IP67 marine canister (`CANopen Node 0x2C`, smart power domain `0x1C`).

## Terrestrial / Marine Adaptations
- **Nadir Shallow-Water Photogrammetry (Not Orbital Astrometry):** Re-purposes the PRU parallel pixel-clock DMA engine (`prudev-00A0.dtso`) from star-catalog matching to `1.2 MP` nadir optical acquisition (`AR0134` daughterboard) for clear-water multi-view `pyBathySfM` (`Eq. 3`) and hover-UAV/aerostat `uBathy` wave dispersion (`Eq. 4`).
- **Synchronized Tilt Telemetry:** Streams roll and pitch angles to `imu_rtk_fusion.py` (`Eq. 5` slant-range compensation & `> 15 deg` wave-tilt rejection) and `prucam_frame_tagger.py`.
- **Design Rule Fix:** Resolved track/via solder-mask bridge constraints on `U13` and cleaned duplicate schematic power labels.

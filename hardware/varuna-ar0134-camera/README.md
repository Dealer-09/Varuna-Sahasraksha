# Varuna AR0134 Optical Camera Daughterboard (`varuna-ar0134-camera`)

![3D Render of Varuna AR0134 Camera Module](copper-out/render/pcb-3d-iso.png)

Compact `31.5 × 13.3 mm` global-shutter `1.2 MP` CMOS image sensor module (`ON Semiconductor AR0134CS`) mounted directly behind the `Ø49.6 × 5 mm` borosilicate optical viewport of the Varuna marine pod (`varuna-visible-pru-imu` FFC link).

## Hardware Architecture & Component Choice
- **Water-Column Refraction & Glint Capture:** Captures undistorted global-shutter frames (`D4`–`D11` parallel PRU bus) for shallow clear-water bathymetry (`Stage II` `pyBathySfM`, `Eq. 3`) without rolling-shutter wave smear.
- **PCB Cleanups:** Updated M2 lens-mount keepout zones to allow mounting pads, trimmed oversize bottom solder-mask graphics, and updated silkscreen markings for `Varuna AR0134`. Verified clean `0` ERC errors / `0` DRC errors.

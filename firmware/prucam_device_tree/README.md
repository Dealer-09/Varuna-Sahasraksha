# Varuna Optical & PRU Device Tree Integration (`prucam_device_tree`)

Documents the AM335x PRU parallel camera capture pipeline connecting [varuna-visible-pru-imu](../../hardware/varuna-visible-pru-imu) (`OSD3358-512M` PRU0/PRU1 + `BMI270`, CANopen Node `0x2C`) to [varuna-ar0134-camera](../../hardware/varuna-ar0134-camera) (`AR0134CS` `1.2 MP` global-shutter sensor).

## Hardware & Software Integration
1. **Bottom Optical Viewport:** Mounted directly behind the `Ø49.6 × 5 mm` borosilicate glass port inside [Varuna_1U_Marine_Assembly.SLDASM](../../cad/varuna_1u_core/Varuna_1U_Marine_Assembly.SLDASM) (`D4`–`D11` parallel PRU bus + `VSYNC`/`HSYNC`/`PCLK`).
2. **Marine Frame Tagging:** Captured global-shutter frames are passed to `software/pod_services/prucam_frame_tagger.py::tag_ar0134_frame(...)`, returning `TaggedOpticalFrame` with:
   - `frame_id`, `pps_timestamp_s` (RTK `1PPS` sync), `shape`
   - `roll_deg`, `pitch_deg` (BMI270 nadir tilt gate `<= 15 deg`)
   - `mean_intensity`, `saturated_fraction` (specular glint gate `<= 0.08`)
   - `usable_for_sfm`, `rejection_reason`
3. **Compilation Note:** `dtc` and `ti-pru-cgt` are not installed on this Windows workstation; compile `.dtso` overlays and PRU firmware on the AM335x Linux target.

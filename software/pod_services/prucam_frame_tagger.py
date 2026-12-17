"""AR0134 PRU optical camera frame tagger for Varuna Sahasraksha.

Pairs AR0134 global-shutter frames with BMI270 roll/pitch attitude and RTK 1PPS timing
for Stage II shallow-water pyBathySfM refraction correction (Eq. 3) and glint gating.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from software.marine_core.imu_rtk_fusion import IMUAttitude, MAX_VALID_TILT_DEG


@dataclass(frozen=True)
class TaggedOpticalFrame:
    """AR0134 frame metadata paired with BMI270 attitude and optical glare check."""

    frame_id: int
    pps_timestamp_s: float
    shape: tuple[int, int]
    mean_intensity: float
    saturated_fraction: float
    roll_deg: float
    pitch_deg: float
    usable_for_sfm: bool
    rejection_reason: str | None


def tag_ar0134_frame(
    frame_id: int,
    image: np.ndarray,
    pps_timestamp_s: float,
    imu: IMUAttitude,
    max_glint_fraction: float = 0.08,
    max_tilt_deg: float = MAX_VALID_TILT_DEG,
) -> TaggedOpticalFrame:
    """Evaluate AR0134 exposure saturation & BMI270 nadir tilt for pyBathySfM gating."""
    arr = np.asarray(image)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError("AR0134 image must be a non-empty 2D monochrome array")
    max_dn = 4095.0 if arr.dtype != np.uint8 else 255.0
    sat_frac = float(np.mean(arr >= 0.98 * max_dn))
    tilt_bad = abs(imu.roll_deg) > max_tilt_deg or abs(imu.pitch_deg) > max_tilt_deg
    glint_bad = sat_frac > max_glint_fraction

    reason: str | None = None
    if tilt_bad:
        reason = "NADIR_TILT_EXCEEDED_15DEG"
    elif glint_bad:
        reason = f"SPECULAR_GLINT_SATURATED ({sat_frac:.1%})"

    return TaggedOpticalFrame(
        frame_id=int(frame_id),
        pps_timestamp_s=float(pps_timestamp_s),
        shape=(int(arr.shape[0]), int(arr.shape[1])),
        mean_intensity=float(np.mean(arr)),
        saturated_fraction=sat_frac,
        roll_deg=imu.roll_deg,
        pitch_deg=imu.pitch_deg,
        usable_for_sfm=(reason is None),
        rejection_reason=reason,
    )

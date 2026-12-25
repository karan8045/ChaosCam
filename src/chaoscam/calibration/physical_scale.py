"""Physical scale calibration: manual reference ruler and known arm lengths.

Maps uniform planar image pixel distances to physical meters under a
fronto-parallel camera assumption (use ``homography.py`` when camera tilt
introduces perspective distortion).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from chaoscam.contracts.diagnostics import CalibrationData
from chaoscam.contracts.observation import FrameObservation, MarkerID
from chaoscam.core.exceptions import CalibrationError

DEFAULT_MIN_PPM = 20.0
DEFAULT_MAX_PPM = 50_000.0
_MAD_TO_STD = 1.4826


@dataclass(frozen=True)
class ArmLengthStats:
    """Robust frame-wise pixel length statistics for a single pendulum arm."""

    name: str
    count: int
    median_px: float
    mean_px: float
    std_px: float
    mad_sigma_px: float
    iqr_px: float
    min_px: float
    max_px: float
    cv_pct: float
    robust_cv_pct: float
    physical_length_m: float
    pixels_per_meter: float


@dataclass
class ScaleCalibrationResult:
    """Detailed output from arm-length-based scale calibration."""

    calibration: CalibrationData
    arm1_stats: ArmLengthStats
    arm2_stats: ArmLengthStats | None = None
    inter_arm_discrepancy_pct: float | None = None
    valid_frame_count: int = 0
    rejected_frame_count: int = 0
    warnings: list[str] = field(default_factory=list)


def validate_pixels_per_meter(
    pixels_per_meter: float,
    min_ppm: float = DEFAULT_MIN_PPM,
    max_ppm: float = DEFAULT_MAX_PPM,
) -> tuple[bool, list[str]]:
    """Validate that a pixels-per-meter scale factor is finite and physically plausible."""
    warnings: list[str] = []
    if not math.isfinite(pixels_per_meter) or pixels_per_meter <= 0.0:
        return False, [f"Invalid pixels_per_meter={pixels_per_meter}; must be finite and positive."]
    if pixels_per_meter < min_ppm:
        warnings.append(
            f"Scale {pixels_per_meter:.2f} px/m is very low (< {min_ppm:.1f} px/m); "
            "pendulum may occupy too few pixels for accurate angle estimation."
        )
        return False, warnings
    if pixels_per_meter > max_ppm:
        warnings.append(
            f"Scale {pixels_per_meter:.2f} px/m is unusually high (> {max_ppm:.1f} px/m); "
            "verify reference length units (meters, not cm or mm)."
        )
        return False, warnings
    if pixels_per_meter < 150.0:
        warnings.append(
            f"Low spatial resolution ({pixels_per_meter:.1f} px/m); "
            "move camera closer or use a higher resolution for sub-millimeter precision."
        )
    return True, warnings


def calibrate_manual_ruler(
    p1_px: tuple[float, float],
    p2_px: tuple[float, float],
    reference_length_m: float,
    pivot_px: tuple[float, float],
    image_size: tuple[int, int] = (1280, 720),
    camera_matrix: np.ndarray | None = None,
    dist_coeffs: np.ndarray | None = None,
    endpoint_uncertainty_px: float = 1.0,
    arm1_m: float | None = None,
    arm2_m: float | None = None,
    max_uncertainty_pct: float = 10.0,
    notes: str = "",
) -> CalibrationData:
    """Calibrate pixel-to-meter scale using two clicked endpoints of a ruler in the swing plane.

    Parameters
    ----------
    p1_px, p2_px:
        Image pixel coordinates ``(x, y)`` of the ruler endpoints (+Y downward).
    reference_length_m:
        Known physical distance between the endpoints in meters (e.g. ``0.10`` for 10 cm).
    pivot_px:
        Image pixel coordinates ``(x, y)`` of the stationary upper pivot P0.
    endpoint_uncertainty_px:
        Estimated 1-sigma manual clicking uncertainty per endpoint in pixels.
    """
    if not math.isfinite(reference_length_m) or reference_length_m <= 0.0:
        raise CalibrationError(
            f"reference_length_m must be finite and positive, got {reference_length_m}"
        )
    if not math.isfinite(endpoint_uncertainty_px) or endpoint_uncertainty_px < 0.0:
        raise CalibrationError(
            f"endpoint_uncertainty_px must be finite and non-negative, got {endpoint_uncertainty_px}"
        )

    for label, pt in (("p1_px", p1_px), ("p2_px", p2_px), ("pivot_px", pivot_px)):
        if len(pt) != 2 or not (math.isfinite(pt[0]) and math.isfinite(pt[1])):
            raise CalibrationError(f"{label} must be a pair of finite numbers, got {pt}")

    dx = float(p2_px[0]) - float(p1_px[0])
    dy = float(p2_px[1]) - float(p1_px[1])
    dist_px = math.hypot(dx, dy)
    if dist_px <= 1e-6:
        raise CalibrationError("Reference ruler endpoints are identical or too close to calibrate.")

    ppm = dist_px / float(reference_length_m)
    is_ppm_ok, warn_list = validate_pixels_per_meter(ppm)

    # Propagate independent 1-sigma endpoint clicking error in both endpoints.
    sigma_dist_px = math.sqrt(2.0) * float(endpoint_uncertainty_px)
    scale_uncertainty_pct = 100.0 * sigma_dist_px / dist_px

    if dist_px < 50.0:
        warn_list.append(
            f"Reference ruler spans only {dist_px:.1f} px; use a longer calibration span "
            "(ideally >= 20% of frame width) to reduce scale uncertainty."
        )
    if scale_uncertainty_pct > max_uncertainty_pct:
        warn_list.append(
            f"Estimated scale uncertainty ({scale_uncertainty_pct:.2f}%) exceeds "
            f"threshold ({max_uncertainty_pct:.2f}%)."
        )

    is_valid = bool(is_ppm_ok and scale_uncertainty_pct <= max_uncertainty_pct)
    combined_notes = notes.strip()
    if warn_list:
        joined = " | ".join(warn_list)
        combined_notes = f"{combined_notes} | {joined}" if combined_notes else joined

    return CalibrationData(
        pixels_per_meter=ppm,
        pivot_px=(float(pivot_px[0]), float(pivot_px[1])),
        homography=None,
        camera_matrix=None if camera_matrix is None else np.asarray(camera_matrix, dtype=np.float64).copy(),
        dist_coeffs=None if dist_coeffs is None else np.asarray(dist_coeffs, dtype=np.float64).copy(),
        reprojection_error_px=0.0,
        scale_uncertainty_pct=float(scale_uncertainty_pct),
        is_valid=is_valid,
        method="manual_ruler",
        image_size=(int(image_size[0]), int(image_size[1])),
        arm1_m=arm1_m,
        arm2_m=arm2_m,
        notes=combined_notes,
    )


def _compute_arm_stats(name: str, lengths_px: np.ndarray, physical_length_m: float) -> ArmLengthStats:
    arr = np.asarray(lengths_px, dtype=np.float64)
    arr = arr[np.isfinite(arr) & (arr > 0.0)]
    if arr.size == 0:
        raise CalibrationError(f"No valid positive pixel length samples for {name}.")

    median_px = float(np.median(arr))
    mean_px = float(np.mean(arr))
    std_px = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    mad = float(np.median(np.abs(arr - median_px)))
    mad_sigma_px = _MAD_TO_STD * mad
    q75, q25 = np.percentile(arr, [75, 25])
    iqr_px = float(q75 - q25)
    cv_pct = 100.0 * std_px / mean_px if mean_px > 0 else float("inf")
    robust_cv_pct = 100.0 * mad_sigma_px / median_px if median_px > 0 else float("inf")
    ppm = median_px / physical_length_m

    return ArmLengthStats(
        name=name,
        count=int(arr.size),
        median_px=median_px,
        mean_px=mean_px,
        std_px=std_px,
        mad_sigma_px=mad_sigma_px,
        iqr_px=iqr_px,
        min_px=float(np.min(arr)),
        max_px=float(np.max(arr)),
        cv_pct=cv_pct,
        robust_cv_pct=robust_cv_pct,
        physical_length_m=float(physical_length_m),
        pixels_per_meter=ppm,
    )


def calibrate_from_arm_lengths(
    observations: Sequence[FrameObservation],
    arm1_m: float,
    arm2_m: float | None = None,
    image_size: tuple[int, int] = (1280, 720),
    camera_matrix: np.ndarray | None = None,
    dist_coeffs: np.ndarray | None = None,
    pivot_px: tuple[float, float] | None = None,
    min_valid_frames: int = 5,
    max_cv_pct: float = 5.0,
    max_inter_arm_discrepancy_pct: float = 3.0,
    notes: str = "",
) -> ScaleCalibrationResult:
    """Calibrate physical scale from known pendulum arm lengths across observations.

    Uses the **median** pixel length across valid frames for outlier robustness
    and reports frame-to-frame arm-length variation (std, MAD, IQR, CV %) as an
    uncertainty and out-of-plane / perspective diagnostic.
    """
    if not math.isfinite(arm1_m) or arm1_m <= 0.0:
        raise CalibrationError(f"arm1_m must be finite and positive, got {arm1_m}")
    if arm2_m is not None and (not math.isfinite(arm2_m) or arm2_m <= 0.0):
        raise CalibrationError(f"arm2_m must be finite and positive, got {arm2_m}")
    if min_valid_frames < 1:
        raise CalibrationError(f"min_valid_frames must be >= 1, got {min_valid_frames}")

    d1_list: list[float] = []
    d2_list: list[float] = []
    p0_xs: list[float] = []
    p0_ys: list[float] = []
    rejected = 0

    for obs in observations:
        p0 = obs.get(MarkerID.P0)
        p1 = obs.get(MarkerID.P1)
        p2 = obs.get(MarkerID.P2)

        has_01 = p0.is_valid() and p1.is_valid()
        if not has_01:
            rejected += 1
            continue

        if not (
            math.isfinite(p0.x_px)
            and math.isfinite(p0.y_px)
            and math.isfinite(p1.x_px)
            and math.isfinite(p1.y_px)
        ):
            rejected += 1
            continue

        d1 = math.hypot(p1.x_px - p0.x_px, p1.y_px - p0.y_px)
        if d1 <= 1e-6:
            rejected += 1
            continue

        d1_list.append(d1)
        p0_xs.append(p0.x_px)
        p0_ys.append(p0.y_px)

        if arm2_m is not None and p2.is_valid() and math.isfinite(p2.x_px) and math.isfinite(p2.y_px):
            d2 = math.hypot(p2.x_px - p1.x_px, p2.y_px - p1.y_px)
            if d2 > 1e-6:
                d2_list.append(d2)

    if len(d1_list) < min_valid_frames:
        raise CalibrationError(
            f"Insufficient valid frames for arm-length calibration: "
            f"got {len(d1_list)}, need at least {min_valid_frames}."
        )

    arm1_stats = _compute_arm_stats("arm1", np.asarray(d1_list), arm1_m)
    warnings: list[str] = []

    arm2_stats: ArmLengthStats | None = None
    inter_arm_discrepancy_pct: float | None = None

    if arm2_m is not None:
        if len(d2_list) >= min_valid_frames:
            arm2_stats = _compute_arm_stats("arm2", np.asarray(d2_list), arm2_m)
            mean_ppm = 0.5 * (arm1_stats.pixels_per_meter + arm2_stats.pixels_per_meter)
            inter_arm_discrepancy_pct = (
                100.0 * abs(arm1_stats.pixels_per_meter - arm2_stats.pixels_per_meter) / mean_ppm
            )
            # Combine weighted by arm pixel length (longer arm yields higher relative SNR),
            # penalized softly by variance when available.
            w1 = arm1_stats.count * (arm1_stats.median_px ** 2)
            w2 = arm2_stats.count * (arm2_stats.median_px ** 2)
            ppm = (
                w1 * arm1_stats.pixels_per_meter + w2 * arm2_stats.pixels_per_meter
            ) / (w1 + w2)
        else:
            ppm = arm1_stats.pixels_per_meter
            warnings.append(
                f"Only {len(d2_list)} valid frames contained P2; calibrated scale from arm1 only."
            )
    else:
        ppm = arm1_stats.pixels_per_meter

    is_ppm_ok, ppm_warnings = validate_pixels_per_meter(ppm)
    warnings.extend(ppm_warnings)

    # Variation uncertainty combines worst robust/standard CV across measured arms
    # plus half of any inter-arm discrepancy (systematic component).
    cv_components = [max(arm1_stats.robust_cv_pct, arm1_stats.cv_pct)]
    if arm1_stats.cv_pct > max_cv_pct:
        warnings.append(
            f"Upper arm (arm1) pixel length variation is high (CV={arm1_stats.cv_pct:.2f}% > "
            f"{max_cv_pct:.2f}%); check for out-of-plane swing, perspective tilt, or tracking jitter."
        )
    if arm2_stats is not None:
        cv_components.append(max(arm2_stats.robust_cv_pct, arm2_stats.cv_pct))
        if arm2_stats.cv_pct > max_cv_pct:
            warnings.append(
                f"Lower arm (arm2) pixel length variation is high (CV={arm2_stats.cv_pct:.2f}% > "
                f"{max_cv_pct:.2f}%); check for out-of-plane swing, perspective tilt, or motion blur."
            )

    variation_pct = max(cv_components)
    if inter_arm_discrepancy_pct is not None:
        if inter_arm_discrepancy_pct > max_inter_arm_discrepancy_pct:
            warnings.append(
                f"arm1 ({arm1_stats.pixels_per_meter:.1f} px/m) and arm2 "
                f"({arm2_stats.pixels_per_meter:.1f} px/m) scales differ by "
                f"{inter_arm_discrepancy_pct:.2f}% (> {max_inter_arm_discrepancy_pct:.2f}%); "
                "re-measure physical pivot-to-joint lengths or apply 4-point homography."
            )
        scale_uncertainty_pct = math.hypot(variation_pct, 0.5 * inter_arm_discrepancy_pct)
    else:
        scale_uncertainty_pct = variation_pct

    resolved_pivot = (
        (float(pivot_px[0]), float(pivot_px[1]))
        if pivot_px is not None
        else (float(np.median(p0_xs)), float(np.median(p0_ys)))
    )

    is_valid = bool(
        is_ppm_ok
        and arm1_stats.cv_pct <= max_cv_pct
        and (arm2_stats is None or arm2_stats.cv_pct <= max_cv_pct)
        and (
            inter_arm_discrepancy_pct is None
            or inter_arm_discrepancy_pct <= max_inter_arm_discrepancy_pct
        )
    )

    combined_notes = notes.strip()
    if warnings:
        joined = " | ".join(warnings)
        combined_notes = f"{combined_notes} | {joined}" if combined_notes else joined

    calibration = CalibrationData(
        pixels_per_meter=float(ppm),
        pivot_px=resolved_pivot,
        homography=None,
        camera_matrix=None if camera_matrix is None else np.asarray(camera_matrix, dtype=np.float64).copy(),
        dist_coeffs=None if dist_coeffs is None else np.asarray(dist_coeffs, dtype=np.float64).copy(),
        reprojection_error_px=0.0,
        scale_uncertainty_pct=float(scale_uncertainty_pct),
        is_valid=is_valid,
        method="arm_lengths",
        image_size=(int(image_size[0]), int(image_size[1])),
        arm1_m=float(arm1_m),
        arm2_m=None if arm2_m is None else float(arm2_m),
        notes=combined_notes,
    )

    return ScaleCalibrationResult(
        calibration=calibration,
        arm1_stats=arm1_stats,
        arm2_stats=arm2_stats,
        inter_arm_discrepancy_pct=inter_arm_discrepancy_pct,
        valid_frame_count=len(d1_list),
        rejected_frame_count=rejected,
        warnings=warnings,
    )

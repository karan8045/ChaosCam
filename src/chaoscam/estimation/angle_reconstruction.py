"""Angle reconstruction from image-plane marker observations to physical angles.

Follows ChaosCam's immutable coordinate convention:
- Physical plane: ``+X`` right, ``+Y`` upward (meters).
- Image plane: ``+X`` right, ``+Y`` downward (pixels).
- Absolute angles ``theta1, theta2`` measured from downward vertical (``-Y``),
  positive toward ``+X``:
    ``theta1 = atan2(x1 - x0, -(y1 - y0))``
    ``theta2 = atan2(x2 - x1, -(y2 - y1))``
- Missing or invalid markers are preserved explicitly as ``SampleStatus.MISSING``
  with ``NaN`` angle values; they are never silently fabricated.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from chaoscam.contracts.diagnostics import CalibrationData
from chaoscam.contracts.observation import FrameObservation, MarkerDetection, MarkerID, SampleStatus
from chaoscam.contracts.physical_state import wrap_angle

_MIN_SEGMENT_LENGTH_M = 1e-12


@dataclass(frozen=True)
class FrameAngleSample:
    """Reconstructed physical angles and marker positions for a single frame."""

    frame_index: int
    timestamp: float
    theta1_wrapped: float
    theta2_wrapped: float
    status1: SampleStatus
    status2: SampleStatus
    status: SampleStatus
    xy0_m: tuple[float, float]
    xy1_m: tuple[float, float]
    xy2_m: tuple[float, float]
    arm1_m: float
    arm2_m: float
    confidence1: float
    confidence2: float


def _is_marker_usable(det: MarkerDetection) -> bool:
    return (
        det.is_valid()
        and math.isfinite(det.x_px)
        and math.isfinite(det.y_px)
        and math.isfinite(det.confidence)
    )


def _combine_status(s_a: SampleStatus, s_b: SampleStatus) -> SampleStatus:
    """Combine provenance statuses conservatively for a derived quantity."""
    if s_a == SampleStatus.MISSING or s_b == SampleStatus.MISSING:
        return SampleStatus.MISSING
    if s_a == SampleStatus.INTERPOLATED or s_b == SampleStatus.INTERPOLATED:
        return SampleStatus.INTERPOLATED
    if s_a == SampleStatus.ESTIMATED or s_b == SampleStatus.ESTIMATED:
        return SampleStatus.ESTIMATED
    if s_a == SampleStatus.SYNTHETIC and s_b == SampleStatus.SYNTHETIC:
        return SampleStatus.SYNTHETIC
    if s_a == SampleStatus.SYNTHETIC or s_b == SampleStatus.SYNTHETIC:
        return SampleStatus.ESTIMATED
    return SampleStatus.MEASURED


def _pixel_point_to_meters(
    x_px: float, y_px: float, calibration: CalibrationData
) -> tuple[float, float]:
    xm, ym = calibration.pixel_to_meters(x_px, y_px)
    return float(xm), float(ym)


def _angle_from_physical_delta(dx: float, dy: float) -> tuple[float, float] | None:
    """Return ``(theta_wrapped, segment_length_m)`` for physical delta ``(dx, dy)`` (+Y up)."""
    length = math.hypot(dx, dy)
    if not math.isfinite(length) or length < _MIN_SEGMENT_LENGTH_M:
        return None
    theta = float(wrap_angle(math.atan2(dx, -dy)))
    return theta, length


def reconstruct_frame_angles(
    observation: FrameObservation,
    calibration: CalibrationData,
    *,
    use_calibration_pivot_if_p0_missing: bool = False,
) -> FrameAngleSample:
    """Reconstruct wrapped ``theta1, theta2`` for one :class:`FrameObservation`.

    Args:
        observation: Marker detections for one frame.
        calibration: Spatial calibration mapping image pixels to physical meters (+Y up).
        use_calibration_pivot_if_p0_missing: When ``False`` (default), a missing
            ``P0`` marker marks ``theta1`` as ``SampleStatus.MISSING``. When ``True``,
            the static calibrated pivot ``calibration.pivot_px`` is used as an
            ``ESTIMATED`` fallback.
    """
    if not calibration.is_valid:
        raise ValueError("CalibrationData is marked invalid (is_valid=False)")
    if not math.isfinite(calibration.pixels_per_meter) or calibration.pixels_per_meter <= 0.0:
        raise ValueError(
            f"calibration.pixels_per_meter must be finite and positive, "
            f"got {calibration.pixels_per_meter}"
        )

    p0 = observation.get(MarkerID.P0)
    p1 = observation.get(MarkerID.P1)
    p2 = observation.get(MarkerID.P2)

    p0_valid = _is_marker_usable(p0)
    p1_valid = _is_marker_usable(p1)
    p2_valid = _is_marker_usable(p2)

    nan = float("nan")
    xy0 = (nan, nan)
    xy1 = (nan, nan)
    xy2 = (nan, nan)
    s0 = SampleStatus.MISSING
    s1 = SampleStatus.MISSING
    s2 = SampleStatus.MISSING
    c0 = 0.0
    c1 = 0.0
    c2 = 0.0

    if p0_valid:
        xy0 = _pixel_point_to_meters(p0.x_px, p0.y_px, calibration)
        if math.isfinite(xy0[0]) and math.isfinite(xy0[1]):
            s0 = p0.status
            c0 = float(p0.confidence)
        else:
            xy0 = (nan, nan)
    elif use_calibration_pivot_if_p0_missing:
        xy0 = _pixel_point_to_meters(
            calibration.pivot_px[0], calibration.pivot_px[1], calibration
        )
        if math.isfinite(xy0[0]) and math.isfinite(xy0[1]):
            s0 = SampleStatus.ESTIMATED
            c0 = 1.0
        else:
            xy0 = (nan, nan)

    if p1_valid:
        xy1 = _pixel_point_to_meters(p1.x_px, p1.y_px, calibration)
        if math.isfinite(xy1[0]) and math.isfinite(xy1[1]):
            s1 = p1.status
            c1 = float(p1.confidence)
        else:
            xy1 = (nan, nan)

    if p2_valid:
        xy2 = _pixel_point_to_meters(p2.x_px, p2.y_px, calibration)
        if math.isfinite(xy2[0]) and math.isfinite(xy2[1]):
            s2 = p2.status
            c2 = float(p2.confidence)
        else:
            xy2 = (nan, nan)

    # Link 1: P0 -> P1
    theta1 = nan
    arm1_m = nan
    status1 = SampleStatus.MISSING
    conf1 = 0.0
    if s0 != SampleStatus.MISSING and s1 != SampleStatus.MISSING:
        res1 = _angle_from_physical_delta(xy1[0] - xy0[0], xy1[1] - xy0[1])
        if res1 is not None:
            theta1, arm1_m = res1
            status1 = _combine_status(s0, s1)
            conf1 = min(c0, c1)

    # Link 2: P1 -> P2
    theta2 = nan
    arm2_m = nan
    status2 = SampleStatus.MISSING
    conf2 = 0.0
    if s1 != SampleStatus.MISSING and s2 != SampleStatus.MISSING:
        res2 = _angle_from_physical_delta(xy2[0] - xy1[0], xy2[1] - xy1[1])
        if res2 is not None:
            theta2, arm2_m = res2
            status2 = _combine_status(s1, s2)
            conf2 = min(c1, c2)

    overall_status = _combine_status(status1, status2)

    return FrameAngleSample(
        frame_index=int(observation.frame_index),
        timestamp=float(observation.timestamp),
        theta1_wrapped=theta1,
        theta2_wrapped=theta2,
        status1=status1,
        status2=status2,
        status=overall_status,
        xy0_m=xy0,
        xy1_m=xy1,
        xy2_m=xy2,
        arm1_m=arm1_m,
        arm2_m=arm2_m,
        confidence1=conf1,
        confidence2=conf2,
    )


def unwrap_angles_preserving_missing(angles: np.ndarray) -> np.ndarray:
    """Unwrap finite angle samples in radians while preserving ``NaN`` entries.

    Only finite indices are passed to :func:`numpy.unwrap`; missing indices
    remain ``NaN`` so no missing value is ever fabricated or interpolated.
    """
    arr = np.asarray(angles, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"angles must be 1D, got shape {arr.shape}")
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(arr)
    if np.any(valid):
        out[valid] = np.unwrap(arr[valid])
    return out


def observations_to_angles(
    observations: Sequence[FrameObservation],
    calibration: CalibrationData,
    *,
    use_calibration_pivot_if_p0_missing: bool = False,
) -> dict[str, Any]:
    """Convert a sequence of :class:`FrameObservation` into wrapped and unwrapped angles.

    Missing markers are preserved explicitly as ``SampleStatus.MISSING`` with
    ``NaN`` entries in angle, position, and arm-length arrays.

    Returns:
        Dictionary containing:
        - ``timestamps``: ``(N,)`` float64 timestamps (s)
        - ``frame_indices``: ``(N,)`` int64 frame indices
        - ``theta1_wrapped``, ``theta2_wrapped``: ``(N,)`` float64 radians in ``(-pi, pi]``
        - ``theta1_unwrapped``, ``theta2_unwrapped``: ``(N,)`` float64 continuous radians
        - ``status1``, ``status2``, ``status``: ``list[SampleStatus]`` of length ``N``
        - ``missing_mask1``, ``missing_mask2``, ``missing_mask``: ``(N,)`` bool arrays
        - ``xy0_m``, ``xy1_m``, ``xy2_m``: ``(N, 2)`` physical coordinates (m, +Y up)
        - ``arm1_m``, ``arm2_m``: ``(N,)`` reconstructed link lengths (m)
        - ``confidence1``, ``confidence2``: ``(N,)`` float64 confidence scores
        - ``valid_count``, ``missing_count``: int counts for full ``(theta1, theta2)`` pairs
    """
    n = len(observations)
    timestamps = np.empty(n, dtype=np.float64)
    frame_indices = np.empty(n, dtype=np.int64)
    theta1_wrapped = np.full(n, np.nan, dtype=np.float64)
    theta2_wrapped = np.full(n, np.nan, dtype=np.float64)
    xy0_m = np.full((n, 2), np.nan, dtype=np.float64)
    xy1_m = np.full((n, 2), np.nan, dtype=np.float64)
    xy2_m = np.full((n, 2), np.nan, dtype=np.float64)
    arm1_m = np.full(n, np.nan, dtype=np.float64)
    arm2_m = np.full(n, np.nan, dtype=np.float64)
    conf1 = np.zeros(n, dtype=np.float64)
    conf2 = np.zeros(n, dtype=np.float64)
    status1: list[SampleStatus] = []
    status2: list[SampleStatus] = []
    status: list[SampleStatus] = []

    for i, obs in enumerate(observations):
        sample = reconstruct_frame_angles(
            obs,
            calibration,
            use_calibration_pivot_if_p0_missing=use_calibration_pivot_if_p0_missing,
        )
        timestamps[i] = sample.timestamp
        frame_indices[i] = sample.frame_index
        theta1_wrapped[i] = sample.theta1_wrapped
        theta2_wrapped[i] = sample.theta2_wrapped
        xy0_m[i] = sample.xy0_m
        xy1_m[i] = sample.xy1_m
        xy2_m[i] = sample.xy2_m
        arm1_m[i] = sample.arm1_m
        arm2_m[i] = sample.arm2_m
        conf1[i] = sample.confidence1
        conf2[i] = sample.confidence2
        status1.append(sample.status1)
        status2.append(sample.status2)
        status.append(sample.status)

    theta1_unwrapped = unwrap_angles_preserving_missing(theta1_wrapped)
    theta2_unwrapped = unwrap_angles_preserving_missing(theta2_wrapped)

    missing_mask1 = np.array([s == SampleStatus.MISSING for s in status1], dtype=bool)
    missing_mask2 = np.array([s == SampleStatus.MISSING for s in status2], dtype=bool)
    missing_mask = np.array([s == SampleStatus.MISSING for s in status], dtype=bool)

    valid_count = int(np.sum(~missing_mask))
    missing_count = int(np.sum(missing_mask))

    return {
        "timestamps": timestamps,
        "frame_indices": frame_indices,
        "theta1_wrapped": theta1_wrapped,
        "theta2_wrapped": theta2_wrapped,
        "theta1_unwrapped": theta1_unwrapped,
        "theta2_unwrapped": theta2_unwrapped,
        "status1": status1,
        "status2": status2,
        "status": status,
        "missing_mask1": missing_mask1,
        "missing_mask2": missing_mask2,
        "missing_mask": missing_mask,
        "xy0_m": xy0_m,
        "xy1_m": xy1_m,
        "xy2_m": xy2_m,
        "arm1_m": arm1_m,
        "arm2_m": arm2_m,
        "confidence1": conf1,
        "confidence2": conf2,
        "valid_count": valid_count,
        "missing_count": missing_count,
    }

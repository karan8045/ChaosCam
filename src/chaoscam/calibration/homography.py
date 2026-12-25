"""4-point planar perspective homography and out-of-plane / camera-shift diagnostics.

Maps image pixels (+X right, +Y downward) onto the physical vertical pendulum
plane in meters (+X right, +Y upward) with origin at the upper pivot P0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import cv2
import numpy as np

from chaoscam.calibration.physical_scale import validate_pixels_per_meter
from chaoscam.contracts.diagnostics import CalibrationData
from chaoscam.contracts.observation import FrameObservation, MarkerID
from chaoscam.core.exceptions import CalibrationError


@dataclass
class HomographyCalibrationResult:
    """Output and diagnostics from planar homography calibration."""

    calibration: CalibrationData
    homography: np.ndarray
    reprojection_error_px: float
    per_point_errors_px: np.ndarray
    max_point_error_px: float
    condition_number: float
    aspect_distortion_ratio: float
    tilt_angle_estimate_deg: float
    warnings: list[str] = field(default_factory=list)


def apply_homography(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography matrix to an ``(N, 2)`` array of points."""
    H = np.asarray(homography, dtype=np.float64)
    pts = np.asarray(points, dtype=np.float64)
    if H.shape != (3, 3):
        raise CalibrationError(f"Homography must have shape (3, 3), got {H.shape}")
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise CalibrationError(f"Points must have shape (N, 2), got {pts.shape}")

    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    homog = np.hstack([pts, ones]) @ H.T
    w = homog[:, 2]
    if np.any(np.abs(w) < 1e-12):
        raise CalibrationError("Homography maps at least one point to infinity (w ≈ 0).")
    return homog[:, :2] / w[:, None]


def reprojection_error_px(
    homography: np.ndarray,
    image_points_px: np.ndarray,
    world_points_m: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Compute RMS and per-point reprojection errors in image pixels.

    Projects physical world coordinates back into the image plane via ``inv(H)``
    and compares with the observed image pixel locations.
    """
    H = np.asarray(homography, dtype=np.float64)
    img_pts = np.asarray(image_points_px, dtype=np.float64)
    wld_pts = np.asarray(world_points_m, dtype=np.float64)
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError as exc:
        raise CalibrationError("Homography matrix is singular and cannot be inverted.") from exc

    reproj_px = apply_homography(H_inv, wld_pts)
    errors = np.linalg.norm(reproj_px - img_pts, axis=1)
    rms = float(np.sqrt(np.mean(errors ** 2)))
    return rms, errors


def _validate_non_collinear(points: np.ndarray, name: str, min_area: float = 1e-6) -> None:
    """Ensure a point set is not degenerate / collinear."""
    centered = points - np.mean(points, axis=0)
    _, singular_values, _ = np.linalg.svd(centered, full_matrices=False)
    if singular_values.size < 2 or singular_values[0] <= 1e-12:
        raise CalibrationError(f"{name} points are collinear or coincident.")
    # Check effective spread ratio and minimum triangle area spanned by hull extremes.
    if singular_values[1] / singular_values[0] < 1e-3:
        raise CalibrationError(f"{name} points are nearly collinear (rank-deficient configuration).")
    hull = cv2.convexHull(points.astype(np.float32))
    area = float(cv2.contourArea(hull))
    if area < min_area:
        raise CalibrationError(f"{name} points span too little area ({area:.3e}) for homography.")


def _local_jacobian_world_to_pixel(H_inv: np.ndarray, world_pt: tuple[float, float]) -> np.ndarray:
    """Compute exact 2x2 Jacobian d(x_px, y_px)/d(x_m, y_m) at ``world_pt``."""
    x, y = float(world_pt[0]), float(world_pt[1])
    h = H_inv
    u = h[0, 0] * x + h[0, 1] * y + h[0, 2]
    v = h[1, 0] * x + h[1, 1] * y + h[1, 2]
    w = h[2, 0] * x + h[2, 1] * y + h[2, 2]
    if abs(w) < 1e-12:
        raise CalibrationError("World origin lies on the vanishing line of the inverse homography.")
    du_dx, du_dy = h[0, 0], h[0, 1]
    dv_dx, dv_dy = h[1, 0], h[1, 1]
    dw_dx, dw_dy = h[2, 0], h[2, 1]
    inv_w2 = 1.0 / (w * w)
    return np.array(
        [
            [(du_dx * w - u * dw_dx) * inv_w2, (du_dy * w - u * dw_dy) * inv_w2],
            [(dv_dx * w - v * dw_dx) * inv_w2, (dv_dy * w - v * dw_dy) * inv_w2],
        ],
        dtype=np.float64,
    )


def _dlt_homography_float64(img_pts: np.ndarray, wld_pts: np.ndarray) -> np.ndarray:
    """Exact Hartley-normalized float64 DLT homography solver for N >= 4 points."""

    def _normalize(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.mean(pts, axis=0)
        shifted = pts - mean
        mean_dist = float(np.mean(np.linalg.norm(shifted, axis=1)))
        scale = math.sqrt(2.0) / max(mean_dist, 1e-12)
        T = np.array(
            [
                [scale, 0.0, -scale * mean[0]],
                [0.0, scale, -scale * mean[1]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        ones = np.ones((pts.shape[0], 1), dtype=np.float64)
        norm_pts = (np.hstack([pts, ones]) @ T.T)[:, :2]
        return norm_pts, T

    p_img, T_img = _normalize(img_pts)
    p_wld, T_wld = _normalize(wld_pts)

    n = p_img.shape[0]
    A = np.zeros((2 * n, 9), dtype=np.float64)
    for i in range(n):
        x, y = p_img[i, 0], p_img[i, 1]
        u, v = p_wld[i, 0], p_wld[i, 1]
        A[2 * i] = [-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u]
        A[2 * i + 1] = [0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v]

    _, _, Vt = np.linalg.svd(A)
    H_norm = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(T_wld) @ H_norm @ T_img
    return H


def compute_planar_homography(
    image_points_px: np.ndarray | Sequence[Sequence[float]],
    world_points_m: np.ndarray | Sequence[Sequence[float]],
    pivot_px: tuple[float, float] | None = None,
    image_size: tuple[int, int] = (1280, 720),
    camera_matrix: np.ndarray | None = None,
    dist_coeffs: np.ndarray | None = None,
    arm1_m: float | None = None,
    arm2_m: float | None = None,
    max_reproj_error_px: float = 2.0,
    use_ransac: bool = False,
    ransac_threshold_px: float = 3.0,
    notes: str = "",
) -> HomographyCalibrationResult:
    """Estimate a planar homography mapping image pixels (+Y down) to meters (+Y up).

    Parameters
    ----------
    image_points_px:
        ``(N, 2)`` array (``N >= 4``) of observed image pixel coordinates.
    world_points_m:
        ``(N, 2)`` array of corresponding physical vertical-plane coordinates in meters
        (+X right, +Y upward) relative to the pivot origin ``(0, 0)``.
    pivot_px:
        Optional explicit pivot pixel coordinate. When omitted, world ``(0, 0)`` is
        projected through ``inv(H)``.
    use_ransac:
        Enable RANSAC outlier rejection when ``N > 4``.
    """
    img_pts = np.asarray(image_points_px, dtype=np.float64)
    wld_pts = np.asarray(world_points_m, dtype=np.float64)

    if img_pts.ndim != 2 or img_pts.shape[1] != 2:
        raise CalibrationError(f"image_points_px must have shape (N, 2), got {img_pts.shape}")
    if wld_pts.ndim != 2 or wld_pts.shape[1] != 2:
        raise CalibrationError(f"world_points_m must have shape (N, 2), got {wld_pts.shape}")
    if img_pts.shape[0] != wld_pts.shape[0]:
        raise CalibrationError(
            f"Point count mismatch: {img_pts.shape[0]} image points vs {wld_pts.shape[0]} world points."
        )
    if img_pts.shape[0] < 4:
        raise CalibrationError(f"At least 4 point correspondences are required, got {img_pts.shape[0]}.")
    if not (np.all(np.isfinite(img_pts)) and np.all(np.isfinite(wld_pts))):
        raise CalibrationError("Homography correspondences contain NaN or infinite values.")

    _validate_non_collinear(img_pts, "image_points_px", min_area=1.0)
    _validate_non_collinear(wld_pts, "world_points_m", min_area=1e-6)

    if img_pts.shape[0] == 4 and not use_ransac:
        H = _dlt_homography_float64(img_pts, wld_pts)
    else:
        method = cv2.RANSAC if (use_ransac and img_pts.shape[0] > 4) else 0
        H, _mask = cv2.findHomography(
            img_pts, wld_pts, method=method, ransacReprojThreshold=ransac_threshold_px
        )
    if H is None or not np.all(np.isfinite(H)):
        raise CalibrationError("Failed to solve a valid planar homography.")

    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]

    H = np.asarray(H, dtype=np.float64)
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError as exc:
        raise CalibrationError("Estimated homography is singular.") from exc

    rms_err, pt_errors = reprojection_error_px(H, img_pts, wld_pts)
    max_err = float(np.max(pt_errors))
    cond_num = float(np.linalg.cond(H))

    # Evaluate local scale and perspective distortion at the world centroid (and origin).
    centroid_m = tuple(float(v) for v in np.mean(wld_pts, axis=0))
    jac = _local_jacobian_world_to_pixel(H_inv, centroid_m)
    sv = np.linalg.svd(jac, compute_uv=False)
    if sv[-1] <= 1e-9:
        raise CalibrationError("Degenerate homography scale at calibration plane centroid.")

    ppm = float(math.sqrt(sv[0] * sv[1]))
    aspect_ratio = float(sv[0] / sv[1])
    # For a foreshortened tilted plane cos(tilt) ≈ sigma_min / sigma_max.
    tilt_deg = float(math.degrees(math.acos(min(1.0, max(0.0, sv[1] / sv[0])))))

    # Check handedness: physical +Y up and image +Y down means det(J) should be negative
    # (reflection across X axis) for a standard front-facing view.
    warnings: list[str] = []
    det_jac = float(np.linalg.det(jac))
    if det_jac > 0.0:
        warnings.append(
            "Homography Jacobian has positive determinant — check that world points use "
            "+X right / +Y upward and are not mirrored or ordered inconsistently."
        )

    is_ppm_ok, ppm_warnings = validate_pixels_per_meter(ppm)
    warnings.extend(ppm_warnings)

    if rms_err > max_reproj_error_px:
        warnings.append(
            f"Reprojection RMS error ({rms_err:.2f} px) exceeds threshold ({max_reproj_error_px:.2f} px); "
            "points may be inaccurate, non-coplanar, or affected by lens distortion."
        )
    if cond_num > 1e7:
        warnings.append(
            f"Homography matrix is poorly conditioned (cond={cond_num:.2e}); "
            "spread target points across a wider area of the swing plane."
        )
    if aspect_ratio > 1.5:
        warnings.append(
            f"Significant perspective foreshortening detected (aspect ratio {aspect_ratio:.2f}, "
            f"apparent tilt ≈ {tilt_deg:.1f}°); homography corrects the plane, but placing the "
            "camera more square to the pendulum improves tracking accuracy."
        )

    if pivot_px is not None:
        resolved_pivot = (float(pivot_px[0]), float(pivot_px[1]))
    else:
        origin_px = apply_homography(H_inv, np.array([[0.0, 0.0]], dtype=np.float64))[0]
        resolved_pivot = (float(origin_px[0]), float(origin_px[1]))

    # Express approximate scale uncertainty from reprojection error relative to target span.
    span_px = float(np.max(np.linalg.norm(img_pts - np.mean(img_pts, axis=0), axis=1)))
    scale_unc_pct = 100.0 * rms_err / max(span_px, 1.0)

    is_valid = bool(is_ppm_ok and rms_err <= max_reproj_error_px and det_jac < 0.0 and cond_num < 1e9)
    combined_notes = notes.strip()
    if warnings:
        joined = " | ".join(warnings)
        combined_notes = f"{combined_notes} | {joined}" if combined_notes else joined

    method_name = "homography_4pt" if img_pts.shape[0] == 4 else f"homography_{img_pts.shape[0]}pt"
    calibration = CalibrationData(
        pixels_per_meter=ppm,
        pivot_px=resolved_pivot,
        homography=H,
        camera_matrix=None if camera_matrix is None else np.asarray(camera_matrix, dtype=np.float64).copy(),
        dist_coeffs=None if dist_coeffs is None else np.asarray(dist_coeffs, dtype=np.float64).copy(),
        reprojection_error_px=rms_err,
        scale_uncertainty_pct=float(scale_unc_pct),
        is_valid=is_valid,
        method=method_name,
        image_size=(int(image_size[0]), int(image_size[1])),
        arm1_m=arm1_m,
        arm2_m=arm2_m,
        notes=combined_notes,
    )

    return HomographyCalibrationResult(
        calibration=calibration,
        homography=H,
        reprojection_error_px=rms_err,
        per_point_errors_px=pt_errors,
        max_point_error_px=max_err,
        condition_number=cond_num,
        aspect_distortion_ratio=aspect_ratio,
        tilt_angle_estimate_deg=tilt_deg,
        warnings=warnings,
    )


def check_out_of_plane_motion(
    observations: Sequence[FrameObservation],
    calibration: CalibrationData,
    arm1_m: float,
    arm2_m: float | None = None,
    tolerance_pct: float = 4.0,
    min_outlier_fraction: float = 0.05,
) -> dict[str, Any]:
    """Detect apparent arm-length foreshortening caused by out-of-plane swing or tilt.

    Projects tracked pixel positions into physical meters using ``calibration``
    and compares instantaneous link lengths against known rigid-arm lengths.
    """
    if not math.isfinite(arm1_m) or arm1_m <= 0.0:
        raise CalibrationError(f"arm1_m must be finite and positive, got {arm1_m}")
    if arm2_m is not None and (not math.isfinite(arm2_m) or arm2_m <= 0.0):
        raise CalibrationError(f"arm2_m must be finite and positive, got {arm2_m}")

    l1_obs: list[float] = []
    l2_obs: list[float] = []
    outlier_frames: list[int] = []

    for obs in observations:
        p0 = obs.get(MarkerID.P0)
        p1 = obs.get(MarkerID.P1)
        p2 = obs.get(MarkerID.P2)
        if not (p0.is_valid() and p1.is_valid()):
            continue

        x0, y0 = calibration.pixel_to_meters(p0.x_px, p0.y_px)
        x1, y1 = calibration.pixel_to_meters(p1.x_px, p1.y_px)
        len1 = float(math.hypot(float(x1) - float(x0), float(y1) - float(y0)))
        if not math.isfinite(len1):
            continue
        l1_obs.append(len1)

        frame_bad = abs(len1 - arm1_m) / arm1_m * 100.0 > tolerance_pct

        if arm2_m is not None and p2.is_valid():
            x2, y2 = calibration.pixel_to_meters(p2.x_px, p2.y_px)
            len2 = float(math.hypot(float(x2) - float(x1), float(y2) - float(y1)))
            if math.isfinite(len2):
                l2_obs.append(len2)
                if abs(len2 - arm2_m) / arm2_m * 100.0 > tolerance_pct:
                    frame_bad = True

        if frame_bad:
            outlier_frames.append(obs.frame_index)

    warnings: list[str] = []
    if not l1_obs:
        return {
            "has_warning": False,
            "warnings": ["No valid P0-P1 observations available for out-of-plane check."],
            "num_frames_checked": 0,
            "arm1_median_m": None,
            "arm1_error_pct": None,
            "arm1_std_pct": None,
            "arm2_median_m": None,
            "arm2_error_pct": None,
            "arm2_std_pct": None,
            "outlier_fraction": 0.0,
            "out_of_plane_frame_indices": [],
            "estimated_max_angle_deg": 0.0,
        }

    arr1 = np.asarray(l1_obs, dtype=np.float64)
    med1 = float(np.median(arr1))
    err1_pct = 100.0 * abs(med1 - arm1_m) / arm1_m
    std1_pct = 100.0 * float(np.std(arr1)) / arm1_m
    foreshort1 = max(0.0, 1.0 - float(np.min(arr1)) / arm1_m)
    min_ratio = float(np.clip(np.min(arr1) / arm1_m, 0.0, 1.0))

    med2: float | None = None
    err2_pct: float | None = None
    std2_pct: float | None = None
    foreshort2 = 0.0

    if arm2_m is not None and l2_obs:
        arr2 = np.asarray(l2_obs, dtype=np.float64)
        med2 = float(np.median(arr2))
        err2_pct = 100.0 * abs(med2 - arm2_m) / arm2_m
        std2_pct = 100.0 * float(np.std(arr2)) / arm2_m
        foreshort2 = max(0.0, 1.0 - float(np.min(arr2)) / arm2_m)
        min_ratio = min(min_ratio, float(np.clip(np.min(arr2) / arm2_m, 0.0, 1.0)))

    est_max_angle_deg = float(math.degrees(math.acos(min_ratio)))
    outlier_fraction = len(outlier_frames) / len(l1_obs)

    if err1_pct > tolerance_pct:
        warnings.append(
            f"Upper arm median length {med1:.4f} m deviates from nominal {arm1_m:.4f} m "
            f"by {err1_pct:.2f}% (> {tolerance_pct:.2f}%): possible scale bias or camera drift."
        )
    if std1_pct > tolerance_pct * 0.75:
        warnings.append(
            f"Upper arm apparent length varies strongly (std={std1_pct:.2f}%): "
            "possible out-of-plane swing or uncalibrated perspective tilt."
        )
    if err2_pct is not None and med2 is not None and arm2_m is not None and err2_pct > tolerance_pct:
        warnings.append(
            f"Lower arm median length {med2:.4f} m deviates from nominal {arm2_m:.4f} m "
            f"by {err2_pct:.2f}% (> {tolerance_pct:.2f}%): possible scale bias or out-of-plane motion."
        )
    if std2_pct is not None and std2_pct > tolerance_pct * 0.75:
        warnings.append(
            f"Lower arm apparent length varies strongly (std={std2_pct:.2f}%): "
            "possible out-of-plane wobble or motion blur."
        )
    if outlier_fraction >= min_outlier_fraction and max(foreshort1, foreshort2) > tolerance_pct / 100.0:
        warnings.append(
            f"{len(outlier_frames)}/{len(l1_obs)} frames ({100*outlier_fraction:.1f}%) show "
            f"apparent arm-length mismatch > {tolerance_pct:.1f}% "
            f"(implied out-of-plane angle up to ≈ {est_max_angle_deg:.1f}°)."
        )

    return {
        "has_warning": bool(warnings),
        "warnings": warnings,
        "num_frames_checked": len(l1_obs),
        "arm1_median_m": med1,
        "arm1_error_pct": err1_pct,
        "arm1_std_pct": std1_pct,
        "arm2_median_m": med2,
        "arm2_error_pct": err2_pct,
        "arm2_std_pct": std2_pct,
        "outlier_fraction": float(outlier_fraction),
        "out_of_plane_frame_indices": outlier_frames,
        "estimated_max_angle_deg": est_max_angle_deg,
    }


def check_camera_shift(
    observations: Sequence[FrameObservation],
    reference_pivot_px: tuple[float, float],
    drift_threshold_px: float = 3.0,
) -> dict[str, Any]:
    """Check whether the stationary pivot P0 drifted in pixel space (camera bump/shift)."""
    ref_x, ref_y = float(reference_pivot_px[0]), float(reference_pivot_px[1])
    displacements: list[float] = []
    frame_indices: list[int] = []

    for obs in observations:
        p0 = obs.get(MarkerID.P0)
        if not p0.is_valid() or not (math.isfinite(p0.x_px) and math.isfinite(p0.y_px)):
            continue
        disp = math.hypot(p0.x_px - ref_x, p0.y_px - ref_y)
        displacements.append(disp)
        frame_indices.append(obs.frame_index)

    if not displacements:
        return {
            "has_warning": False,
            "warnings": [],
            "num_frames_checked": 0,
            "mean_drift_px": 0.0,
            "max_drift_px": 0.0,
            "shifted_frame_indices": [],
        }

    arr = np.asarray(displacements, dtype=np.float64)
    shifted = [idx for idx, d in zip(frame_indices, displacements) if d > drift_threshold_px]
    max_drift = float(np.max(arr))
    mean_drift = float(np.mean(arr))
    warnings: list[str] = []
    if max_drift > drift_threshold_px:
        warnings.append(
            f"Stationary pivot P0 shifted up to {max_drift:.2f} px (mean {mean_drift:.2f} px, "
            f"threshold {drift_threshold_px:.2f} px); camera may have moved or tripod vibrated."
        )

    return {
        "has_warning": bool(warnings),
        "warnings": warnings,
        "num_frames_checked": len(displacements),
        "mean_drift_px": mean_drift,
        "max_drift_px": max_drift,
        "shifted_frame_indices": shifted,
    }

"""Spatial and camera calibration utilities for ChaosCam.

All physical coordinates use SI meters with +X right and +Y upward relative
to the stationary upper pivot P0. Image pixel coordinates use +X right and
+Y downward.
"""

from chaoscam.calibration.calibration_wizard import (
    CalibrationMethod,
    CalibrationReport,
    CalibrationWizard,
)
from chaoscam.calibration.camera_calibration import (
    CameraCalibrationResult,
    calibrate_camera_charuco,
    calibrate_camera_checkerboard,
    detect_charuco_corners,
    detect_checkerboard_corners,
    has_charuco_support,
    undistort_image,
    undistort_points,
)
from chaoscam.calibration.homography import (
    HomographyCalibrationResult,
    apply_homography,
    check_camera_shift,
    check_out_of_plane_motion,
    compute_planar_homography,
    reprojection_error_px,
)
from chaoscam.calibration.physical_scale import (
    ArmLengthStats,
    ScaleCalibrationResult,
    calibrate_from_arm_lengths,
    calibrate_manual_ruler,
    validate_pixels_per_meter,
)

__all__ = [
    "ArmLengthStats",
    "CalibrationMethod",
    "CalibrationReport",
    "CalibrationWizard",
    "CameraCalibrationResult",
    "HomographyCalibrationResult",
    "ScaleCalibrationResult",
    "apply_homography",
    "calibrate_camera_charuco",
    "calibrate_camera_checkerboard",
    "calibrate_from_arm_lengths",
    "calibrate_manual_ruler",
    "check_camera_shift",
    "check_out_of_plane_motion",
    "compute_planar_homography",
    "detect_charuco_corners",
    "detect_checkerboard_corners",
    "has_charuco_support",
    "reprojection_error_px",
    "undistort_image",
    "undistort_points",
    "validate_pixels_per_meter",
]

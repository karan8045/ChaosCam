"""High-level CalibrationWizard service unifying all ChaosCam calibration workflows."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from chaoscam.calibration.camera_calibration import (
    CameraCalibrationResult,
    calibrate_camera_charuco,
    calibrate_camera_checkerboard,
    undistort_points,
)
from chaoscam.calibration.homography import (
    HomographyCalibrationResult,
    check_camera_shift,
    check_out_of_plane_motion,
    compute_planar_homography,
)
from chaoscam.calibration.physical_scale import (
    ScaleCalibrationResult,
    calibrate_from_arm_lengths,
    calibrate_manual_ruler,
    validate_pixels_per_meter,
)
from chaoscam.contracts.diagnostics import CalibrationData
from chaoscam.contracts.observation import FrameObservation
from chaoscam.core.exceptions import CalibrationError

CALIBRATION_SCHEMA_VERSION = "1.0"


class CalibrationMethod(str, Enum):
    """Supported calibration workflows."""

    MANUAL_RULER = "manual_ruler"
    ARM_LENGTHS = "arm_lengths"
    HOMOGRAPHY_4PT = "homography_4pt"
    CHECKERBOARD_INTRINSICS = "checkerboard_intrinsics"
    CHARUCO_INTRINSICS = "charuco_intrinsics"


@dataclass
class CalibrationReport:
    """Validation report produced by ``CalibrationWizard.validate``."""

    is_valid: bool
    method: str
    pixels_per_meter: float
    reprojection_error_px: float
    scale_uncertainty_pct: float
    arm_length_error_pct: float | None = None
    out_of_plane_warning: bool = False
    camera_shift_warning: bool = False
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "method": self.method,
            "pixels_per_meter": self.pixels_per_meter,
            "reprojection_error_px": self.reprojection_error_px,
            "scale_uncertainty_pct": self.scale_uncertainty_pct,
            "arm_length_error_pct": self.arm_length_error_pct,
            "out_of_plane_warning": self.out_of_plane_warning,
            "camera_shift_warning": self.camera_shift_warning,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
        }


class CalibrationWizard:
    """Stateful helper orchestrating intrinsic and planar spatial calibration."""

    def __init__(self, image_size: tuple[int, int] = (1280, 720)) -> None:
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.intrinsics: CameraCalibrationResult | None = None
        self.current_calibration: CalibrationData | None = None

    def set_intrinsics(self, result: CameraCalibrationResult) -> None:
        """Attach camera intrinsics/distortion to be applied in subsequent calibrations."""
        self.intrinsics = result
        self.image_size = result.image_size

    def _maybe_undistort_pair(self, p1_px: tuple[float, float], p2_px: tuple[float, float]) -> tuple[tuple[float, float], tuple[float, float]]:
        if self.intrinsics is None:
            return p1_px, p2_px
        pts = np.array([p1_px, p2_px], dtype=np.float64)
        und = undistort_points(pts, self.intrinsics.camera_matrix, self.intrinsics.dist_coeffs)
        return (float(und[0, 0]), float(und[0, 1])), (float(und[1, 0]), float(und[1, 1]))

    def run_camera_intrinsics(
        self,
        images: Sequence[np.ndarray] | None = None,
        *,
        detected_corners: Sequence[np.ndarray] | None = None,
        board_size: tuple[int, int] = (9, 6),
        square_size_m: float = 0.025,
        image_size: tuple[int, int] | None = None,
        min_views: int = 3,
    ) -> CameraCalibrationResult:
        """Run checkerboard camera intrinsics calibration and store result on the wizard."""
        result = calibrate_camera_checkerboard(
            images=images,
            detected_corners=detected_corners,
            board_size=board_size,
            square_size_m=square_size_m,
            image_size=image_size or self.image_size,
            min_views=min_views,
        )
        self.set_intrinsics(result)
        return result

    def run_charuco_intrinsics(
        self,
        images: Sequence[np.ndarray],
        squares_x: int = 5,
        squares_y: int = 7,
        square_length_m: float = 0.03,
        marker_length_m: float = 0.022,
        dictionary_name: str = "DICT_4X4_50",
        min_views: int = 3,
    ) -> CameraCalibrationResult:
        """Run ChArUco camera intrinsics calibration and store result on the wizard."""
        result = calibrate_camera_charuco(
            images=images,
            squares_x=squares_x,
            squares_y=squares_y,
            square_length_m=square_length_m,
            marker_length_m=marker_length_m,
            dictionary_name=dictionary_name,
            min_views=min_views,
        )
        self.set_intrinsics(result)
        return result

    def run_manual_ruler(
        self,
        p1_px: tuple[float, float],
        p2_px: tuple[float, float],
        reference_length_m: float,
        pivot_px: tuple[float, float],
        *,
        endpoint_uncertainty_px: float = 1.0,
        arm1_m: float | None = None,
        arm2_m: float | None = None,
        undistort_inputs: bool = True,
        notes: str = "",
    ) -> CalibrationData:
        """Method 1: Manual reference ruler scale calibration."""
        if undistort_inputs and self.intrinsics is not None:
            p1_px, p2_px = self._maybe_undistort_pair(p1_px, p2_px)
            piv_und = undistort_points(
                np.array([pivot_px], dtype=np.float64),
                self.intrinsics.camera_matrix,
                self.intrinsics.dist_coeffs,
            )[0]
            pivot_px = (float(piv_und[0]), float(piv_und[1]))

        cal = calibrate_manual_ruler(
            p1_px=p1_px,
            p2_px=p2_px,
            reference_length_m=reference_length_m,
            pivot_px=pivot_px,
            image_size=self.image_size,
            camera_matrix=None if self.intrinsics is None else self.intrinsics.camera_matrix,
            dist_coeffs=None if self.intrinsics is None else self.intrinsics.dist_coeffs,
            endpoint_uncertainty_px=endpoint_uncertainty_px,
            arm1_m=arm1_m,
            arm2_m=arm2_m,
            notes=notes,
        )
        self.current_calibration = cal
        return cal

    def run_arm_lengths(
        self,
        observations: Sequence[FrameObservation],
        arm1_m: float,
        arm2_m: float | None = None,
        *,
        pivot_px: tuple[float, float] | None = None,
        min_valid_frames: int = 5,
        max_cv_pct: float = 5.0,
        notes: str = "",
    ) -> ScaleCalibrationResult:
        """Method 2: Known pendulum arm lengths (median across valid frames)."""
        result = calibrate_from_arm_lengths(
            observations=observations,
            arm1_m=arm1_m,
            arm2_m=arm2_m,
            image_size=self.image_size,
            camera_matrix=None if self.intrinsics is None else self.intrinsics.camera_matrix,
            dist_coeffs=None if self.intrinsics is None else self.intrinsics.dist_coeffs,
            pivot_px=pivot_px,
            min_valid_frames=min_valid_frames,
            max_cv_pct=max_cv_pct,
            notes=notes,
        )
        self.current_calibration = result.calibration
        return result

    def run_homography_4pt(
        self,
        image_points_px: np.ndarray | Sequence[Sequence[float]],
        world_points_m: np.ndarray | Sequence[Sequence[float]],
        *,
        pivot_px: tuple[float, float] | None = None,
        arm1_m: float | None = None,
        arm2_m: float | None = None,
        max_reproj_error_px: float = 2.0,
        undistort_inputs: bool = True,
        use_ransac: bool = False,
        notes: str = "",
    ) -> HomographyCalibrationResult:
        """Method 3: 4-point (or multi-point) planar perspective homography."""
        pts = np.asarray(image_points_px, dtype=np.float64)
        if undistort_inputs and self.intrinsics is not None:
            pts = undistort_points(pts, self.intrinsics.camera_matrix, self.intrinsics.dist_coeffs)
            if pivot_px is not None:
                piv_und = undistort_points(
                    np.array([pivot_px], dtype=np.float64),
                    self.intrinsics.camera_matrix,
                    self.intrinsics.dist_coeffs,
                )[0]
                pivot_px = (float(piv_und[0]), float(piv_und[1]))

        result = compute_planar_homography(
            image_points_px=pts,
            world_points_m=world_points_m,
            pivot_px=pivot_px,
            image_size=self.image_size,
            camera_matrix=None if self.intrinsics is None else self.intrinsics.camera_matrix,
            dist_coeffs=None if self.intrinsics is None else self.intrinsics.dist_coeffs,
            arm1_m=arm1_m,
            arm2_m=arm2_m,
            max_reproj_error_px=max_reproj_error_px,
            use_ransac=use_ransac,
            notes=notes,
        )
        self.current_calibration = result.calibration
        return result

    def validate(
        self,
        calibration: CalibrationData | None = None,
        *,
        observations: Sequence[FrameObservation] | None = None,
        arm1_m: float | None = None,
        arm2_m: float | None = None,
        max_reproj_error_px: float = 2.0,
        max_scale_uncertainty_pct: float = 5.0,
        arm_length_tolerance_pct: float = 4.0,
        pivot_drift_threshold_px: float = 3.0,
    ) -> CalibrationReport:
        """Run scientific validity checks on a calibration (and optional observations)."""
        cal = calibration if calibration is not None else self.current_calibration
        if cal is None:
            raise CalibrationError("No calibration available to validate.")

        errors: list[str] = []
        warnings: list[str] = []

        ppm_ok, ppm_warnings = validate_pixels_per_meter(cal.pixels_per_meter)
        if not ppm_ok:
            errors.extend(ppm_warnings)
        else:
            warnings.extend(ppm_warnings)

        if not cal.is_valid:
            errors.append(f"Calibration ({cal.method}) is flagged is_valid=False.")

        if cal.reprojection_error_px > max_reproj_error_px:
            errors.append(
                f"Reprojection error {cal.reprojection_error_px:.3f} px exceeds "
                f"limit {max_reproj_error_px:.3f} px."
            )

        if cal.scale_uncertainty_pct > max_scale_uncertainty_pct:
            warnings.append(
                f"Scale uncertainty {cal.scale_uncertainty_pct:.2f}% exceeds "
                f"recommended limit {max_scale_uncertainty_pct:.2f}%."
            )

        out_of_plane_warning = False
        camera_shift_warning = False
        arm_length_error_pct: float | None = None

        if observations:
            check_l1 = arm1_m if arm1_m is not None else cal.arm1_m
            check_l2 = arm2_m if arm2_m is not None else cal.arm2_m
            if check_l1 is not None:
                oop = check_out_of_plane_motion(
                    observations,
                    cal,
                    arm1_m=check_l1,
                    arm2_m=check_l2,
                    tolerance_pct=arm_length_tolerance_pct,
                )
                out_of_plane_warning = bool(oop["has_warning"])
                warnings.extend(oop["warnings"])
                e1 = oop["arm1_error_pct"]
                e2 = oop["arm2_error_pct"]
                if e1 is not None and e2 is not None:
                    arm_length_error_pct = max(e1, e2)
                elif e1 is not None:
                    arm_length_error_pct = e1

            drift = check_camera_shift(
                observations,
                reference_pivot_px=cal.pivot_px,
                drift_threshold_px=pivot_drift_threshold_px,
            )
            camera_shift_warning = bool(drift["has_warning"])
            warnings.extend(drift["warnings"])

        return CalibrationReport(
            is_valid=len(errors) == 0,
            method=cal.method,
            pixels_per_meter=cal.pixels_per_meter,
            reprojection_error_px=cal.reprojection_error_px,
            scale_uncertainty_pct=cal.scale_uncertainty_pct,
            arm_length_error_pct=arm_length_error_pct,
            out_of_plane_warning=out_of_plane_warning,
            camera_shift_warning=camera_shift_warning,
            warnings=warnings,
            errors=errors,
        )

    @staticmethod
    def save_calibration(calibration: CalibrationData, path: str | Path) -> Path:
        """Persist a ``CalibrationData`` record as formatted JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": CALIBRATION_SCHEMA_VERSION,
            "saved_utc": datetime.now(timezone.utc).isoformat(),
            "calibration": calibration.to_dict(),
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    @staticmethod
    def load_calibration(path: str | Path) -> CalibrationData:
        """Load a ``CalibrationData`` record from JSON (accepts wrapped or raw dicts)."""
        in_path = Path(path)
        if not in_path.exists():
            raise CalibrationError(f"Calibration file not found: {in_path}")
        try:
            raw = json.loads(in_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise CalibrationError(f"Malformed calibration JSON in {in_path}: {exc}") from exc

        data = raw.get("calibration", raw) if isinstance(raw, dict) else None
        if not isinstance(data, dict) or "pixels_per_meter" not in data:
            raise CalibrationError(f"Invalid calibration JSON schema in {in_path}.")
        return CalibrationData.from_dict(data)

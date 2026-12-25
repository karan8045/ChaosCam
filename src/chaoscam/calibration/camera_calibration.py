"""Camera intrinsics and lens distortion calibration (checkerboard & ChArUco).

Compatible with OpenCV 4.7+ and OpenCV 5.x (uses ``board.matchImagePoints`` +
``cv2.calibrateCamera`` rather than the removed legacy ``calibrateCameraCharuco``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import cv2
import numpy as np

from chaoscam.core.exceptions import CalibrationError

_ARUCO_DICTIONARIES: dict[str, int] = {
    "DICT_4X4_50": getattr(cv2.aruco, "DICT_4X4_50", 0) if hasattr(cv2, "aruco") else 0,
    "DICT_4X4_100": getattr(cv2.aruco, "DICT_4X4_100", 1) if hasattr(cv2, "aruco") else 1,
    "DICT_5X5_50": getattr(cv2.aruco, "DICT_5X5_50", 4) if hasattr(cv2, "aruco") else 4,
    "DICT_5X5_100": getattr(cv2.aruco, "DICT_5X5_100", 5) if hasattr(cv2, "aruco") else 5,
    "DICT_6X6_250": getattr(cv2.aruco, "DICT_6X6_250", 10) if hasattr(cv2, "aruco") else 10,
}


@dataclass
class CameraCalibrationResult:
    """Intrinsic matrix, distortion coefficients, and reprojection error diagnostics."""

    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    image_size: tuple[int, int]  # (width, height)
    rms_reprojection_error_px: float
    per_view_errors_px: list[float]
    num_views: int
    method: str
    warnings: list[str] = field(default_factory=list)
    rvecs: list[np.ndarray] = field(default_factory=list)
    tvecs: list[np.ndarray] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_matrix": self.camera_matrix.tolist(),
            "dist_coeffs": self.dist_coeffs.tolist(),
            "image_size": [int(self.image_size[0]), int(self.image_size[1])],
            "rms_reprojection_error_px": float(self.rms_reprojection_error_px),
            "per_view_errors_px": [float(e) for e in self.per_view_errors_px],
            "num_views": int(self.num_views),
            "method": self.method,
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CameraCalibrationResult:
        sz = data["image_size"]
        return cls(
            camera_matrix=np.asarray(data["camera_matrix"], dtype=np.float64),
            dist_coeffs=np.asarray(data["dist_coeffs"], dtype=np.float64),
            image_size=(int(sz[0]), int(sz[1])),
            rms_reprojection_error_px=float(data["rms_reprojection_error_px"]),
            per_view_errors_px=[float(e) for e in data.get("per_view_errors_px", [])],
            num_views=int(data["num_views"]),
            method=str(data.get("method", "checkerboard")),
            warnings=list(data.get("warnings", [])),
        )


def has_charuco_support() -> bool:
    """Return True if the installed OpenCV build supports modern ChArUco detection."""
    if not hasattr(cv2, "aruco"):
        return False
    ar = cv2.aruco
    return all(
        hasattr(ar, attr) for attr in ("CharucoBoard", "CharucoDetector", "getPredefinedDictionary")
    )


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise CalibrationError(f"Unsupported image shape for calibration: {image.shape}")


def detect_checkerboard_corners(
    image: np.ndarray,
    board_size: tuple[int, int] = (9, 6),
    subpix_refine: bool = True,
) -> tuple[bool, np.ndarray | None]:
    """Detect inner corners of a planar checkerboard pattern.

    Parameters
    ----------
    board_size:
        Number of **inner** corners ``(cols, rows)``.
    """
    cols, rows = int(board_size[0]), int(board_size[1])
    if cols < 2 or rows < 2:
        raise CalibrationError(f"board_size must be at least (2, 2), got {board_size}")

    gray = _to_gray(image)
    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    )
    found, corners = cv2.findChessboardCorners(gray, (cols, rows), flags)
    if not found or corners is None:
        return False, None

    if subpix_refine:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return True, corners


def _build_checkerboard_object_points(
    board_size: tuple[int, int],
    square_size_m: float,
) -> np.ndarray:
    cols, rows = int(board_size[0]), int(board_size[1])
    objp = np.zeros((rows * cols, 3), dtype=np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp[:, :2] = grid * float(square_size_m)
    return objp


def _compute_per_view_reprojection_errors(
    objpoints: Sequence[np.ndarray],
    imgpoints: Sequence[np.ndarray],
    rvecs: Sequence[np.ndarray],
    tvecs: Sequence[np.ndarray],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> list[float]:
    errors: list[float] = []
    for obj, img, rvec, tvec in zip(objpoints, imgpoints, rvecs, tvecs):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, camera_matrix, dist_coeffs)
        err = float(
            np.sqrt(
                np.mean(
                    np.sum(
                        (projected.reshape(-1, 2) - img.reshape(-1, 2)) ** 2,
                        axis=1,
                    )
                )
            )
        )
        errors.append(err)
    return errors


def calibrate_camera_checkerboard(
    images: Sequence[np.ndarray] | None = None,
    *,
    detected_corners: Sequence[np.ndarray] | None = None,
    board_size: tuple[int, int] = (9, 6),
    square_size_m: float = 0.025,
    image_size: tuple[int, int] | None = None,
    min_views: int = 3,
    subpix_refine: bool = True,
) -> CameraCalibrationResult:
    """Calibrate camera intrinsics and distortion from checkerboard views.

    Provide either ``images`` (list of BGR/grayscale frames) or pre-detected
    ``detected_corners`` (list of ``(N, 1, 2)`` or ``(N, 2)`` float arrays) with
    ``image_size=(width, height)``.
    """
    if not math.isfinite(square_size_m) or square_size_m <= 0.0:
        raise CalibrationError(f"square_size_m must be finite and positive, got {square_size_m}")
    if (images is None) == (detected_corners is None):
        raise CalibrationError("Provide exactly one of 'images' or 'detected_corners'.")

    obj_template = _build_checkerboard_object_points(board_size, square_size_m)
    objpoints: list[np.ndarray] = []
    imgpoints: list[np.ndarray] = []
    warnings: list[str] = []

    if images is not None:
        if len(images) == 0:
            raise CalibrationError("No calibration images provided.")
        h0, w0 = images[0].shape[:2]
        resolved_size = (int(w0), int(h0))
        for idx, frame in enumerate(images):
            ok, corners = detect_checkerboard_corners(frame, board_size=board_size, subpix_refine=subpix_refine)
            if ok and corners is not None:
                objpoints.append(obj_template.copy())
                imgpoints.append(corners.astype(np.float32))
            else:
                warnings.append(f"Checkerboard not detected in view {idx}.")
    else:
        assert detected_corners is not None
        if image_size is None:
            raise CalibrationError("image_size=(width, height) is required with detected_corners.")
        resolved_size = (int(image_size[0]), int(image_size[1]))
        expected_n = int(board_size[0]) * int(board_size[1])
        for idx, corners in enumerate(detected_corners):
            arr = np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2)
            if arr.shape[0] != expected_n:
                raise CalibrationError(
                    f"View {idx} has {arr.shape[0]} corners, expected {expected_n} for board {board_size}."
                )
            objpoints.append(obj_template.copy())
            imgpoints.append(arr)

    if len(objpoints) < min_views:
        raise CalibrationError(
            f"Insufficient valid checkerboard views: got {len(objpoints)}, need at least {min_views}."
        )

    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, resolved_size, None, None
    )
    camera_matrix = np.asarray(camera_matrix, dtype=np.float64)
    dist_coeffs = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
    per_view_errors = _compute_per_view_reprojection_errors(
        objpoints, imgpoints, rvecs, tvecs, camera_matrix, dist_coeffs
    )

    if len(objpoints) < 8:
        warnings.append(
            f"Only {len(objpoints)} checkerboard views used; 10–20 tilted views spanning "
            "the full frame are recommended for well-constrained distortion parameters."
        )
    if rms > 1.0:
        warnings.append(
            f"Camera calibration RMS reprojection error is {rms:.3f} px (> 1.0 px); "
            "discard blurry views or verify board flatness."
        )

    return CameraCalibrationResult(
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        image_size=resolved_size,
        rms_reprojection_error_px=float(rms),
        per_view_errors_px=per_view_errors,
        num_views=len(objpoints),
        method="checkerboard",
        warnings=warnings,
        rvecs=[np.asarray(r, dtype=np.float64) for r in rvecs],
        tvecs=[np.asarray(t, dtype=np.float64) for t in tvecs],
    )


def _create_charuco_board(
    squares_x: int,
    squares_y: int,
    square_length_m: float,
    marker_length_m: float,
    dictionary_name: str,
) -> Any:
    if not has_charuco_support():
        raise CalibrationError("Installed OpenCV build does not include cv2.aruco ChArUco support.")
    if dictionary_name not in _ARUCO_DICTIONARIES:
        raise CalibrationError(
            f"Unknown ArUco dictionary '{dictionary_name}'. "
            f"Supported: {sorted(_ARUCO_DICTIONARIES.keys())}"
        )
    dictionary = cv2.aruco.getPredefinedDictionary(_ARUCO_DICTIONARIES[dictionary_name])
    return cv2.aruco.CharucoBoard(
        (int(squares_x), int(squares_y)),
        float(square_length_m),
        float(marker_length_m),
        dictionary,
    )


def detect_charuco_corners(
    image: np.ndarray,
    squares_x: int = 5,
    squares_y: int = 7,
    square_length_m: float = 0.03,
    marker_length_m: float = 0.022,
    dictionary_name: str = "DICT_4X4_50",
) -> dict[str, Any]:
    """Detect ChArUco board corners in an image using OpenCV's ``CharucoDetector``."""
    board = _create_charuco_board(
        squares_x, squares_y, square_length_m, marker_length_m, dictionary_name
    )
    detector = cv2.aruco.CharucoDetector(board)
    gray = _to_gray(image)
    charuco_corners, charuco_ids, marker_corners, marker_ids = detector.detectBoard(gray)
    num_corners = 0 if charuco_corners is None else int(charuco_corners.shape[0])
    return {
        "found": num_corners >= 4,
        "num_corners": num_corners,
        "charuco_corners": charuco_corners,
        "charuco_ids": charuco_ids,
        "marker_corners": marker_corners,
        "marker_ids": marker_ids,
    }


def calibrate_camera_charuco(
    images: Sequence[np.ndarray],
    squares_x: int = 5,
    squares_y: int = 7,
    square_length_m: float = 0.03,
    marker_length_m: float = 0.022,
    dictionary_name: str = "DICT_4X4_50",
    min_views: int = 3,
) -> CameraCalibrationResult:
    """Calibrate camera intrinsics from ChArUco board views via ``matchImagePoints``."""
    if not images:
        raise CalibrationError("No ChArUco calibration images provided.")

    board = _create_charuco_board(
        squares_x, squares_y, square_length_m, marker_length_m, dictionary_name
    )
    detector = cv2.aruco.CharucoDetector(board)

    h0, w0 = images[0].shape[:2]
    resolved_size = (int(w0), int(h0))
    objpoints: list[np.ndarray] = []
    imgpoints: list[np.ndarray] = []
    warnings: list[str] = []

    for idx, frame in enumerate(images):
        gray = _to_gray(frame)
        charuco_corners, charuco_ids, _, _ = detector.detectBoard(gray)
        if charuco_corners is None or charuco_ids is None or len(charuco_corners) < 4:
            warnings.append(f"ChArUco board had < 4 corners in view {idx}.")
            continue
        obj_pts, img_pts = board.matchImagePoints(charuco_corners, charuco_ids)
        if obj_pts is None or img_pts is None or len(obj_pts) < 4:
            warnings.append(f"ChArUco point matching failed in view {idx}.")
            continue
        objpoints.append(np.asarray(obj_pts, dtype=np.float32))
        imgpoints.append(np.asarray(img_pts, dtype=np.float32))

    if len(objpoints) < min_views:
        raise CalibrationError(
            f"Insufficient valid ChArUco views: got {len(objpoints)}, need at least {min_views}."
        )

    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, resolved_size, None, None
    )
    camera_matrix = np.asarray(camera_matrix, dtype=np.float64)
    dist_coeffs = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
    per_view_errors = _compute_per_view_reprojection_errors(
        objpoints, imgpoints, rvecs, tvecs, camera_matrix, dist_coeffs
    )
    if rms > 1.0:
        warnings.append(f"ChArUco RMS reprojection error is {rms:.3f} px (> 1.0 px).")

    return CameraCalibrationResult(
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        image_size=resolved_size,
        rms_reprojection_error_px=float(rms),
        per_view_errors_px=per_view_errors,
        num_views=len(objpoints),
        method="charuco",
        warnings=warnings,
        rvecs=[np.asarray(r, dtype=np.float64) for r in rvecs],
        tvecs=[np.asarray(t, dtype=np.float64) for t in tvecs],
    )


def undistort_image(
    image: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    alpha: float = 0.0,
) -> np.ndarray:
    """Remove radial and tangential lens distortion from an image."""
    K = np.asarray(camera_matrix, dtype=np.float64)
    d = np.asarray(dist_coeffs, dtype=np.float64)
    h, w = image.shape[:2]
    new_K, _roi = cv2.getOptimalNewCameraMatrix(K, d, (w, h), alpha, (w, h))
    return cv2.undistort(image, K, d, None, new_K)


def undistort_points(
    points_px: np.ndarray | Sequence[Sequence[float]],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> np.ndarray:
    """Undistort 2D image pixel coordinates while keeping output in pixel coordinates."""
    pts = np.asarray(points_px, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise CalibrationError(f"points_px must have shape (N, 2), got {pts.shape}")
    K = np.asarray(camera_matrix, dtype=np.float64)
    d = np.asarray(dist_coeffs, dtype=np.float64)
    undist = cv2.undistortPoints(pts.reshape(-1, 1, 2), K, d, P=K)
    return undist.reshape(-1, 2).astype(np.float64)

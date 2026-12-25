"""Camera shake estimation and translation stabilization."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from chaoscam.vision.preprocessing import to_grayscale


@dataclass(frozen=True)
class ShakeEstimate:
    """Estimated global translational shift (pixels) relative to reference frame."""

    dx_px: float  # Shift of current frame relative to reference (+X right)
    dy_px: float  # Shift of current frame relative to reference (+Y downward)
    response: float
    method: str
    reliable: bool


class CameraStabilizer:
    """Estimates and compensates translational camera shake.

    Supports:
    - ``"phase_correlation"``: fast subpixel FFT phase correlation with Hanning window.
    - ``"feature"``: ORB keypoint matching with median/MAD-rejected translation.
    """

    def __init__(
        self,
        method: str = "phase_correlation",
        *,
        min_response: float = 0.05,
        max_shift_px: float = 150.0,
    ) -> None:
        if method not in ("phase_correlation", "feature"):
            raise ValueError(f"Unsupported stabilization method: {method}")
        self._method = method
        self._min_response = float(min_response)
        self._max_shift_px = float(max_shift_px)
        self._ref_gray: np.ndarray | None = None
        self._ref_kp: list[cv2.KeyPoint] | None = None
        self._ref_des: np.ndarray | None = None
        self._hann: np.ndarray | None = None
        self._orb = cv2.ORB_create(nfeatures=500) if method == "feature" else None
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True) if method == "feature" else None

    @property
    def method(self) -> str:
        return self._method

    @property
    def has_reference(self) -> bool:
        return self._ref_gray is not None

    def reset(self) -> None:
        """Clear stored reference frame."""
        self._ref_gray = None
        self._ref_kp = None
        self._ref_des = None
        self._hann = None

    def set_reference(self, image: np.ndarray) -> None:
        """Set the reference image against which subsequent frames are aligned."""
        gray = to_grayscale(image)
        self._ref_gray = gray.copy()
        if self._method == "phase_correlation":
            h, w = gray.shape[:2]
            self._hann = cv2.createHanningWindow((w, h), cv2.CV_32F)
        else:
            assert self._orb is not None
            self._ref_kp, self._ref_des = self._orb.detectAndCompute(gray, None)

    def estimate_shift(self, image: np.ndarray) -> ShakeEstimate:
        """Estimate translational shift of ``image`` relative to the reference frame.

        If no reference has been set, initializes it from ``image`` and returns zero shift.
        """
        gray = to_grayscale(image)
        if self._ref_gray is None or gray.shape != self._ref_gray.shape:
            self.set_reference(gray)
            return ShakeEstimate(dx_px=0.0, dy_px=0.0, response=1.0, method=self._method, reliable=True)

        if self._method == "phase_correlation":
            ref_f = np.float32(self._ref_gray)
            cur_f = np.float32(gray)
            shift, response = cv2.phaseCorrelate(ref_f, cur_f, window=self._hann)
            dx, dy = float(shift[0]), float(shift[1])
            mag = float(np.hypot(dx, dy))
            reliable = bool(
                np.isfinite(dx)
                and np.isfinite(dy)
                and response >= self._min_response
                and mag <= self._max_shift_px
            )
            return ShakeEstimate(
                dx_px=dx,
                dy_px=dy,
                response=float(response),
                method="phase_correlation",
                reliable=reliable,
            )

        # Feature-based ORB translation estimation.
        assert self._orb is not None and self._matcher is not None
        kp_cur, des_cur = self._orb.detectAndCompute(gray, None)
        if self._ref_des is None or des_cur is None or not self._ref_kp or not kp_cur:
            return ShakeEstimate(dx_px=0.0, dy_px=0.0, response=0.0, method="feature", reliable=False)

        matches = self._matcher.match(self._ref_des, des_cur)
        if len(matches) < 6:
            return ShakeEstimate(dx_px=0.0, dy_px=0.0, response=0.0, method="feature", reliable=False)

        matches = sorted(matches, key=lambda m: m.distance)[: min(60, len(matches))]
        pts_ref = np.array([self._ref_kp[m.queryIdx].pt for m in matches], dtype=np.float64)
        pts_cur = np.array([kp_cur[m.trainIdx].pt for m in matches], dtype=np.float64)
        deltas = pts_cur - pts_ref
        med = np.median(deltas, axis=0)
        dists = np.linalg.norm(deltas - med, axis=1)
        inliers = dists < 3.0
        inlier_ratio = float(np.mean(inliers))
        if np.sum(inliers) >= 4:
            shift = np.median(deltas[inliers], axis=0)
        else:
            shift = med

        dx, dy = float(shift[0]), float(shift[1])
        mag = float(np.hypot(dx, dy))
        reliable = bool(inlier_ratio >= 0.4 and mag <= self._max_shift_px)
        return ShakeEstimate(
            dx_px=dx,
            dy_px=dy,
            response=inlier_ratio,
            method="feature",
            reliable=reliable,
        )

    def stabilize_frame(
        self,
        bgr_image: np.ndarray,
        *,
        border_mode: int = cv2.BORDER_REPLICATE,
    ) -> tuple[np.ndarray, ShakeEstimate]:
        """Align ``bgr_image`` to the reference frame by compensating translation."""
        est = self.estimate_shift(bgr_image)
        if not est.reliable or (abs(est.dx_px) < 1e-3 and abs(est.dy_px) < 1e-3):
            return bgr_image, est

        h, w = bgr_image.shape[:2]
        m = np.array([[1.0, 0.0, -est.dx_px], [0.0, 1.0, -est.dy_px]], dtype=np.float32)
        warped = cv2.warpAffine(bgr_image, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=border_mode)
        return warped, est

    @staticmethod
    def transform_point(x_px: float, y_px: float, estimate: ShakeEstimate) -> tuple[float, float]:
        """Map a point from the raw frame into stabilized reference coordinates."""
        if not estimate.reliable:
            return x_px, y_px
        return x_px - estimate.dx_px, y_px - estimate.dy_px

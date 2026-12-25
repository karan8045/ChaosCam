"""Multi-marker double-pendulum tracker with Kalman gating and optical flow fallback."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from chaoscam.capture.video_reader import ImageSequenceReader, VideoReader, open_media_reader
from chaoscam.contracts import CaptureFrame, FrameObservation, MarkerDetection, MarkerID, SampleStatus
from chaoscam.tracking.geometry_constraints import GeometryValidator
from chaoscam.tracking.optical_flow import OpticalFlowTracker
from chaoscam.tracking.tracking_quality import evaluate_frame_quality
from chaoscam.vision.marker_detection import (
    ArUcoMarkerDetector,
    MarkerCandidate,
    candidate_to_detection,
    detect_marker_candidates,
)
from chaoscam.vision.preprocessing import apply_clahe, estimate_blur, to_grayscale
from chaoscam.vision.segmentation import (
    HSVColorRange,
    default_color_ranges,
    estimate_color_range_from_patch,
)
from chaoscam.vision.stabilization import CameraStabilizer

_MARKER_ORDER = (MarkerID.P0, MarkerID.P1, MarkerID.P2)


class _MarkerKalman2D:
    """Constant-velocity 2D Kalman filter for gating/association ONLY.

    Predictions are never emitted as fabricated measurements when a marker is lost.
    State vector: ``[x, y, vx, vy]`` in pixel coordinates (+Y downward).
    """

    def __init__(self, process_accel_std: float = 250.0, meas_std_px: float = 2.0) -> None:
        self._accel_std = float(process_accel_std)
        self._meas_std = float(meas_std_px)
        self._x: np.ndarray | None = None
        self._P: np.ndarray | None = None
        self._last_t: float | None = None

    @property
    def initialized(self) -> bool:
        return self._x is not None

    def reset(self) -> None:
        self._x = None
        self._P = None
        self._last_t = None

    def init(self, x_px: float, y_px: float, timestamp: float) -> None:
        self._x = np.array([x_px, y_px, 0.0, 0.0], dtype=np.float64)
        self._P = np.diag([4.0, 4.0, 1e4, 1e4]).astype(np.float64)
        self._last_t = float(timestamp)

    def predict_at(self, timestamp: float) -> tuple[float, float] | None:
        """Predict marker position at ``timestamp`` without mutating state."""
        if self._x is None or self._last_t is None:
            return None
        dt = max(0.0, min(0.5, float(timestamp) - self._last_t))
        px = float(self._x[0] + self._x[2] * dt)
        py = float(self._x[1] + self._x[3] * dt)
        return px, py

    def update(self, x_px: float, y_px: float, timestamp: float) -> None:
        if self._x is None or self._P is None or self._last_t is None:
            self.init(x_px, y_px, timestamp)
            return

        dt = max(1e-4, min(0.5, float(timestamp) - self._last_t))
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        q = self._accel_std ** 2
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt
        Q = q * np.array(
            [
                [0.25 * dt4, 0.0, 0.5 * dt3, 0.0],
                [0.0, 0.25 * dt4, 0.0, 0.5 * dt3],
                [0.5 * dt3, 0.0, dt2, 0.0],
                [0.0, 0.5 * dt3, 0.0, dt2],
            ],
            dtype=np.float64,
        )

        x_pred = F @ self._x
        P_pred = F @ self._P @ F.T + Q

        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        R = (self._meas_std ** 2) * np.eye(2, dtype=np.float64)
        z = np.array([x_px, y_px], dtype=np.float64)
        y = z - H @ x_pred
        S = H @ P_pred @ H.T + R
        K = P_pred @ H.T @ np.linalg.inv(S)

        self._x = x_pred + K @ y
        I = np.eye(4, dtype=np.float64)
        self._P = (I - K @ H) @ P_pred
        self._last_t = float(timestamp)


@dataclass
class TrackerConfig:
    """Configuration for ``MarkerTracker``."""

    color_ranges: dict[MarkerID, HSVColorRange] = field(default_factory=default_color_ranges)
    min_area_px: float = 20.0
    max_area_px: float = 50000.0
    min_circularity: float = 0.4
    morph_open_ksize: int = 3
    morph_close_ksize: int = 5
    use_kalman_gating: bool = True
    gate_radius_px: float = 120.0
    max_missed_frames_for_gate: int = 8
    use_optical_flow_fallback: bool = True
    max_flow_fb_error_px: float = 2.0
    min_flow_patch_corr: float = 0.5
    max_consecutive_flow_frames: int = 5
    use_aruco: bool = False
    use_stabilization: bool = False
    stabilization_method: str = "phase_correlation"
    use_clahe: bool = False
    expected_L1_px: float | None = None
    expected_L2_px: float | None = None
    arm_tolerance_frac: float = 0.25
    blur_warning_threshold: float = 50.0


class MarkerTracker:
    """Tracks double-pendulum markers (P0, P1, P2) across video/camera frames.

    Scientific integrity guarantees:
    - Measured detections come directly from image pixels (``SampleStatus.MEASURED``).
    - Optical flow fallbacks are explicitly tagged ``SampleStatus.ESTIMATED``, never ``MEASURED``.
    - Missing/occluded markers are explicitly tagged ``SampleStatus.MISSING`` with NaN positions.
    - Kalman predictions are used solely for gating/data association, never emitted as fake observations.
    """

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = config if config is not None else TrackerConfig()
        self._kalman: dict[MarkerID, _MarkerKalman2D] = {
            mid: _MarkerKalman2D() for mid in _MARKER_ORDER
        }
        self._missed_frames: dict[MarkerID, int] = {mid: 0 for mid in _MARKER_ORDER}
        self._consecutive_flow: dict[MarkerID, int] = {mid: 0 for mid in _MARKER_ORDER}
        self._last_valid_pos: dict[MarkerID, tuple[float, float]] = {}
        self._prev_gray: np.ndarray | None = None

        self._flow = OpticalFlowTracker(
            max_fb_error_px=self.config.max_flow_fb_error_px,
            min_patch_corr=self.config.min_flow_patch_corr,
        )
        self._geometry = GeometryValidator(
            expected_L1_px=self.config.expected_L1_px,
            expected_L2_px=self.config.expected_L2_px,
            tolerance_frac=self.config.arm_tolerance_frac,
        )
        self._stabilizer = (
            CameraStabilizer(method=self.config.stabilization_method)
            if self.config.use_stabilization
            else None
        )
        self._aruco = ArUcoMarkerDetector() if self.config.use_aruco else None

    def reset(self) -> None:
        """Clear all temporal tracking state."""
        for mid in _MARKER_ORDER:
            self._kalman[mid].reset()
            self._missed_frames[mid] = 0
            self._consecutive_flow[mid] = 0
        self._last_valid_pos.clear()
        self._prev_gray = None
        self._geometry.reset()
        if self._stabilizer is not None:
            self._stabilizer.reset()

    def calibrate_marker_color(
        self,
        bgr_image: np.ndarray,
        marker_id: MarkerID,
        cx: float,
        cy: float,
        radius: int = 6,
    ) -> HSVColorRange:
        """Click-to-calibrate helper updating the HSV range for ``marker_id``."""
        estimated = estimate_color_range_from_patch(
            bgr_image, cx, cy, radius=radius, name=marker_id.value
        )
        self.config.color_ranges[marker_id] = estimated
        return estimated

    def _select_candidate(
        self,
        marker_id: MarkerID,
        candidates: list[MarkerCandidate],
        timestamp: float,
    ) -> MarkerCandidate | None:
        if not candidates:
            return None

        if not self.config.use_kalman_gating:
            return candidates[0]

        kf = self._kalman[marker_id]
        missed = self._missed_frames[marker_id]
        if not kf.initialized or missed > self.config.max_missed_frames_for_gate:
            return candidates[0]

        pred = kf.predict_at(timestamp)
        if pred is None:
            return candidates[0]

        # Expand gate moderately across short missed gaps.
        effective_gate = self.config.gate_radius_px * (1.0 + 0.35 * missed)
        best: MarkerCandidate | None = None
        best_cost = float("inf")
        for cand in candidates:
            dist = math.hypot(cand.x_px - pred[0], cand.y_px - pred[1])
            if dist <= effective_gate:
                # Favor closer candidates with high detection confidence.
                cost = dist - 20.0 * cand.confidence
                if cost < best_cost:
                    best_cost = cost
                    best = cand
        return best

    def process_frame(self, frame: CaptureFrame) -> FrameObservation:
        """Detect and track markers in a single ``CaptureFrame``."""
        warnings: list[str] = []
        image = frame.image

        if self._stabilizer is not None:
            image, shake = self._stabilizer.stabilize_frame(image)
            if not shake.reliable:
                warnings.append("Camera stabilization estimate unreliable; frame left unwarped.")

        proc = apply_clahe(image) if self.config.use_clahe else image
        blur_score = estimate_blur(proc)
        if blur_score < self.config.blur_warning_threshold:
            warnings.append(
                f"Low sharpness (blur score {blur_score:.1f} < {self.config.blur_warning_threshold:.1f})."
            )

        curr_gray = to_grayscale(proc)
        hsv = cv2.cvtColor(proc, cv2.COLOR_BGR2HSV)

        # Optional ArUco pass first when enabled and available.
        aruco_dets: dict[MarkerID, MarkerDetection] = {}
        if self._aruco is not None and self._aruco.is_available:
            aruco_dets = self._aruco.detect(proc)

        detections: dict[MarkerID, MarkerDetection] = {}
        need_flow: dict[MarkerID, tuple[float, float]] = {}

        for mid in _MARKER_ORDER:
            # Check ArUco detection first.
            if mid in aruco_dets and aruco_dets[mid].is_valid():
                det = aruco_dets[mid]
                detections[mid] = det
                self._kalman[mid].update(det.x_px, det.y_px, frame.timestamp)
                self._missed_frames[mid] = 0
                self._consecutive_flow[mid] = 0
                self._last_valid_pos[mid] = (det.x_px, det.y_px)
                continue

            color_range = self.config.color_ranges.get(mid)
            if color_range is None:
                candidates: list[MarkerCandidate] = []
            else:
                candidates = detect_marker_candidates(
                    proc,
                    mid,
                    color_range,
                    min_area_px=self.config.min_area_px,
                    max_area_px=self.config.max_area_px,
                    min_circularity=self.config.min_circularity,
                    morph_open_ksize=self.config.morph_open_ksize,
                    morph_close_ksize=self.config.morph_close_ksize,
                    hsv_image=hsv,
                )

            selected = self._select_candidate(mid, candidates, frame.timestamp)
            if selected is not None:
                det = candidate_to_detection(selected, status=SampleStatus.MEASURED)
                detections[mid] = det
                self._kalman[mid].update(det.x_px, det.y_px, frame.timestamp)
                self._missed_frames[mid] = 0
                self._consecutive_flow[mid] = 0
                self._last_valid_pos[mid] = (det.x_px, det.y_px)
            else:
                # Defer to optional optical flow fallback or mark MISSING.
                can_try_flow = (
                    self.config.use_optical_flow_fallback
                    and self._prev_gray is not None
                    and mid in self._last_valid_pos
                    and self._consecutive_flow[mid] < self.config.max_consecutive_flow_frames
                )
                if can_try_flow:
                    need_flow[mid] = self._last_valid_pos[mid]
                else:
                    detections[mid] = MarkerDetection.missing(mid)
                    self._missed_frames[mid] += 1
                    self._last_valid_pos.pop(mid, None)
                    warnings.append(f"Marker {mid.value} missing.")

        # Run Lucas-Kanade optical flow fallback only for missing markers eligible for recovery.
        if need_flow and self._prev_gray is not None:
            flow_results = self._flow.track_points(self._prev_gray, curr_gray, need_flow)
            for mid, res in flow_results.items():
                if res.status_ok:
                    # Explicitly marked ESTIMATED — never MEASURED.
                    detections[mid] = MarkerDetection(
                        marker_id=mid,
                        x_px=res.x_px,
                        y_px=res.y_px,
                        confidence=res.confidence,
                        status=SampleStatus.ESTIMATED,
                        method="optical_flow",
                    )
                    self._consecutive_flow[mid] += 1
                    self._missed_frames[mid] += 1
                    self._last_valid_pos[mid] = (res.x_px, res.y_px)
                    warnings.append(
                        f"Marker {mid.value} recovered via optical flow (status=ESTIMATED, fb={res.fb_error_px:.2f}px)."
                    )
                else:
                    detections[mid] = MarkerDetection.missing(mid)
                    self._missed_frames[mid] += 1
                    self._consecutive_flow[mid] = 0
                    self._last_valid_pos.pop(mid, None)
                    warnings.append(f"Marker {mid.value} missing (optical flow failed).")

        # Ensure all marker IDs are explicitly populated.
        for mid in _MARKER_ORDER:
            detections.setdefault(mid, MarkerDetection.missing(mid))

        geom = self._geometry.check(detections)
        warnings.extend(geom.warnings)

        quality = evaluate_frame_quality(
            detections,
            geometry_result=geom,
            blur_score=blur_score,
            blur_threshold=self.config.blur_warning_threshold,
        )

        self._prev_gray = curr_gray

        return FrameObservation(
            frame_index=frame.frame_index,
            timestamp=frame.timestamp,
            markers=detections,
            quality_score=quality.quality_score,
            arm1_px=geom.arm1_px,
            arm2_px=geom.arm2_px,
            blur_score=blur_score,
            is_synthetic=frame.is_synthetic,
            warnings=warnings,
        )

    def process_video(
        self,
        source: str | Path | VideoReader | ImageSequenceReader,
        *,
        max_frames: int | None = None,
        capture_fps: float | None = None,
        slow_motion_factor: float | None = None,
        is_synthetic: bool = False,
        progress_callback: Callable[[int, FrameObservation], None] | None = None,
        reset_before: bool = True,
    ) -> list[FrameObservation]:
        """Process an entire video file, image sequence, or open reader."""
        if reset_before:
            self.reset()

        owns_reader = isinstance(source, (str, Path))
        reader = (
            open_media_reader(
                source,
                capture_fps=capture_fps,
                slow_motion_factor=slow_motion_factor,
                is_synthetic=is_synthetic,
            )
            if owns_reader
            else source
        )

        observations: list[FrameObservation] = []
        try:
            for frame in reader:
                obs = self.process_frame(frame)
                observations.append(obs)
                if progress_callback is not None:
                    progress_callback(len(observations), obs)
                if max_frames is not None and len(observations) >= max_frames:
                    break
        finally:
            if owns_reader:
                reader.close()

        return observations

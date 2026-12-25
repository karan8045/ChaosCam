"""Contour-based marker detection with subpixel centroiding and ArUco hook."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import cv2
import numpy as np

from chaoscam.contracts import MarkerDetection, MarkerID, SampleStatus
from chaoscam.vision.segmentation import (
    DEFAULT_MARKER_COLOR_RANGES,
    HSVColorRange,
    segment_hsv,
)


@dataclass(frozen=True)
class MarkerCandidate:
    """Candidate blob produced by contour/ArUco detection before tracking association."""

    marker_id: MarkerID
    x_px: float
    y_px: float
    area_px: float
    radius_px: float
    circularity: float
    confidence: float
    bbox: tuple[int, int, int, int]
    method: str = "hsv"


def compute_subpixel_centroid(
    bgr_image: np.ndarray,
    contour: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    pad_px: int = 2,
) -> tuple[float, float]:
    """Compute contrast-weighted subpixel centroid for a contour.

    Handles both bright markers on dark backgrounds, dark markers on bright
    backgrounds, and isoluminant colored markers on neutral backgrounds by
    weighting each pixel within the contour neighborhood by its BGR Euclidean
    distance from the local exterior background color.
    """
    h_img, w_img = bgr_image.shape[:2]
    x, y, w, h = cv2.boundingRect(contour)
    x0 = max(0, x - pad_px)
    y0 = max(0, y - pad_px)
    x1 = min(w_img, x + w + pad_px)
    y1 = min(h_img, y + h + pad_px)

    roi_bgr = bgr_image[y0:y1, x0:x1].astype(np.float64)
    local_h, local_w = roi_bgr.shape[:2]

    # Build filled contour mask in ROI coordinates.
    local_mask = np.zeros((local_h, local_w), dtype=np.uint8)
    shifted = contour.copy()
    shifted[:, :, 0] -= x0
    shifted[:, :, 1] -= y0
    cv2.drawContours(local_mask, [shifted], -1, 255, thickness=cv2.FILLED)

    # Dilate slightly so anti-aliased edge pixels participate in the centroid.
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_region = cv2.dilate(local_mask, k, iterations=1) > 0
    bg_region = ~fg_region

    if np.any(bg_region):
        bg_color = np.median(roi_bgr[bg_region], axis=0)
    elif mask is not None:
        ext = mask[y0:y1, x0:x1] == 0
        bg_color = np.median(roi_bgr[ext], axis=0) if np.any(ext) else np.zeros(3, dtype=np.float64)
    else:
        bg_color = np.zeros(3, dtype=np.float64)

    # Color contrast weight relative to local background (0 at background, high inside marker).
    diff = roi_bgr - bg_color[None, None, :]
    weights = np.sqrt(np.sum(diff * diff, axis=2))
    weights = np.where(fg_region, weights, 0.0)

    # Subtract a small fraction of background noise floor to keep edges clean.
    if np.any(bg_region):
        bg_diff = roi_bgr[bg_region] - bg_color[None, None, :]
        bg_noise = float(np.percentile(np.sqrt(np.sum(bg_diff * bg_diff, axis=2)), 90))
        weights = np.maximum(0.0, weights - bg_noise * 0.5)
        weights = np.where(fg_region, weights, 0.0)

    total_w = float(np.sum(weights))
    if total_w <= 1e-6:
        # Fall back to geometric image moments of contour mask.
        m = cv2.moments(local_mask, binaryImage=True)
        if m["m00"] > 0:
            return float(x0 + m["m10"] / m["m00"]), float(y0 + m["m01"] / m["m00"])
        return float(x + w * 0.5), float(y + h * 0.5)

    xs = np.arange(x0, x1, dtype=np.float64)[None, :]
    ys = np.arange(y0, y1, dtype=np.float64)[:, None]
    cx = float(np.sum(xs * weights) / total_w)
    cy = float(np.sum(ys * weights) / total_w)
    return cx, cy


def _contour_circularity(area: float, perimeter: float) -> float:
    if perimeter <= 1e-9:
        return 0.0
    return float(np.clip(4.0 * np.pi * area / (perimeter * perimeter), 0.0, 1.0))


def detect_marker_candidates(
    bgr_image: np.ndarray,
    marker_id: MarkerID,
    color_range: HSVColorRange,
    *,
    min_area_px: float = 20.0,
    max_area_px: float = 50000.0,
    min_circularity: float = 0.4,
    morph_open_ksize: int = 3,
    morph_close_ksize: int = 5,
    hsv_image: np.ndarray | None = None,
) -> list[MarkerCandidate]:
    """Detect and rank circular marker candidates matching ``color_range``."""
    mask = segment_hsv(
        bgr_image,
        color_range,
        morph_open_ksize=morph_open_ksize,
        morph_close_ksize=morph_close_ksize,
        hsv_image=hsv_image,
    )
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    candidates: list[MarkerCandidate] = []

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area_px or area > max_area_px:
            continue
        perimeter = float(cv2.arcLength(contour, closed=True))
        circularity = _contour_circularity(area, perimeter)
        if circularity < min_circularity:
            continue

        hull = cv2.convexHull(contour)
        hull_area = float(cv2.contourArea(hull))
        solidity = area / hull_area if hull_area > 1e-6 else 0.0

        cx, cy = compute_subpixel_centroid(bgr_image, contour, mask=mask)
        radius_px = float(np.sqrt(area / np.pi))
        bbox = cv2.boundingRect(contour)

        # Confidence combines circularity, solidity, and smooth area factor.
        area_factor = float(np.clip(area / max(min_area_px * 4.0, 1.0), 0.3, 1.0))
        confidence = float(np.clip(0.55 * circularity + 0.30 * solidity + 0.15 * area_factor, 0.0, 1.0))

        candidates.append(
            MarkerCandidate(
                marker_id=marker_id,
                x_px=cx,
                y_px=cy,
                area_px=area,
                radius_px=radius_px,
                circularity=circularity,
                confidence=confidence,
                bbox=(int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])),
                method="hsv",
            )
        )

    candidates.sort(key=lambda c: (c.confidence, c.area_px), reverse=True)
    return candidates


def candidate_to_detection(
    candidate: MarkerCandidate,
    status: SampleStatus = SampleStatus.MEASURED,
) -> MarkerDetection:
    """Convert a ``MarkerCandidate`` into the shared ``MarkerDetection`` contract."""
    return MarkerDetection(
        marker_id=candidate.marker_id,
        x_px=candidate.x_px,
        y_px=candidate.y_px,
        confidence=candidate.confidence,
        status=status,
        radius_px=candidate.radius_px,
        area_px=candidate.area_px,
        circularity=candidate.circularity,
        method=candidate.method,
    )


def detect_markers_hsv(
    bgr_image: np.ndarray,
    color_ranges: Mapping[MarkerID, HSVColorRange] | None = None,
    *,
    min_area_px: float = 20.0,
    max_area_px: float = 50000.0,
    min_circularity: float = 0.4,
    morph_open_ksize: int = 3,
    morph_close_ksize: int = 5,
) -> dict[MarkerID, MarkerDetection]:
    """Detect all configured markers via HSV color segmentation.

    Returns explicit ``SampleStatus.MISSING`` for any absent marker.
    """
    ranges = color_ranges if color_ranges is not None else DEFAULT_MARKER_COLOR_RANGES
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    detections: dict[MarkerID, MarkerDetection] = {}

    for marker_id in (MarkerID.P0, MarkerID.P1, MarkerID.P2):
        color_range = ranges.get(marker_id)
        if color_range is None:
            detections[marker_id] = MarkerDetection.missing(marker_id)
            continue
        candidates = detect_marker_candidates(
            bgr_image,
            marker_id,
            color_range,
            min_area_px=min_area_px,
            max_area_px=max_area_px,
            min_circularity=min_circularity,
            morph_open_ksize=morph_open_ksize,
            morph_close_ksize=morph_close_ksize,
            hsv_image=hsv,
        )
        if not candidates:
            detections[marker_id] = MarkerDetection.missing(marker_id)
        else:
            detections[marker_id] = candidate_to_detection(candidates[0], SampleStatus.MEASURED)
    return detections


class ArUcoMarkerDetector:
    """Optional ArUco fiducial detector hook compatible with OpenCV 4.7+ and 5.x."""

    def __init__(
        self,
        id_map: Mapping[int, MarkerID] | None = None,
        dictionary_name: str = "DICT_4X4_50",
    ) -> None:
        self._id_map: dict[int, MarkerID] = (
            dict(id_map) if id_map is not None else {0: MarkerID.P0, 1: MarkerID.P1, 2: MarkerID.P2}
        )
        self._available = False
        self._detector = None

        aruco = getattr(cv2, "aruco", None)
        if aruco is None:
            return
        dict_id = getattr(aruco, dictionary_name, None)
        if dict_id is None:
            return
        try:
            dictionary = aruco.getPredefinedDictionary(dict_id)
            params = aruco.DetectorParameters()
            if hasattr(aruco, "ArucoDetector"):
                self._detector = aruco.ArucoDetector(dictionary, params)
                self._available = True
        except Exception:
            self._available = False
            self._detector = None

    @property
    def is_available(self) -> bool:
        return self._available

    def detect(self, bgr_image: np.ndarray) -> dict[MarkerID, MarkerDetection]:
        """Detect configured ArUco tags and return ``MarkerDetection`` entries."""
        results: dict[MarkerID, MarkerDetection] = {
            mid: MarkerDetection.missing(mid) for mid in (MarkerID.P0, MarkerID.P1, MarkerID.P2)
        }
        if not self._available or self._detector is None:
            return results

        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY) if bgr_image.ndim == 3 else bgr_image
        corners_list, ids, _ = self._detector.detectMarkers(gray)
        if ids is None:
            return results

        for corners, raw_id in zip(corners_list, ids.ravel()):
            tag_id = int(raw_id)
            marker_id = self._id_map.get(tag_id)
            if marker_id is None:
                continue
            pts = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
            cx = float(np.mean(pts[:, 0]))
            cy = float(np.mean(pts[:, 1]))
            area = float(cv2.contourArea(pts.astype(np.float32)))
            radius = float(np.sqrt(max(area, 0.0) / np.pi))
            results[marker_id] = MarkerDetection(
                marker_id=marker_id,
                x_px=cx,
                y_px=cy,
                confidence=0.95,
                status=SampleStatus.MEASURED,
                radius_px=radius,
                area_px=area,
                circularity=0.785,  # square tag baseline (~pi/4)
                method="aruco",
            )
        return results


def detect_markers(
    bgr_image: np.ndarray,
    color_ranges: Mapping[MarkerID, HSVColorRange] | None = None,
    *,
    use_aruco: bool = False,
    aruco_detector: ArUcoMarkerDetector | None = None,
    min_area_px: float = 20.0,
    max_area_px: float = 50000.0,
    min_circularity: float = 0.4,
) -> dict[MarkerID, MarkerDetection]:
    """Unified marker detection entry point supporting HSV and optional ArUco."""
    if use_aruco:
        detector = aruco_detector or ArUcoMarkerDetector()
        if detector.is_available:
            return detector.detect(bgr_image)
    return detect_markers_hsv(
        bgr_image,
        color_ranges=color_ranges,
        min_area_px=min_area_px,
        max_area_px=max_area_px,
        min_circularity=min_circularity,
    )

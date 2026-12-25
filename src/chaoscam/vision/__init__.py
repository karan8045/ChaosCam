"""Image preprocessing, HSV segmentation, marker detection, and stabilization."""

from chaoscam.vision.marker_detection import (
    ArUcoMarkerDetector,
    MarkerCandidate,
    candidate_to_detection,
    compute_subpixel_centroid,
    detect_marker_candidates,
    detect_markers,
    detect_markers_hsv,
)
from chaoscam.vision.preprocessing import (
    FrameDiagnostics,
    apply_clahe,
    compute_brightness_contrast,
    diagnose_frame,
    estimate_blur,
    preprocess_frame,
    resize_frame,
    to_grayscale,
)
from chaoscam.vision.segmentation import (
    DEFAULT_MARKER_COLOR_RANGES,
    HSVColorRange,
    default_color_ranges,
    estimate_color_range_from_patch,
    segment_hsv,
)
from chaoscam.vision.stabilization import CameraStabilizer, ShakeEstimate

__all__ = [
    "DEFAULT_MARKER_COLOR_RANGES",
    "ArUcoMarkerDetector",
    "CameraStabilizer",
    "FrameDiagnostics",
    "HSVColorRange",
    "MarkerCandidate",
    "ShakeEstimate",
    "apply_clahe",
    "candidate_to_detection",
    "compute_brightness_contrast",
    "compute_subpixel_centroid",
    "default_color_ranges",
    "detect_marker_candidates",
    "detect_markers",
    "detect_markers_hsv",
    "diagnose_frame",
    "estimate_blur",
    "estimate_color_range_from_patch",
    "preprocess_frame",
    "resize_frame",
    "segment_hsv",
    "to_grayscale",
]

"""Marker tracking, Kalman gating, optical flow fallback, and geometry checks."""

from chaoscam.tracking.geometry_constraints import (
    GeometryCheckResult,
    GeometryValidator,
    check_arm_lengths,
)
from chaoscam.tracking.marker_tracker import MarkerTracker, TrackerConfig
from chaoscam.tracking.optical_flow import FlowResult, OpticalFlowTracker
from chaoscam.tracking.tracking_quality import (
    FrameQualityReport,
    SequenceQualitySummary,
    evaluate_frame_quality,
    summarize_sequence_quality,
)

__all__ = [
    "FlowResult",
    "FrameQualityReport",
    "GeometryCheckResult",
    "GeometryValidator",
    "MarkerTracker",
    "OpticalFlowTracker",
    "SequenceQualitySummary",
    "TrackerConfig",
    "check_arm_lengths",
    "evaluate_frame_quality",
    "summarize_sequence_quality",
]

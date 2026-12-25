"""Marker detection and frame observation contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class SampleStatus(str, Enum):
    """Explicit provenance status for every measurement or state estimate."""

    MEASURED = "measured"
    ESTIMATED = "estimated"
    MISSING = "missing"
    INTERPOLATED = "interpolated"
    SYNTHETIC = "synthetic"


class MarkerID(str, Enum):
    """Primary planar double-pendulum tracking points."""

    P0 = "P0"  # Stationary pivot
    P1 = "P1"  # Joint between upper and lower arms
    P2 = "P2"  # Distal endpoint of lower arm


@dataclass
class MarkerDetection:
    """Single detected (or explicitly missing) marker in image coordinates (+Y downward)."""

    marker_id: MarkerID
    x_px: float
    y_px: float
    confidence: float
    status: SampleStatus
    radius_px: float = 0.0
    area_px: float = 0.0
    circularity: float = 0.0
    method: str = "hsv"

    def is_valid(self) -> bool:
        return self.status != SampleStatus.MISSING and self.confidence > 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "marker_id": self.marker_id.value,
            "x_px": float(self.x_px),
            "y_px": float(self.y_px),
            "confidence": float(self.confidence),
            "status": self.status.value,
            "radius_px": float(self.radius_px),
            "area_px": float(self.area_px),
            "circularity": float(self.circularity),
            "method": self.method,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MarkerDetection:
        return cls(
            marker_id=MarkerID(data["marker_id"]),
            x_px=float(data["x_px"]),
            y_px=float(data["y_px"]),
            confidence=float(data["confidence"]),
            status=SampleStatus(data["status"]),
            radius_px=float(data.get("radius_px", 0.0)),
            area_px=float(data.get("area_px", 0.0)),
            circularity=float(data.get("circularity", 0.0)),
            method=str(data.get("method", "hsv")),
        )

    @classmethod
    def missing(cls, marker_id: MarkerID) -> MarkerDetection:
        return cls(
            marker_id=marker_id,
            x_px=float("nan"),
            y_px=float("nan"),
            confidence=0.0,
            status=SampleStatus.MISSING,
            method="none",
        )


@dataclass
class FrameObservation:
    """Complete marker observation record for one video/camera frame."""

    frame_index: int
    timestamp: float
    markers: dict[MarkerID, MarkerDetection] = field(default_factory=dict)
    quality_score: float = 0.0
    arm1_px: float | None = None
    arm2_px: float | None = None
    blur_score: float | None = None
    is_synthetic: bool = False
    warnings: list[str] = field(default_factory=list)

    def get(self, marker_id: MarkerID) -> MarkerDetection:
        return self.markers.get(marker_id, MarkerDetection.missing(marker_id))

    @property
    def has_all_markers(self) -> bool:
        return all(self.get(mid).is_valid() for mid in (MarkerID.P0, MarkerID.P1, MarkerID.P2))

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "timestamp": float(self.timestamp),
            "markers": {k.value: v.to_dict() for k, v in self.markers.items()},
            "quality_score": float(self.quality_score),
            "arm1_px": self.arm1_px,
            "arm2_px": self.arm2_px,
            "blur_score": self.blur_score,
            "is_synthetic": self.is_synthetic,
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FrameObservation:
        markers = {MarkerID(k): MarkerDetection.from_dict(v) for k, v in data.get("markers", {}).items()}
        return cls(
            frame_index=int(data["frame_index"]),
            timestamp=float(data["timestamp"]),
            markers=markers,
            quality_score=float(data.get("quality_score", 0.0)),
            arm1_px=data.get("arm1_px"),
            arm2_px=data.get("arm2_px"),
            blur_score=data.get("blur_score"),
            is_synthetic=bool(data.get("is_synthetic", False)),
            warnings=list(data.get("warnings", [])),
        )

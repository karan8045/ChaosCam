"""Video/camera frame and timestamp diagnostic contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class FrameSourceType(str, Enum):
    """Origin of an acquired image frame."""

    CAMERA = "camera"
    VIDEO_FILE = "video_file"
    IMAGE_SEQUENCE = "image_sequence"
    SYNTHETIC = "synthetic"


@dataclass
class CaptureFrame:
    """Single BGR image frame with monotonic or presentation timestamp."""

    frame_index: int
    timestamp: float  # seconds
    image: np.ndarray  # BGR uint8 (H, W, 3)
    source_type: FrameSourceType = FrameSourceType.CAMERA
    is_synthetic: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.source_type == FrameSourceType.SYNTHETIC:
            self.is_synthetic = True


@dataclass(frozen=True)
class TimestampDiagnostics:
    """Diagnostics for frame timing integrity."""

    frame_count: int
    duration_s: float
    mean_fps: float
    std_dt_s: float
    min_dt_s: float
    max_dt_s: float
    jitter_ms: float
    dropped_frames: int
    duplicate_frames: int
    is_vfr: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_count": self.frame_count,
            "duration_s": self.duration_s,
            "mean_fps": self.mean_fps,
            "std_dt_s": self.std_dt_s,
            "min_dt_s": self.min_dt_s,
            "max_dt_s": self.max_dt_s,
            "jitter_ms": self.jitter_ms,
            "dropped_frames": self.dropped_frames,
            "duplicate_frames": self.duplicate_frames,
            "is_vfr": self.is_vfr,
        }

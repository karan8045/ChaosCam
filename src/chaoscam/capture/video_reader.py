"""OpenCV video file reader and image sequence reader."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import cv2
import numpy as np

from chaoscam.capture.timestamps import analyze_timestamps
from chaoscam.contracts import CaptureFrame, FrameSourceType, TimestampDiagnostics
from chaoscam.core.exceptions import CaptureError

SUPPORTED_VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".avi", ".mkv", ".webm"})
SUPPORTED_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"})


class VideoReader:
    """Sequential / random-access reader for video files with real PTS support.

    Supports MP4, MOV, AVI, MKV, and WebM via OpenCV.
    Separates physical ``capture_fps`` from container ``playback_fps`` for
    accurate slow-motion timing.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        capture_fps: float | None = None,
        slow_motion_factor: float | None = None,
        is_synthetic: bool = False,
    ) -> None:
        self._path = Path(path)
        if not self._path.exists():
            raise CaptureError(f"Video file not found: {self._path}")
        ext = self._path.suffix.lower()
        if ext and ext not in SUPPORTED_VIDEO_EXTENSIONS:
            raise CaptureError(
                f"Unsupported video format '{ext}'. "
                f"Supported: {sorted(SUPPORTED_VIDEO_EXTENSIONS)}"
            )
        if capture_fps is not None and capture_fps <= 0:
            raise ValueError(f"capture_fps must be > 0, got {capture_fps}")
        if slow_motion_factor is not None and slow_motion_factor <= 0:
            raise ValueError(f"slow_motion_factor must be > 0, got {slow_motion_factor}")

        self._cap = cv2.VideoCapture(str(self._path))
        if not self._cap.isOpened():
            self._cap.release()
            raise CaptureError(f"Failed to open video file: {self._path}")

        raw_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self._playback_fps = raw_fps if raw_fps > 0.0 and np.isfinite(raw_fps) else 30.0
        self._width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self._height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        self._frame_count = int(max(0, self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        self._is_synthetic = bool(is_synthetic)

        # Resolve slow-motion factor separating physical capture_fps from playback_fps.
        if capture_fps is not None:
            self._capture_fps = float(capture_fps)
            self._slow_motion_factor = self._capture_fps / self._playback_fps
        elif slow_motion_factor is not None:
            self._slow_motion_factor = float(slow_motion_factor)
            self._capture_fps = self._playback_fps * self._slow_motion_factor
        else:
            self._capture_fps = self._playback_fps
            self._slow_motion_factor = 1.0

        self._frame_index = 0
        self._last_timestamp: float | None = None
        self._timestamps: list[float] = []

    @property
    def path(self) -> Path:
        return self._path

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def playback_fps(self) -> float:
        return self._playback_fps

    @property
    def capture_fps(self) -> float:
        return self._capture_fps

    @property
    def effective_fps(self) -> float:
        return self._capture_fps

    @property
    def slow_motion_factor(self) -> float:
        return self._slow_motion_factor

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    @property
    def timestamps(self) -> list[float]:
        return list(self._timestamps)

    def _compute_timestamp(self, frame_index: int) -> tuple[float, bool]:
        """Return (physical_timestamp_s, used_fallback)."""
        pts_ms = float(self._cap.get(cv2.CAP_PROP_POS_MSEC))
        pts_s = pts_ms / 1000.0 if np.isfinite(pts_ms) else -1.0
        used_fallback = False

        if frame_index == 0:
            if pts_s < 0.0:
                pts_s = 0.0
                used_fallback = True
        else:
            fallback_pts = frame_index / self._playback_fps
            if pts_s <= 0.0 or (
                self._last_timestamp is not None
                and (pts_s / self._slow_motion_factor) < self._last_timestamp - 1e-6
            ):
                pts_s = fallback_pts
                used_fallback = True

        physical_t = pts_s / self._slow_motion_factor
        return physical_t, used_fallback

    def read(self) -> CaptureFrame | None:
        """Read the next frame as a ``CaptureFrame``, or ``None`` at EOF."""
        if not self.is_open:
            return None
        ok, image = self._cap.read()
        if not ok or image is None:
            return None

        idx = self._frame_index
        timestamp, used_fallback = self._compute_timestamp(idx)
        self._last_timestamp = timestamp
        self._timestamps.append(timestamp)
        self._frame_index += 1

        return CaptureFrame(
            frame_index=idx,
            timestamp=timestamp,
            image=image,
            source_type=FrameSourceType.SYNTHETIC if self._is_synthetic else FrameSourceType.VIDEO_FILE,
            is_synthetic=self._is_synthetic,
            metadata={
                "path": str(self._path),
                "playback_fps": self._playback_fps,
                "capture_fps": self._capture_fps,
                "slow_motion_factor": self._slow_motion_factor,
                "pts_fallback": used_fallback,
            },
        )

    def seek(self, frame_index: int) -> bool:
        """Seek to a zero-based frame index."""
        if not self.is_open:
            return False
        target = max(0, int(frame_index))
        ok = bool(self._cap.set(cv2.CAP_PROP_POS_FRAMES, target))
        if ok:
            self._frame_index = target
            self._last_timestamp = None
        return ok

    def read_at(self, frame_index: int) -> CaptureFrame | None:
        """Seek to ``frame_index`` and read that frame."""
        if not self.seek(frame_index):
            return None
        return self.read()

    def read_all(self, max_frames: int | None = None) -> list[CaptureFrame]:
        """Read remaining frames (up to ``max_frames`` if supplied)."""
        frames: list[CaptureFrame] = []
        while True:
            if max_frames is not None and len(frames) >= max_frames:
                break
            frame = self.read()
            if frame is None:
                break
            frames.append(frame)
        return frames

    def analyze_timing(self) -> TimestampDiagnostics:
        """Compute timing diagnostics from timestamps read so far."""
        return analyze_timestamps(self._timestamps, expected_fps=self._capture_fps)

    def close(self) -> None:
        """Release underlying OpenCV VideoCapture handle."""
        if self._cap is not None:
            self._cap.release()

    def __iter__(self) -> Iterator[CaptureFrame]:
        while True:
            frame = self.read()
            if frame is None:
                break
            yield frame

    def __enter__(self) -> VideoReader:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


class ImageSequenceReader:
    """Reader for a sorted directory or list of still image frames."""

    def __init__(
        self,
        source: str | Path | Sequence[str | Path],
        *,
        fps: float = 30.0,
        capture_fps: float | None = None,
        is_synthetic: bool = False,
    ) -> None:
        if fps <= 0:
            raise ValueError(f"fps must be > 0, got {fps}")
        if capture_fps is not None and capture_fps <= 0:
            raise ValueError(f"capture_fps must be > 0, got {capture_fps}")

        if isinstance(source, (str, Path)):
            directory = Path(source)
            if not directory.is_dir():
                raise CaptureError(f"Image sequence directory not found: {directory}")
            paths = sorted(
                p for p in directory.iterdir()
                if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            )
            self._root: Path | None = directory
        else:
            paths = [Path(p) for p in source]
            self._root = paths[0].parent if paths else None

        if not paths:
            raise CaptureError(f"No supported images found in sequence: {source}")

        self._paths = paths
        self._playback_fps = float(fps)
        self._capture_fps = float(capture_fps) if capture_fps is not None else float(fps)
        self._slow_motion_factor = self._capture_fps / self._playback_fps
        self._is_synthetic = bool(is_synthetic)
        self._frame_index = 0
        self._is_open = True
        self._timestamps: list[float] = []

        first = cv2.imread(str(self._paths[0]), cv2.IMREAD_COLOR)
        if first is None:
            raise CaptureError(f"Failed to decode first image: {self._paths[0]}")
        self._height, self._width = first.shape[:2]

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def frame_count(self) -> int:
        return len(self._paths)

    @property
    def playback_fps(self) -> float:
        return self._playback_fps

    @property
    def capture_fps(self) -> float:
        return self._capture_fps

    @property
    def effective_fps(self) -> float:
        return self._capture_fps

    @property
    def slow_motion_factor(self) -> float:
        return self._slow_motion_factor

    @property
    def is_open(self) -> bool:
        return self._is_open

    @property
    def timestamps(self) -> list[float]:
        return list(self._timestamps)

    def read(self) -> CaptureFrame | None:
        if not self._is_open or self._frame_index >= len(self._paths):
            return None
        path = self._paths[self._frame_index]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise CaptureError(f"Failed to decode image frame: {path}")

        idx = self._frame_index
        timestamp = idx / self._capture_fps
        self._timestamps.append(timestamp)
        self._frame_index += 1

        return CaptureFrame(
            frame_index=idx,
            timestamp=timestamp,
            image=image,
            source_type=FrameSourceType.SYNTHETIC if self._is_synthetic else FrameSourceType.IMAGE_SEQUENCE,
            is_synthetic=self._is_synthetic,
            metadata={
                "path": str(path),
                "playback_fps": self._playback_fps,
                "capture_fps": self._capture_fps,
                "slow_motion_factor": self._slow_motion_factor,
            },
        )

    def seek(self, frame_index: int) -> bool:
        if not self._is_open:
            return False
        target = int(frame_index)
        if 0 <= target <= len(self._paths):
            self._frame_index = target
            return True
        return False

    def read_at(self, frame_index: int) -> CaptureFrame | None:
        if frame_index < 0 or frame_index >= len(self._paths):
            return None
        if not self.seek(frame_index):
            return None
        return self.read()

    def analyze_timing(self) -> TimestampDiagnostics:
        return analyze_timestamps(self._timestamps, expected_fps=self._capture_fps)

    def close(self) -> None:
        self._is_open = False

    def __iter__(self) -> Iterator[CaptureFrame]:
        while True:
            frame = self.read()
            if frame is None:
                break
            yield frame

    def __enter__(self) -> ImageSequenceReader:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


def open_media_reader(
    path: str | Path,
    *,
    fps: float = 30.0,
    capture_fps: float | None = None,
    slow_motion_factor: float | None = None,
    is_synthetic: bool = False,
) -> VideoReader | ImageSequenceReader:
    """Open either a ``VideoReader`` or ``ImageSequenceReader`` based on path."""
    target = Path(path)
    if target.is_dir():
        return ImageSequenceReader(
            target,
            fps=fps,
            capture_fps=capture_fps,
            is_synthetic=is_synthetic,
        )
    return VideoReader(
        target,
        capture_fps=capture_fps,
        slow_motion_factor=slow_motion_factor,
        is_synthetic=is_synthetic,
    )

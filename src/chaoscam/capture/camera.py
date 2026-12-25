"""Camera enumeration and live background worker acquisition."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

import cv2

from chaoscam.capture.frame_buffer import FrameRingBuffer
from chaoscam.capture.timestamps import analyze_timestamps, monotonic_time
from chaoscam.contracts import CaptureFrame, FrameSourceType, TimestampDiagnostics
from chaoscam.core.exceptions import CaptureError
from chaoscam.core.logging import get_logger

logger = get_logger("capture.camera")


class AcquisitionMode(str, Enum):
    """Live camera buffering strategy."""

    LIVE = "live"          # Small ring buffer, drop oldest to minimize latency
    RESEARCH = "research"  # Deeper buffer, retain frames for full-rate capture


@dataclass(frozen=True)
class CameraInfo:
    """Metadata describing an enumerated camera device."""

    index: int
    name: str
    backend: str
    width: int
    height: int
    fps: float
    is_available: bool = True


@dataclass
class CameraControls:
    """Snapshot of camera hardware control values and backend capabilities."""

    exposure: float | None = None
    gain: float | None = None
    auto_exposure: float | None = None
    fps: float | None = None
    supported_controls: list[str] = field(default_factory=list)


def enumerate_cameras(max_index: int = 8) -> list[CameraInfo]:
    """Probe camera indices ``0..max_index-1`` and return available devices.

    Handles missing hardware and backend errors gracefully without raising.
    """
    devices: list[CameraInfo] = []
    for idx in range(max(0, int(max_index))):
        cap = None
        try:
            cap = cv2.VideoCapture(idx)
            if not cap.isOpened():
                continue
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            backend = ""
            try:
                backend = str(cap.getBackendName())
            except Exception:
                backend = "unknown"
            devices.append(
                CameraInfo(
                    index=idx,
                    name=f"Camera {idx}",
                    backend=backend,
                    width=width,
                    height=height,
                    fps=fps,
                    is_available=True,
                )
            )
        except Exception as exc:  # pragma: no cover - hardware dependent
            logger.debug("Camera probe failed for index %d: %s", idx, exc)
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
    return devices


class CameraCapture:
    """Thread-backed live camera acquisition with LIVE and RESEARCH modes.

    Raises ``CaptureError`` gracefully when camera hardware is unavailable.
    Only exposes manual camera controls reported as supported by the backend.
    """

    def __init__(
        self,
        camera_index: int = 0,
        *,
        mode: AcquisitionMode = AcquisitionMode.LIVE,
        buffer_size: int | None = None,
        target_fps: float | None = None,
        width: int | None = None,
        height: int | None = None,
        on_frame: Callable[[CaptureFrame], None] | None = None,
    ) -> None:
        self._camera_index = int(camera_index)
        self._mode = AcquisitionMode(mode)
        default_size = 8 if self._mode == AcquisitionMode.LIVE else 256
        self._buffer = FrameRingBuffer(capacity=buffer_size or default_size)
        self._target_fps = float(target_fps) if target_fps is not None else None
        self._requested_width = width
        self._requested_height = height
        self._on_frame = on_frame

        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._running = False
        self._frame_index = 0
        self._origin_time: float = 0.0
        self._timestamps: list[float] = []
        self._ts_lock = threading.Lock()
        self._supported_controls: list[str] = []
        self._last_error: str | None = None

    @property
    def camera_index(self) -> int:
        return self._camera_index

    @property
    def mode(self) -> AcquisitionMode:
        return self._mode

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def dropped_frames(self) -> int:
        return self._buffer.dropped_count

    @property
    def supported_controls(self) -> list[str]:
        return list(self._supported_controls)

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def _probe_controls(self) -> list[str]:
        if not self.is_open or self._cap is None:
            return []
        supported: list[str] = []
        control_props = (
            ("exposure", cv2.CAP_PROP_EXPOSURE),
            ("gain", cv2.CAP_PROP_GAIN),
            ("auto_exposure", cv2.CAP_PROP_AUTO_EXPOSURE),
            ("fps", cv2.CAP_PROP_FPS),
        )
        for name, prop in control_props:
            try:
                val = self._cap.get(prop)
                if val is not None and val >= -1e6:
                    # OpenCV typically returns -1.0 when a property is unsupported.
                    if name == "fps":
                        if val > 0:
                            supported.append(name)
                    elif val != -1.0:
                        supported.append(name)
            except Exception:
                continue
        return supported

    def open(self) -> None:
        """Open camera hardware or raise ``CaptureError`` if unavailable."""
        if self.is_open:
            return
        try:
            cap = cv2.VideoCapture(self._camera_index)
        except Exception as exc:
            self._last_error = str(exc)
            raise CaptureError(f"Failed to open camera {self._camera_index}: {exc}") from exc

        if not cap.isOpened():
            try:
                cap.release()
            except Exception:
                pass
            self._last_error = f"Camera {self._camera_index} unavailable"
            raise CaptureError(
                f"Camera index {self._camera_index} is unavailable or could not be opened."
            )

        if self._requested_width is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self._requested_width))
        if self._requested_height is not None:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self._requested_height))
        if self._target_fps is not None:
            cap.set(cv2.CAP_PROP_FPS, float(self._target_fps))

        self._cap = cap
        self._supported_controls = self._probe_controls()
        self._last_error = None

    def get_controls(self) -> CameraControls:
        """Return current values for supported camera controls."""
        if not self.is_open or self._cap is None:
            return CameraControls(supported_controls=[])

        def _get_if_supported(name: str, prop: int) -> float | None:
            if name not in self._supported_controls:
                return None
            return float(self._cap.get(prop)) if self._cap is not None else None

        return CameraControls(
            exposure=_get_if_supported("exposure", cv2.CAP_PROP_EXPOSURE),
            gain=_get_if_supported("gain", cv2.CAP_PROP_GAIN),
            auto_exposure=_get_if_supported("auto_exposure", cv2.CAP_PROP_AUTO_EXPOSURE),
            fps=_get_if_supported("fps", cv2.CAP_PROP_FPS),
            supported_controls=list(self._supported_controls),
        )

    def _set_control(self, name: str, prop: int, value: float) -> bool:
        if not self.is_open or self._cap is None or name not in self._supported_controls:
            return False
        return bool(self._cap.set(prop, float(value)))

    def set_exposure(self, value: float) -> bool:
        return self._set_control("exposure", cv2.CAP_PROP_EXPOSURE, value)

    def set_gain(self, value: float) -> bool:
        return self._set_control("gain", cv2.CAP_PROP_GAIN, value)

    def set_auto_exposure(self, value: float) -> bool:
        return self._set_control("auto_exposure", cv2.CAP_PROP_AUTO_EXPOSURE, value)

    def set_fps(self, value: float) -> bool:
        if self._set_control("fps", cv2.CAP_PROP_FPS, value):
            self._target_fps = float(value)
            return True
        return False

    def start(self) -> None:
        """Start background acquisition worker thread."""
        if self._running:
            return
        if not self.is_open:
            self.open()
        self._stop_event.clear()
        self._frame_index = 0
        self._origin_time = monotonic_time()
        with self._ts_lock:
            self._timestamps.clear()
        self._buffer.clear()
        self._running = True
        self._thread = threading.Thread(
            target=self._worker_loop,
            name=f"chaoscam-camera-{self._camera_index}",
            daemon=True,
        )
        self._thread.start()

    def _worker_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                if self._cap is None or not self._cap.isOpened():
                    self._last_error = "Camera disconnected during acquisition."
                    break
                ok, image = self._cap.read()
                now = monotonic_time()
                if not ok or image is None:
                    self._last_error = "Camera failed to return a frame."
                    break

                t_rel = now - self._origin_time
                frame = CaptureFrame(
                    frame_index=self._frame_index,
                    timestamp=t_rel,
                    image=image,
                    source_type=FrameSourceType.CAMERA,
                    is_synthetic=False,
                    metadata={
                        "camera_index": self._camera_index,
                        "mode": self._mode.value,
                        "monotonic_abs": now,
                    },
                )
                self._frame_index += 1
                with self._ts_lock:
                    self._timestamps.append(t_rel)
                self._buffer.push(frame)
                if self._on_frame is not None:
                    try:
                        self._on_frame(frame)
                    except Exception as exc:
                        logger.warning("Camera frame callback error: %s", exc)
        finally:
            self._running = False

    def read(self) -> CaptureFrame | None:
        """Read next frame from the ring buffer without blocking."""
        if self._mode == AcquisitionMode.LIVE:
            return self._buffer.pop_latest(clear_older=True)
        return self._buffer.pop_oldest()

    def wait_for_frame(self, timeout: float = 1.0) -> CaptureFrame | None:
        """Wait for a frame from the acquisition buffer."""
        latest = self._mode == AcquisitionMode.LIVE
        return self._buffer.wait_for_frame(timeout=timeout, latest=latest)

    def get_timestamp_diagnostics(self) -> TimestampDiagnostics:
        """Return timing diagnostics computed across acquired frames."""
        with self._ts_lock:
            ts_copy = list(self._timestamps)
        return analyze_timestamps(ts_copy, expected_fps=self._target_fps)

    def stop(self, timeout: float = 2.0) -> None:
        """Stop the background worker thread."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._thread = None
        self._running = False

    def close(self) -> None:
        """Stop capture and release camera device."""
        self.stop()
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def __enter__(self) -> CameraCapture:
        self.open()
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

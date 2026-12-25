"""Bounded thread-safe ring buffer for low-latency live frame acquisition."""

from __future__ import annotations

import threading
from collections import deque

from chaoscam.contracts import CaptureFrame


class FrameRingBuffer:
    """Thread-safe bounded ring buffer that overwrites oldest frames when full.

    Suitable for live low-latency acquisition where consumers generally want
    the freshest frame without accumulating unbounded memory or latency.
    """

    def __init__(self, capacity: int = 32) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        self._capacity = int(capacity)
        self._buffer: deque[CaptureFrame] = deque(maxlen=self._capacity)
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._dropped_count = 0
        self._total_pushed = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._buffer)

    @property
    def is_empty(self) -> bool:
        with self._lock:
            return len(self._buffer) == 0

    @property
    def is_full(self) -> bool:
        with self._lock:
            return len(self._buffer) >= self._capacity

    @property
    def dropped_count(self) -> int:
        """Number of unread frames evicted because the buffer reached capacity."""
        with self._lock:
            return self._dropped_count

    @property
    def total_pushed(self) -> int:
        with self._lock:
            return self._total_pushed

    def push(self, frame: CaptureFrame) -> None:
        """Push a new frame, evicting the oldest frame if at capacity."""
        with self._not_empty:
            if len(self._buffer) >= self._capacity:
                self._dropped_count += 1
            self._buffer.append(frame)
            self._total_pushed += 1
            self._not_empty.notify()

    def pop_latest(self, clear_older: bool = True) -> CaptureFrame | None:
        """Pop the newest frame. If clear_older is True, discards stale queued frames."""
        with self._lock:
            if not self._buffer:
                return None
            frame = self._buffer.pop()
            if clear_older and self._buffer:
                self._dropped_count += len(self._buffer)
                self._buffer.clear()
            return frame

    def pop_oldest(self) -> CaptureFrame | None:
        """Pop the oldest frame in FIFO order."""
        with self._lock:
            if not self._buffer:
                return None
            return self._buffer.popleft()

    def peek_latest(self) -> CaptureFrame | None:
        """Return the newest frame without removing it."""
        with self._lock:
            return self._buffer[-1] if self._buffer else None

    def wait_for_frame(self, timeout: float = 1.0, latest: bool = True) -> CaptureFrame | None:
        """Block until a frame is available or timeout (seconds) expires."""
        with self._not_empty:
            if not self._buffer:
                self._not_empty.wait(timeout=timeout)
            if not self._buffer:
                return None
            if latest:
                frame = self._buffer.pop()
                if self._buffer:
                    self._dropped_count += len(self._buffer)
                    self._buffer.clear()
                return frame
            return self._buffer.popleft()

    def clear(self) -> None:
        """Remove all buffered frames."""
        with self._lock:
            self._buffer.clear()

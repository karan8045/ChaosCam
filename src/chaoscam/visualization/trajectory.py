"""Trajectory trail ring buffer and alpha-gradient segment builder."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TrailSegment:
    """Single drawable line segment with normalized age alpha in [0, 1]."""

    x0: float
    y0: float
    x1: float
    y1: float
    alpha: float
    age_frac: float  # 0.0 = oldest, 1.0 = newest


class TrajectoryTrail:
    """Fixed-capacity ring buffer storing (x, y) physical positions in meters."""

    def __init__(self, maxlen: int = 360) -> None:
        if maxlen < 2:
            raise ValueError(f"maxlen must be >= 2, got {maxlen}")
        self._maxlen = int(maxlen)
        self._points: deque[tuple[float, float]] = deque(maxlen=self._maxlen)

    @property
    def maxlen(self) -> int:
        return self._maxlen

    def set_maxlen(self, maxlen: int) -> None:
        if maxlen < 2:
            raise ValueError(f"maxlen must be >= 2, got {maxlen}")
        if maxlen == self._maxlen:
            return
        self._maxlen = int(maxlen)
        self._points = deque(self._points, maxlen=self._maxlen)

    def append(self, x: float, y: float) -> None:
        if np.isfinite(x) and np.isfinite(y):
            self._points.append((float(x), float(y)))

    def extend(self, xy: np.ndarray) -> None:
        arr = np.asarray(xy, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"Expected array of shape (N, 2), got {arr.shape}")
        for row in arr:
            if np.isfinite(row[0]) and np.isfinite(row[1]):
                self._points.append((float(row[0]), float(row[1])))

    def clear(self) -> None:
        self._points.clear()

    def __len__(self) -> int:
        return len(self._points)

    def as_array(self) -> np.ndarray:
        if not self._points:
            return np.empty((0, 2), dtype=np.float64)
        return np.asarray(self._points, dtype=np.float64)

    def build_segments(
        self,
        *,
        min_alpha: float = 0.04,
        max_alpha: float = 0.92,
        gamma: float = 1.6,
        bins: int = 24,
    ) -> list[tuple[np.ndarray, float]]:
        """Group consecutive points into alpha-graded polyline chunks for fast rendering.

        Returns a list of ``(points_Nx2, alpha)`` ordered from oldest to newest.
        """
        pts = self.as_array()
        n = pts.shape[0]
        if n < 2:
            return []
        num_bins = max(1, min(int(bins), n - 1))
        edges = np.linspace(0, n - 1, num_bins + 1, dtype=int)
        chunks: list[tuple[np.ndarray, float]] = []
        for idx in range(num_bins):
            i0 = int(edges[idx])
            i1 = int(edges[idx + 1]) + 1
            if i1 - i0 < 2:
                continue
            age_frac = (idx + 0.5) / num_bins
            alpha = min_alpha + (max_alpha - min_alpha) * (age_frac ** gamma)
            chunks.append((pts[i0:i1], float(np.clip(alpha, 0.0, 1.0))))
        return chunks

    def iter_segments(self, *, gamma: float = 1.6) -> list[TrailSegment]:
        """Return individual consecutive TrailSegment objects (oldest -> newest)."""
        pts = self.as_array()
        n = pts.shape[0]
        if n < 2:
            return []
        denom = float(max(1, n - 1))
        segments: list[TrailSegment] = []
        for i in range(n - 1):
            frac = (i + 1) / denom
            alpha = float(np.clip(frac ** gamma, 0.02, 1.0))
            segments.append(
                TrailSegment(
                    x0=float(pts[i, 0]),
                    y0=float(pts[i, 1]),
                    x1=float(pts[i + 1, 0]),
                    y1=float(pts[i + 1, 1]),
                    alpha=alpha,
                    age_frac=frac,
                )
            )
        return segments

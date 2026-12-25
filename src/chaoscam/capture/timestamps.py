"""Monotonic clock utilities and frame timestamp diagnostics."""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np

from chaoscam.contracts import TimestampDiagnostics


def monotonic_time() -> float:
    """Return current monotonic clock reading in seconds."""
    return time.monotonic()


class MonotonicClock:
    """Relative monotonic timer anchored at creation or explicit reset."""

    def __init__(self) -> None:
        self._origin: float = time.monotonic()

    def reset(self) -> float:
        """Reset origin to now and return the new origin value."""
        self._origin = time.monotonic()
        return self._origin

    def elapsed(self) -> float:
        """Seconds elapsed since origin."""
        return time.monotonic() - self._origin

    @staticmethod
    def now() -> float:
        """Absolute monotonic clock timestamp in seconds."""
        return time.monotonic()


def analyze_timestamps(
    timestamps: Sequence[float] | np.ndarray,
    expected_fps: float | None = None,
    *,
    vfr_cv_threshold: float = 0.05,
    vfr_jitter_threshold_ms: float = 1.5,
    duplicate_eps_s: float = 1e-6,
) -> TimestampDiagnostics:
    """Analyze frame timestamps for rate, jitter, drops, duplicates, and VFR.

    Parameters
    ----------
    timestamps:
        Monotonic or presentation timestamps in seconds.
    expected_fps:
        Nominal acquisition frame rate in Hz. When omitted, estimated robustly
        from the median positive inter-frame interval.
    vfr_cv_threshold:
        Minimum coefficient of variation (std_dt / mean_dt) on positive
        intervals to classify a stream as variable frame rate (VFR).
    vfr_jitter_threshold_ms:
        Minimum jitter in milliseconds on positive intervals to classify a
        stream as VFR (prevents false positives on ultra-high-FPS streams).
    duplicate_eps_s:
        Intervals <= this value (in seconds) count as duplicate timestamps.
    """
    ts = np.asarray(timestamps, dtype=np.float64).ravel()
    frame_count = int(ts.size)
    if frame_count < 2:
        return TimestampDiagnostics(
            frame_count=frame_count,
            duration_s=0.0,
            mean_fps=0.0,
            std_dt_s=0.0,
            min_dt_s=0.0,
            max_dt_s=0.0,
            jitter_ms=0.0,
            dropped_frames=0,
            duplicate_frames=0,
            is_vfr=False,
        )

    dts = np.diff(ts)
    duration_s = float(ts[-1] - ts[0])
    duplicate_mask = dts <= duplicate_eps_s
    duplicate_frames = int(np.sum(duplicate_mask))
    pos_dts = dts[~duplicate_mask]

    std_dt_s = float(np.std(dts))
    min_dt_s = float(np.min(dts))
    max_dt_s = float(np.max(dts))
    jitter_ms = std_dt_s * 1000.0

    if pos_dts.size == 0:
        return TimestampDiagnostics(
            frame_count=frame_count,
            duration_s=max(0.0, duration_s),
            mean_fps=0.0,
            std_dt_s=std_dt_s,
            min_dt_s=min_dt_s,
            max_dt_s=max_dt_s,
            jitter_ms=jitter_ms,
            dropped_frames=0,
            duplicate_frames=duplicate_frames,
            is_vfr=False,
        )

    mean_pos_dt = float(np.mean(pos_dts))
    mean_fps = 1.0 / mean_pos_dt if mean_pos_dt > 0.0 else 0.0

    if expected_fps is not None and expected_fps > 0.0:
        nominal_dt = 1.0 / float(expected_fps)
    else:
        nominal_dt = float(np.median(pos_dts))

    dropped_frames = 0
    if nominal_dt > 0.0:
        for dt in pos_dts:
            if dt > 1.5 * nominal_dt:
                dropped_frames += max(0, int(round(float(dt) / nominal_dt)) - 1)

    pos_std = float(np.std(pos_dts))
    pos_cv = pos_std / mean_pos_dt if mean_pos_dt > 0.0 else 0.0
    pos_jitter_ms = pos_std * 1000.0
    is_vfr = bool(
        pos_dts.size >= 2
        and pos_cv > vfr_cv_threshold
        and pos_jitter_ms > vfr_jitter_threshold_ms
    )

    return TimestampDiagnostics(
        frame_count=frame_count,
        duration_s=max(0.0, duration_s),
        mean_fps=mean_fps,
        std_dt_s=std_dt_s,
        min_dt_s=min_dt_s,
        max_dt_s=max_dt_s,
        jitter_ms=jitter_ms,
        dropped_frames=dropped_frames,
        duplicate_frames=duplicate_frames,
        is_vfr=is_vfr,
    )

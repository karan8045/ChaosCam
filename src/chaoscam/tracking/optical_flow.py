"""Lucas-Kanade pyramidal optical flow fallback tracker."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import cv2
import numpy as np

from chaoscam.contracts import MarkerID


@dataclass(frozen=True)
class FlowResult:
    """Result of tracking a single marker via optical flow."""

    x_px: float
    y_px: float
    status_ok: bool
    fb_error_px: float
    patch_corr: float
    confidence: float


def _extract_patch(gray: np.ndarray, cx: float, cy: float, half_size: int) -> np.ndarray | None:
    """Extract a square grayscale patch centered at ``(cx, cy)`` or None if out of bounds."""
    h, w = gray.shape[:2]
    size = 2 * half_size + 1
    if cx < half_size or cy < half_size or cx >= w - half_size or cy >= h - half_size:
        return None
    patch = cv2.getRectSubPix(gray, (size, size), (float(cx), float(cy)))
    return patch.astype(np.float64)


def _patch_ncc(p1: np.ndarray, p2: np.ndarray) -> float:
    """Zero-mean normalized cross-correlation between two patches in [-1, 1]."""
    std1 = float(np.std(p1))
    std2 = float(np.std(p2))
    if std1 < 1e-3 or std2 < 1e-3:
        return 0.0
    a = p1 - float(np.mean(p1))
    b = p2 - float(np.mean(p2))
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-9:
        return 0.0
    return float(np.clip(np.sum(a * b) / denom, -1.0, 1.0))


class OpticalFlowTracker:
    """Pyramidal Lucas-Kanade fallback with forward-backward and patch consistency checks.

    Never fabricates lost points: returns ``status_ok=False`` and NaN coordinates
    when flow fails, leaves frame bounds, fails forward-backward consistency, or
    fails local patch correlation (e.g. during complete occlusion).
    """

    def __init__(
        self,
        *,
        win_size: tuple[int, int] = (21, 21),
        max_level: int = 3,
        max_fb_error_px: float = 2.0,
        min_patch_corr: float = 0.5,
        patch_half_size: int | None = None,
        max_displacement_px: float = 150.0,
    ) -> None:
        self._lk_params = dict(
            winSize=win_size,
            maxLevel=max_level,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        self._max_fb_error_px = float(max_fb_error_px)
        self._min_patch_corr = float(min_patch_corr)
        # Ensure the NCC patch spans beyond a typical solid marker disc so edges are included.
        self._patch_half_size = (
            int(patch_half_size)
            if patch_half_size is not None
            else max(15, max(win_size) // 2 + 4)
        )
        self._max_displacement_px = float(max_displacement_px)

    def track_points(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        points: Mapping[MarkerID, tuple[float, float]],
    ) -> dict[MarkerID, FlowResult]:
        """Track a mapping of ``MarkerID -> (x_px, y_px)`` from ``prev_gray`` to ``curr_gray``."""
        results: dict[MarkerID, FlowResult] = {}
        if not points:
            return results

        if prev_gray.ndim != 2:
            prev_gray = cv2.cvtColor(prev_gray, cv2.COLOR_BGR2GRAY)
        if curr_gray.ndim != 2:
            curr_gray = cv2.cvtColor(curr_gray, cv2.COLOR_BGR2GRAY)

        h, w = curr_gray.shape[:2]
        marker_ids = list(points.keys())
        p0 = np.array([[points[m][0], points[m][1]] for m in marker_ids], dtype=np.float32).reshape(-1, 1, 2)

        p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, p0, None, **self._lk_params)
        if p1 is None or st_fwd is None:
            for mid in marker_ids:
                results[mid] = FlowResult(float("nan"), float("nan"), False, float("inf"), 0.0, 0.0)
            return results

        p0r, st_bwd, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, p1, None, **self._lk_params)

        for i, mid in enumerate(marker_ids):
            fwd_ok = int(st_fwd[i, 0]) == 1
            bwd_ok = st_bwd is not None and int(st_bwd[i, 0]) == 1
            nx, ny = float(p1[i, 0, 0]), float(p1[i, 0, 1])
            ox, oy = float(p0[i, 0, 0]), float(p0[i, 0, 1])

            if not (fwd_ok and bwd_ok and math.isfinite(nx) and math.isfinite(ny)):
                results[mid] = FlowResult(float("nan"), float("nan"), False, float("inf"), 0.0, 0.0)
                continue

            if nx < 0.0 or nx >= w or ny < 0.0 or ny >= h:
                results[mid] = FlowResult(float("nan"), float("nan"), False, float("inf"), 0.0, 0.0)
                continue

            disp = math.hypot(nx - ox, ny - oy)
            if disp > self._max_displacement_px:
                results[mid] = FlowResult(float("nan"), float("nan"), False, float("inf"), 0.0, 0.0)
                continue

            fb_err = float(
                math.hypot(float(p0r[i, 0, 0]) - ox, float(p0r[i, 0, 1]) - oy)
                if p0r is not None
                else float("inf")
            )
            if fb_err > self._max_fb_error_px:
                results[mid] = FlowResult(float("nan"), float("nan"), False, fb_err, 0.0, 0.0)
                continue

            # Photometric patch check rejects flat occluded regions where LK drifts silently.
            prev_patch = _extract_patch(prev_gray, ox, oy, self._patch_half_size)
            curr_patch = _extract_patch(curr_gray, nx, ny, self._patch_half_size)
            if prev_patch is not None and curr_patch is not None:
                corr = _patch_ncc(prev_patch, curr_patch)
                if corr < self._min_patch_corr:
                    results[mid] = FlowResult(float("nan"), float("nan"), False, fb_err, corr, 0.0)
                    continue
            else:
                corr = 0.6

            fb_factor = max(0.0, 1.0 - fb_err / max(self._max_fb_error_px, 1e-6))
            corr_factor = max(0.0, min(1.0, corr))
            confidence = float(np.clip(0.5 * fb_factor + 0.5 * corr_factor, 0.1, 0.85))
            results[mid] = FlowResult(
                x_px=nx,
                y_px=ny,
                status_ok=True,
                fb_error_px=fb_err,
                patch_corr=corr,
                confidence=confidence,
            )

        return results

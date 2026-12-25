"""OpenCV BGR camera overlay renderer with strict scientific provenance badges."""

from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np

from chaoscam.contracts.diagnostics import CalibrationData
from chaoscam.contracts.observation import FrameObservation, MarkerID, SampleStatus


def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


# Exact DEFAULT_PALETTE colors in OpenCV BGR order
BGR_BG = _hex_to_bgr("#05070B")
BGR_SURFACE = _hex_to_bgr("#0B1018")
BGR_BORDER = _hex_to_bgr("#233042")
BGR_CYAN = _hex_to_bgr("#00E5FF")
BGR_WHITE = _hex_to_bgr("#F0F6FC")
BGR_GOLD = _hex_to_bgr("#F8C555")
BGR_MAGENTA = _hex_to_bgr("#F472B6")
BGR_GREEN = _hex_to_bgr("#30D99A")
BGR_RED = _hex_to_bgr("#FF5364")
BGR_SECONDARY = _hex_to_bgr("#91A1B5")

MARKER_COLORS_BGR: dict[MarkerID, tuple[int, int, int]] = {
    MarkerID.P0: BGR_CYAN,
    MarkerID.P1: BGR_GREEN,
    MarkerID.P2: BGR_RED,
}


class CameraOverlayRenderer:
    """Draws measured markers, missing badges, digital twin, and forecast paths onto BGR frames."""

    def render(
        self,
        frame_bgr: np.ndarray,
        *,
        observation: FrameObservation | None = None,
        calibration: CalibrationData | None = None,
        estimate_xy: tuple[tuple[float, float], tuple[float, float]] | None = None,
        forecast_xy2: np.ndarray | None = None,
        trail_xy2_px: Sequence[tuple[float, float]] | None = None,
        show_legend: bool = True,
    ) -> np.ndarray:
        """Return a copy of ``frame_bgr`` annotated with scientific overlays."""
        out = frame_bgr.copy()
        h, w = out.shape[:2]

        # 1. History trail (GREEN)
        if trail_xy2_px is not None and len(trail_xy2_px) >= 2:
            pts = np.asarray(trail_xy2_px, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(out, [pts], False, BGR_GREEN, 2, cv2.LINE_AA)

        # 2. Open-loop forecast path (GOLD dashed)
        if forecast_xy2 is not None and calibration is not None and len(forecast_xy2) >= 2:
            fx, fy = calibration.meters_to_pixel(forecast_xy2[:, 0], forecast_xy2[:, 1])
            pts_f = np.column_stack([fx, fy]).astype(np.int32)
            for i in range(0, len(pts_f) - 1, 2):
                p0 = tuple(int(v) for v in pts_f[i])
                p1 = tuple(int(v) for v in pts_f[i + 1])
                cv2.line(out, p0, p1, BGR_GOLD, 2, cv2.LINE_AA)
            if len(pts_f) > 0:
                end = tuple(int(v) for v in pts_f[-1])
                cv2.circle(out, end, 4, BGR_GOLD, -1, cv2.LINE_AA)

        # 3. Digital twin / estimated skeleton (CYAN)
        if estimate_xy is not None and calibration is not None:
            (x1, y1), (x2, y2) = estimate_xy
            px0, py0 = calibration.pivot_px
            px1_a, py1_a = calibration.meters_to_pixel(x1, y1)
            px2_a, py2_a = calibration.meters_to_pixel(x2, y2)
            p0 = (int(round(px0)), int(round(py0)))
            p1 = (int(round(float(px1_a))), int(round(float(py1_a))))
            p2 = (int(round(float(px2_a))), int(round(float(py2_a))))
            cv2.line(out, p0, p1, BGR_CYAN, 2, cv2.LINE_AA)
            cv2.line(out, p1, p2, BGR_CYAN, 2, cv2.LINE_AA)
            cv2.circle(out, p1, 6, BGR_CYAN, 2, cv2.LINE_AA)
            cv2.circle(out, p2, 8, BGR_CYAN, 2, cv2.LINE_AA)

        # 4. Measured markers & MISSING badges
        if observation is not None:
            missing_ids: list[str] = []
            valid_pts: dict[MarkerID, tuple[int, int]] = {}
            for mid in (MarkerID.P0, MarkerID.P1, MarkerID.P2):
                det = observation.get(mid)
                if not det.is_valid() or not (math.isfinite(det.x_px) and math.isfinite(det.y_px)):
                    missing_ids.append(mid.value)
                    continue
                pt = (int(round(det.x_px)), int(round(det.y_px)))
                valid_pts[mid] = pt
                color = MARKER_COLORS_BGR[mid]
                # Confidence ring
                ring_r = max(12, int(round(det.radius_px)) + 6)
                cv2.circle(out, pt, ring_r, color, 1, cv2.LINE_AA)
                if det.confidence > 0.0:
                    sweep = int(round(360.0 * min(1.0, det.confidence)))
                    cv2.ellipse(out, pt, (ring_r + 3, ring_r + 3), -90, 0, sweep, color, 2, cv2.LINE_AA)
                # Center white marker dot (measured/physical)
                core_color = BGR_WHITE if det.status == SampleStatus.MEASURED else BGR_MAGENTA
                cv2.circle(out, pt, 4, core_color, -1, cv2.LINE_AA)
                tag = f"{mid.value} {int(det.confidence * 100)}%"
                cv2.putText(
                    out,
                    tag,
                    (pt[0] + ring_r + 6, pt[1] + 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    BGR_WHITE,
                    1,
                    cv2.LINE_AA,
                )

            # Measured arm segments only between genuinely valid markers
            if MarkerID.P0 in valid_pts and MarkerID.P1 in valid_pts:
                cv2.line(out, valid_pts[MarkerID.P0], valid_pts[MarkerID.P1], BGR_WHITE, 2, cv2.LINE_AA)
            if MarkerID.P1 in valid_pts and MarkerID.P2 in valid_pts:
                cv2.line(out, valid_pts[MarkerID.P1], valid_pts[MarkerID.P2], BGR_WHITE, 2, cv2.LINE_AA)

            # Explicit MISSING badges (never silently interpolated)
            if missing_ids:
                badge_text = "MISSING: " + ", ".join(missing_ids)
                (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
                bx, by = w - tw - 28, 16
                cv2.rectangle(out, (bx, by), (bx + tw + 16, by + th + 12), BGR_SURFACE, -1)
                cv2.rectangle(out, (bx, by), (bx + tw + 16, by + th + 12), BGR_RED, 1)
                cv2.putText(
                    out,
                    badge_text,
                    (bx + 8, by + th + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    BGR_RED,
                    1,
                    cv2.LINE_AA,
                )

            if observation.is_synthetic:
                cv2.putText(
                    out,
                    "SYNTHETIC FEED",
                    (16, h - 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    BGR_MAGENTA,
                    1,
                    cv2.LINE_AA,
                )

        if show_legend:
            self._draw_legend(out)
        return out

    def _draw_legend(self, img: np.ndarray) -> None:
        items = [
            (BGR_WHITE, "MEASURED"),
            (BGR_CYAN, "ESTIMATE"),
            (BGR_GOLD, "FORECAST"),
            (BGR_GREEN, "TRAIL"),
            (BGR_RED, "MISSING/ERR"),
        ]
        x, y = 14, 16
        box_w = 132
        box_h = len(items) * 18 + 12
        overlay = img.copy()
        cv2.rectangle(overlay, (x, y), (x + box_w, y + box_h), BGR_SURFACE, -1)
        cv2.addWeighted(overlay, 0.78, img, 0.22, 0, img)
        cv2.rectangle(img, (x, y), (x + box_w, y + box_h), BGR_BORDER, 1)
        for idx, (color, label) in enumerate(items):
            cy = y + 16 + idx * 18
            cv2.circle(img, (x + 12, cy - 3), 4, color, -1, cv2.LINE_AA)
            cv2.putText(
                img,
                label,
                (x + 24, cy + 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                BGR_SECONDARY,
                1,
                cv2.LINE_AA,
            )

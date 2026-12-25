"""Side-by-side MP4 video exporter using OpenCV.

Renders an original/synthetic camera panel alongside a dark-theme physics
simulation overlay, a synchronized bottom error/progress bar, and a HUD strip
displaying timestamps and measured/simulated metrics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from chaoscam.contracts.diagnostics import CalibrationData, EnergyReport, LyapunovResult
from chaoscam.contracts.forecast import Forecast, ForecastErrorSummary
from chaoscam.contracts.observation import FrameObservation, MarkerID, SampleStatus
from chaoscam.contracts.physical_state import Trajectory
from chaoscam.core.exceptions import StorageError

_BG_BGR = (11, 7, 5)          # #05070B
_SURFACE_BGR = (24, 16, 11)   # #0B1018
_BORDER_BGR = (66, 48, 35)    # #233042
_CYAN_BGR = (255, 229, 0)     # #00E5FF
_WHITE_BGR = (252, 246, 240)  # #F0F6FC
_GOLD_BGR = (85, 197, 248)    # #F8C555
_MAGENTA_BGR = (182, 114, 244)  # #F472B6
_GREEN_BGR = (154, 217, 48)   # #30D99A
_RED_BGR = (100, 83, 255)     # #FF5364
_MUTED_BGR = (181, 161, 145)  # #91A1B5

_MARKER_BGR = {
    MarkerID.P0: (255, 130, 50),
    MarkerID.P1: (100, 220, 80),
    MarkerID.P2: (90, 90, 255),
}


def _interp_state(timestamps: np.ndarray, values: np.ndarray, t: float) -> np.ndarray | None:
    if timestamps.size == 0 or values.size == 0:
        return None
    if t < float(timestamps[0]) or t > float(timestamps[-1]):
        return None
    if values.ndim == 1:
        return np.array([float(np.interp(t, timestamps, values))], dtype=np.float64)
    out = np.empty(values.shape[1], dtype=np.float64)
    for col in range(values.shape[1]):
        out[col] = float(np.interp(t, timestamps, values[:, col]))
    return out


def _derive_fps(timestamps: Sequence[float], explicit_fps: float | None) -> float:
    if explicit_fps is not None:
        if explicit_fps <= 0.0:
            raise StorageError(f"Video FPS must be positive, got {explicit_fps}")
        return float(explicit_fps)
    arr = np.asarray(timestamps, dtype=np.float64)
    if arr.size >= 2:
        dts = np.diff(arr)
        pos = dts[dts > 0.0]
        if pos.size > 0:
            return float(np.clip(1.0 / np.median(pos), 1.0, 120.0))
    return 30.0


def _open_writer(
    output_path: Path,
    width: int,
    height: int,
    fps: float,
    codec_candidates: Sequence[str],
) -> tuple[cv2.VideoWriter, str]:
    for codec in codec_candidates:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        if writer.isOpened():
            return writer, codec
        writer.release()
    raise StorageError(
        f"Could not open OpenCV VideoWriter for {output_path} with codecs {list(codec_candidates)}"
    )


def _draw_observed_panel(
    panel: np.ndarray,
    frame_img: np.ndarray | None,
    obs: FrameObservation | None,
    calibration: CalibrationData | None,
    is_synthetic: bool,
) -> None:
    ph, pw = panel.shape[:2]
    if frame_img is not None:
        resized = cv2.resize(frame_img, (pw, ph), interpolation=cv2.INTER_AREA)
        if resized.ndim == 2:
            resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
        panel[:] = resized
        sx = pw / float(frame_img.shape[1])
        sy = ph / float(frame_img.shape[0])
    else:
        panel[:] = _SURFACE_BGR
        cv2.line(panel, (pw // 2, 0), (pw // 2, ph), _BORDER_BGR, 1)
        cv2.line(panel, (0, ph // 2), (pw, ph // 2), _BORDER_BGR, 1)
        if calibration is not None:
            sx = pw / float(max(calibration.image_size[0], 1))
            sy = ph / float(max(calibration.image_size[1], 1))
        else:
            sx, sy = 1.0, 1.0

    label = "SYNTHETIC SOURCE" if is_synthetic else "OBSERVED / CAMERA"
    cv2.putText(panel, label, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, _CYAN_BGR, 1, cv2.LINE_AA)

    if obs is None:
        if frame_img is None:
            cv2.putText(
                panel,
                "No video frame / observation",
                (12, ph // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                _MUTED_BGR,
                1,
                cv2.LINE_AA,
            )
        return

    pts_px: dict[MarkerID, tuple[int, int]] = {}
    for mid in (MarkerID.P0, MarkerID.P1, MarkerID.P2):
        det = obs.get(mid)
        if det.is_valid() and np.isfinite(det.x_px) and np.isfinite(det.y_px):
            px = int(round(det.x_px * sx))
            py = int(round(det.y_px * sy))
            pts_px[mid] = (px, py)
            color = _MARKER_BGR[mid]
            if det.status == SampleStatus.MISSING:
                continue
            cv2.circle(panel, (px, py), 7, color, -1, cv2.LINE_AA)
            cv2.putText(
                panel,
                f"{mid.value}:{det.status.value[:3].upper()}",
                (px + 9, py - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                _WHITE_BGR,
                1,
                cv2.LINE_AA,
            )
    if MarkerID.P0 in pts_px and MarkerID.P1 in pts_px:
        cv2.line(panel, pts_px[MarkerID.P0], pts_px[MarkerID.P1], _WHITE_BGR, 2, cv2.LINE_AA)
    if MarkerID.P1 in pts_px and MarkerID.P2 in pts_px:
        cv2.line(panel, pts_px[MarkerID.P1], pts_px[MarkerID.P2], _WHITE_BGR, 2, cv2.LINE_AA)


def _world_to_sim_px(
    x_m: float,
    y_m: float,
    panel_w: int,
    panel_h: int,
    total_len_m: float,
) -> tuple[int, int]:
    scale = (min(panel_w, panel_h) * 0.40) / max(total_len_m, 1e-6)
    cx = panel_w // 2
    cy = int(panel_h * 0.46)
    return int(round(cx + x_m * scale)), int(round(cy - y_m * scale))


def _draw_sim_panel(
    panel: np.ndarray,
    trajectory: Trajectory,
    t: float,
    trail_pts: list[tuple[int, int]],
    forecast: Forecast | None,
) -> None:
    ph, pw = panel.shape[:2]
    panel[:] = _SURFACE_BGR
    total_len = trajectory.params.L1 + trajectory.params.L2
    p0 = _world_to_sim_px(0.0, 0.0, pw, ph, total_len)

    # Axes crosshair through pivot
    cv2.line(panel, (p0[0], 0), (p0[0], ph), _BORDER_BGR, 1)
    cv2.line(panel, (0, p0[1]), (pw, p0[1]), _BORDER_BGR, 1)
    cv2.putText(
        panel,
        f"SIMULATION ({trajectory.solver})",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        _CYAN_BGR,
        1,
        cv2.LINE_AA,
    )

    # Forecast preview if present
    if forecast is not None and forecast.predicted_xy2.shape[0] >= 2:
        fc_pts = np.array(
            [
                _world_to_sim_px(float(x), float(y), pw, ph, total_len)
                for x, y in forecast.predicted_xy2
            ],
            dtype=np.int32,
        )
        cv2.polylines(panel, [fc_pts], False, _MAGENTA_BGR, 1, cv2.LINE_AA)
        fc_xy2 = _interp_state(forecast.timestamps, forecast.predicted_xy2, t)
        if fc_xy2 is not None:
            fp2 = _world_to_sim_px(float(fc_xy2[0]), float(fc_xy2[1]), pw, ph, total_len)
            cv2.circle(panel, fp2, 6, _MAGENTA_BGR, 2, cv2.LINE_AA)

    st = _interp_state(trajectory.timestamps, trajectory.states, t)
    if st is not None:
        th1, _, th2, _ = st
        x1 = trajectory.params.L1 * np.sin(th1)
        y1 = -trajectory.params.L1 * np.cos(th1)
        x2 = x1 + trajectory.params.L2 * np.sin(th2)
        y2 = y1 - trajectory.params.L2 * np.cos(th2)
        p1 = _world_to_sim_px(float(x1), float(y1), pw, ph, total_len)
        p2 = _world_to_sim_px(float(x2), float(y2), pw, ph, total_len)
        trail_pts.append(p2)
        if len(trail_pts) > 120:
            del trail_pts[:-120]
        if len(trail_pts) >= 2:
            arr = np.array(trail_pts, dtype=np.int32)
            cv2.polylines(panel, [arr], False, _CYAN_BGR, 1, cv2.LINE_AA)
        cv2.line(panel, p0, p1, _WHITE_BGR, 3, cv2.LINE_AA)
        cv2.line(panel, p1, p2, _CYAN_BGR, 3, cv2.LINE_AA)
        cv2.circle(panel, p0, 5, _WHITE_BGR, -1, cv2.LINE_AA)
        cv2.circle(panel, p1, 7, _GREEN_BGR, -1, cv2.LINE_AA)
        cv2.circle(panel, p2, 8, _GOLD_BGR, -1, cv2.LINE_AA)


def export_side_by_side_video(
    output_path: str | Path,
    trajectory: Trajectory,
    *,
    frames: Sequence[np.ndarray] | None = None,
    video_path: str | Path | None = None,
    observations: Sequence[FrameObservation] | None = None,
    calibration: CalibrationData | None = None,
    forecast: Forecast | None = None,
    error_summary: ForecastErrorSummary | None = None,
    energy_report: EnergyReport | None = None,
    lyapunov_result: LyapunovResult | None = None,
    panel_size: tuple[int, int] = (640, 480),
    fps: float | None = None,
    max_frames: int | None = None,
    codec_candidates: Sequence[str] = ("mp4v", "avc1", "XVID"),
) -> dict[str, Any]:
    """Export a side-by-side MP4 video with simulation overlay, error bar, and HUD.

    Preserves exact timestamp progression from `trajectory.timestamps` (or
    `observations` timestamps when provided). Returns export metadata dict.
    """
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    panel_w, panel_h = int(panel_size[0]), int(panel_size[1])
    hud_h = 56
    bar_h = 44
    divider = 2
    out_w = panel_w * 2 + divider
    out_h = hud_h + panel_h + bar_h

    if observations:
        frame_timestamps = np.array([o.timestamp for o in observations], dtype=np.float64)
    else:
        frame_timestamps = np.asarray(trajectory.timestamps, dtype=np.float64)

    if frame_timestamps.size == 0:
        raise StorageError("Cannot export video with zero timestamps")

    total_frames = int(frame_timestamps.size)
    if max_frames is not None:
        total_frames = min(total_frames, int(max_frames))

    resolved_fps = _derive_fps(frame_timestamps[:total_frames], fps)
    writer, chosen_codec = _open_writer(dest, out_w, out_h, resolved_fps, codec_candidates)

    cap: cv2.VideoCapture | None = None
    if frames is None and video_path is not None and Path(video_path).is_file():
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            cap = None

    trail_pts: list[tuple[int, int]] = []
    t_start = float(frame_timestamps[0])
    t_end = float(frame_timestamps[total_frames - 1])
    t_span = max(t_end - t_start, 1e-9)
    written = 0
    is_synth = bool(trajectory.is_synthetic)

    try:
        for i in range(total_frames):
            t = float(frame_timestamps[i])
            canvas = np.full((out_h, out_w, 3), _BG_BGR, dtype=np.uint8)

            src_img: np.ndarray | None = None
            if frames is not None and i < len(frames):
                src_img = frames[i]
            elif cap is not None:
                ok, frm = cap.read()
                if ok:
                    src_img = frm

            obs = observations[i] if observations and i < len(observations) else None
            obs_is_synth = is_synth or (obs is not None and obs.is_synthetic)

            left = canvas[hud_h : hud_h + panel_h, 0:panel_w]
            right = canvas[hud_h : hud_h + panel_h, panel_w + divider : out_w]
            canvas[hud_h : hud_h + panel_h, panel_w : panel_w + divider] = _BORDER_BGR

            _draw_observed_panel(left, src_img, obs, calibration, obs_is_synth)
            _draw_sim_panel(right, trajectory, t, trail_pts, forecast)

            # HUD header
            canvas[0:hud_h, :] = _BG_BGR
            cv2.line(canvas, (0, hud_h - 1), (out_w, hud_h - 1), _BORDER_BGR, 1)
            mode_tag = "SYNTHETIC" if obs_is_synth else "PHYSICAL"
            mode_col = _GOLD_BGR if obs_is_synth else _GREEN_BGR
            cv2.putText(
                canvas,
                f"ChaosCam | {mode_tag} | t = {t:.4f} s | frame {i + 1}/{total_frames}",
                (14, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                mode_col,
                1,
                cv2.LINE_AA,
            )

            hud_parts: list[str] = []
            if energy_report is not None:
                e_val = _interp_state(energy_report.timestamps, energy_report.total, t)
                if e_val is not None:
                    hud_parts.append(f"E={float(e_val[0]):.4f} J")
            elif trajectory.energies is not None:
                e_val = _interp_state(trajectory.timestamps, trajectory.energies, t)
                if e_val is not None:
                    hud_parts.append(f"E={float(e_val[0]):.4f} J")

            cur_err_m: float | None = None
            if error_summary is not None and error_summary.timestamps.size > 0:
                ev = _interp_state(error_summary.timestamps, error_summary.error_series_m, t)
                if ev is not None:
                    cur_err_m = float(ev[0])
                    hud_parts.append(f"err={cur_err_m * 1e3:.2f} mm")

            if lyapunov_result is not None:
                if lyapunov_result.exponent is not None:
                    hud_parts.append(
                        f"lambda={lyapunov_result.exponent:.3f} {lyapunov_result.units} ({lyapunov_result.status})"
                    )
                else:
                    hud_parts.append(f"lambda=N/A ({lyapunov_result.status})")

            if hud_parts:
                cv2.putText(
                    canvas,
                    " | ".join(hud_parts),
                    (14, 46),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    _MUTED_BGR,
                    1,
                    cv2.LINE_AA,
                )

            # Bottom synchronized error / timeline bar
            bar_y0 = hud_h + panel_h
            canvas[bar_y0:out_h, :] = _BG_BGR
            cv2.line(canvas, (0, bar_y0), (out_w, bar_y0), _BORDER_BGR, 1)
            pad = 16
            bar_x1 = out_w - pad
            bar_w = max(bar_x1 - pad, 1)
            bar_top = bar_y0 + 18
            bar_bot = bar_y0 + 34
            cv2.rectangle(canvas, (pad, bar_top), (bar_x1, bar_bot), _SURFACE_BGR, -1)
            cv2.rectangle(canvas, (pad, bar_top), (bar_x1, bar_bot), _BORDER_BGR, 1)

            if error_summary is not None and cur_err_m is not None:
                tol = max(error_summary.tolerance_m, 1e-9)
                frac = float(np.clip(cur_err_m / (2.0 * tol), 0.0, 1.0))
                fill_x = pad + int(round(frac * bar_w))
                fill_col = _GREEN_BGR if cur_err_m <= tol else _RED_BGR
                cv2.rectangle(canvas, (pad + 1, bar_top + 1), (fill_x, bar_bot - 1), fill_col, -1)
                tol_x = pad + bar_w // 2
                cv2.line(canvas, (tol_x, bar_top - 2), (tol_x, bar_bot + 2), _WHITE_BGR, 2)
                bar_label = (
                    f"Forecast error: {cur_err_m * 1e3:.2f} mm / tol {tol * 1e3:.2f} mm"
                )
            else:
                frac = float(np.clip((t - t_start) / t_span, 0.0, 1.0))
                fill_x = pad + int(round(frac * bar_w))
                cv2.rectangle(canvas, (pad + 1, bar_top + 1), (fill_x, bar_bot - 1), _CYAN_BGR, -1)
                bar_label = f"Timeline progress: {t - t_start:.3f} s / {t_end - t_start:.3f} s"

            cv2.putText(
                canvas,
                bar_label,
                (pad, bar_y0 + 13),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                _WHITE_BGR,
                1,
                cv2.LINE_AA,
            )

            writer.write(canvas)
            written += 1
    finally:
        writer.release()
        if cap is not None:
            cap.release()

    if not dest.is_file() or dest.stat().st_size == 0:
        raise StorageError(f"Exported video file is missing or empty: {dest}")

    return {
        "output_path": str(dest),
        "frame_count": written,
        "fps": resolved_fps,
        "width": out_w,
        "height": out_h,
        "duration_s": float(t_end - t_start),
        "codec": chosen_codec,
        "timestamps_s": [float(v) for v in frame_timestamps[:written]],
    }

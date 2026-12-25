"""Physically consistent synthetic double-pendulum video generator.

Generates MP4/AVI videos driven by the independent SymPy DOP853 oracle along
with exact ground-truth trajectories (JSON & NPZ) and spatial calibration JSON.
Every exported artifact is explicitly labeled ``is_synthetic=True``.

Default marker colors follow OpenCV BGR channel ordering:
    P0 (pivot):      Blue   (255, 0, 0)
    P1 (mid joint):  Green  (0, 255, 0)
    P2 (distal bob): Red    (0, 0, 255)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from chaoscam.contracts.diagnostics import CalibrationData
from chaoscam.contracts.parameters import PendulumParameters
from chaoscam.validation.ground_truth import generate_ground_truth_trajectory


@dataclass(frozen=True)
class SyntheticVideoConfig:
    """Configuration for synthetic double-pendulum video rendering."""

    width: int = 640
    height: int = 480
    fps: float = 60.0
    duration_s: float = 3.0
    pixels_per_meter: float | None = None
    pivot_px: tuple[float, float] | None = None
    background_bgr: tuple[int, int, int] = (24, 24, 28)
    arm1_color_bgr: tuple[int, int, int] = (180, 180, 190)
    arm2_color_bgr: tuple[int, int, int] = (150, 150, 165)
    # OpenCV BGR marker colors (maximally separated in Hue).
    p0_color_bgr: tuple[int, int, int] = (255, 0, 0)  # Blue
    p1_color_bgr: tuple[int, int, int] = (0, 255, 0)  # Green
    p2_color_bgr: tuple[int, int, int] = (0, 0, 255)  # Red
    marker_radius_px: int = 10
    arm_thickness_px: int = 3
    draw_arms: bool = True
    draw_grid: bool = False
    lighting_variation_amp: float = 0.0  # fractional sinusoidal modulation
    lighting_variation_freq_hz: float = 0.5
    lighting_gradient: float = 0.0  # fractional left-to-right gradient
    sensor_noise_std: float = 0.0  # Gaussian noise std in [0, 255]
    gaussian_blur_sigma: float = 0.0
    motion_blur_kernel: int = 0  # odd kernel length >= 3 along tip velocity
    camera_shake_px: float = 0.0
    occlusion_frames: tuple[int, ...] = ()
    occlusion_ranges: tuple[tuple[int, int], ...] = ()
    occluded_markers: tuple[str, ...] = ("P2",)
    occlusion_color_bgr: tuple[int, int, int] = (50, 50, 55)
    drop_frame_indices: tuple[int, ...] = ()
    drop_rate: float = 0.0  # random deterministic drop fraction in [0, 1)
    seed: int = 42
    fourcc: str = "mp4v"
    rtol: float = 1e-11
    atol: float = 1e-13
    export_ground_truth: bool = True
    export_calibration: bool = True
    extra_metadata: dict[str, Any] = field(default_factory=dict)


def _apply_motion_blur(image: np.ndarray, vx: float, vy: float, kernel_size: int) -> np.ndarray:
    """Apply directional linear motion blur aligned with distal bob velocity."""
    k = int(kernel_size)
    if k < 3:
        return image
    if k % 2 == 0:
        k += 1
    speed = math.hypot(vx, vy)
    if speed < 1e-6:
        return image

    kernel = np.zeros((k, k), dtype=np.float32)
    center = k // 2
    ux, uy = vx / speed, vy / speed
    for step in np.linspace(-center, center, k * 2):
        ix = int(round(center + step * ux))
        iy = int(round(center + step * uy))
        if 0 <= ix < k and 0 <= iy < k:
            kernel[iy, ix] = 1.0
    total = float(kernel.sum())
    if total <= 0.0:
        return image
    kernel /= total
    return cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REPLICATE)


def _apply_lighting(
    image: np.ndarray,
    t: float,
    amp: float,
    freq_hz: float,
    gradient: float,
) -> np.ndarray:
    if amp == 0.0 and gradient == 0.0:
        return image
    gain = 1.0 + amp * math.sin(2.0 * math.pi * freq_hz * t)
    if gradient != 0.0:
        h, w = image.shape[:2]
        grad = np.linspace(1.0 - gradient, 1.0 + gradient, w, dtype=np.float32).reshape(1, w, 1)
        out = image.astype(np.float32) * (gain * grad)
    else:
        out = image.astype(np.float32) * gain
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _resolve_occlusion_set(config: SyntheticVideoConfig, n_frames: int) -> set[int]:
    occluded = {int(i) for i in config.occlusion_frames if 0 <= int(i) < n_frames}
    for start, end in config.occlusion_ranges:
        for i in range(max(0, int(start)), min(n_frames, int(end) + 1)):
            occluded.add(i)
    return occluded


def _resolve_dropped_set(
    config: SyntheticVideoConfig,
    n_frames: int,
    rng: np.random.Generator,
) -> set[int]:
    dropped = {int(i) for i in config.drop_frame_indices if 0 < int(i) < n_frames}
    if config.drop_rate > 0.0:
        if not (0.0 <= config.drop_rate < 1.0):
            raise ValueError(f"drop_rate must be in [0, 1), got {config.drop_rate}")
        for i in range(1, n_frames):  # Keep frame 0 so video always starts cleanly.
            if rng.random() < config.drop_rate:
                dropped.add(i)
    return dropped


def _open_video_writer(
    output_path: Path,
    fourcc_str: str,
    fps: float,
    size: tuple[int, int],
) -> tuple[cv2.VideoWriter, Path, str]:
    """Open an OpenCV VideoWriter, falling back to MJPG/AVI if requested codec fails."""
    candidates: list[tuple[Path, str]] = [(output_path, fourcc_str)]
    if fourcc_str.lower() != "mjpg":
        fallback = output_path.with_suffix(".avi")
        candidates.append((fallback, "MJPG"))

    for path, codec in candidates:
        path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(path), fourcc, float(fps), size)
        if writer.isOpened():
            return writer, path, codec
        writer.release()

    raise RuntimeError(f"Failed to open OpenCV VideoWriter for {output_path} (tried {candidates}).")


def _draw_background_grid(canvas: np.ndarray, step: int = 40) -> None:
    h, w = canvas.shape[:2]
    grid_color = (42, 42, 48)
    for x in range(0, w, step):
        cv2.line(canvas, (x, 0), (x, h), grid_color, 1)
    for y in range(0, h, step):
        cv2.line(canvas, (0, y), (w, y), grid_color, 1)


def _draw_subpixel_circle(
    canvas: np.ndarray,
    x_px: float,
    y_px: float,
    radius_px: int,
    color_bgr: tuple[int, int, int],
    shift: int = 4,
) -> None:
    scale = 1 << shift
    center = (int(round(x_px * scale)), int(round(y_px * scale)))
    cv2.circle(
        canvas,
        center,
        int(radius_px * scale),
        color_bgr,
        thickness=-1,
        lineType=cv2.LINE_AA,
        shift=shift,
    )


def generate_synthetic_video(
    output_path: str | Path,
    params: PendulumParameters,
    state0: Sequence[float] | np.ndarray,
    duration_s: float | None = None,
    fps: float | None = None,
    config: SyntheticVideoConfig | None = None,
    *,
    width: int | None = None,
    height: int | None = None,
    pixels_per_meter: float | None = None,
    pivot_px: tuple[float, float] | None = None,
    sensor_noise_std: float | None = None,
    gaussian_blur_sigma: float | None = None,
    motion_blur_kernel: int | None = None,
    camera_shake_px: float | None = None,
    lighting_variation_amp: float | None = None,
    occlusion_frames: Sequence[int] | None = None,
    occlusion_ranges: Sequence[tuple[int, int]] | None = None,
    occluded_markers: Sequence[str] | None = None,
    drop_frame_indices: Sequence[int] | None = None,
    drop_rate: float | None = None,
    marker_radius_px: int | None = None,
    seed: int | None = None,
    gt_json_path: str | Path | None = None,
    gt_npz_path: str | Path | None = None,
    calibration_json_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate a synthetic double-pendulum video and ground-truth artifacts.

    Always uses the independent SymPy DOP853 oracle and explicitly marks every
    returned record and exported file with ``is_synthetic=True``.
    """
    base = config if config is not None else SyntheticVideoConfig()
    eff_w = int(base.width if width is None else width)
    eff_h = int(base.height if height is None else height)
    eff_fps = float(base.fps if fps is None else fps)
    eff_dur = float(base.duration_s if duration_s is None else duration_s)
    eff_radius = int(base.marker_radius_px if marker_radius_px is None else marker_radius_px)
    eff_noise = float(base.sensor_noise_std if sensor_noise_std is None else sensor_noise_std)
    eff_gblur = float(base.gaussian_blur_sigma if gaussian_blur_sigma is None else gaussian_blur_sigma)
    eff_mblur = int(base.motion_blur_kernel if motion_blur_kernel is None else motion_blur_kernel)
    eff_shake = float(base.camera_shake_px if camera_shake_px is None else camera_shake_px)
    eff_lamp = float(base.lighting_variation_amp if lighting_variation_amp is None else lighting_variation_amp)
    eff_occ_frames = tuple(base.occlusion_frames if occlusion_frames is None else occlusion_frames)
    eff_occ_ranges = tuple(base.occlusion_ranges if occlusion_ranges is None else occlusion_ranges)
    eff_occ_markers = tuple(base.occluded_markers if occluded_markers is None else occluded_markers)
    eff_drop_idx = tuple(base.drop_frame_indices if drop_frame_indices is None else drop_frame_indices)
    eff_drop_rate = float(base.drop_rate if drop_rate is None else drop_rate)
    eff_seed = int(base.seed if seed is None else seed)

    if eff_fps <= 0.0 or eff_dur <= 0.0:
        raise ValueError(f"fps and duration_s must be positive, got fps={eff_fps}, duration_s={eff_dur}")

    eff_config = SyntheticVideoConfig(
        width=eff_w,
        height=eff_h,
        fps=eff_fps,
        duration_s=eff_dur,
        pixels_per_meter=base.pixels_per_meter if pixels_per_meter is None else pixels_per_meter,
        pivot_px=base.pivot_px if pivot_px is None else pivot_px,
        background_bgr=base.background_bgr,
        arm1_color_bgr=base.arm1_color_bgr,
        arm2_color_bgr=base.arm2_color_bgr,
        p0_color_bgr=base.p0_color_bgr,
        p1_color_bgr=base.p1_color_bgr,
        p2_color_bgr=base.p2_color_bgr,
        marker_radius_px=eff_radius,
        arm_thickness_px=base.arm_thickness_px,
        draw_arms=base.draw_arms,
        draw_grid=base.draw_grid,
        lighting_variation_amp=eff_lamp,
        lighting_variation_freq_hz=base.lighting_variation_freq_hz,
        lighting_gradient=base.lighting_gradient,
        sensor_noise_std=eff_noise,
        gaussian_blur_sigma=eff_gblur,
        motion_blur_kernel=eff_mblur,
        camera_shake_px=eff_shake,
        occlusion_frames=eff_occ_frames,
        occlusion_ranges=eff_occ_ranges,
        occluded_markers=eff_occ_markers,
        occlusion_color_bgr=base.occlusion_color_bgr,
        drop_frame_indices=eff_drop_idx,
        drop_rate=eff_drop_rate,
        seed=eff_seed,
        fourcc=base.fourcc,
        rtol=base.rtol,
        atol=base.atol,
        export_ground_truth=base.export_ground_truth,
        export_calibration=base.export_calibration,
        extra_metadata=dict(base.extra_metadata),
    )

    total_reach = params.L1 + params.L2
    if eff_config.pixels_per_meter is None:
        usable_radius = 0.42 * min(eff_w, eff_h) - eff_radius
        eff_ppm = max(20.0, usable_radius / total_reach)
    else:
        eff_ppm = float(eff_config.pixels_per_meter)

    eff_pivot = (
        (eff_w / 2.0, eff_h / 2.0)
        if eff_config.pivot_px is None
        else (float(eff_config.pivot_px[0]), float(eff_config.pivot_px[1]))
    )

    calibration = CalibrationData(
        pixels_per_meter=eff_ppm,
        pivot_px=eff_pivot,
        reprojection_error_px=0.0,
        scale_uncertainty_pct=0.0,
        is_valid=True,
        method="synthetic_exact",
        image_size=(eff_w, eff_h),
        arm1_m=params.L1,
        arm2_m=params.L2,
        notes="is_synthetic=True; exact calibration for synthetic ground-truth video.",
    )

    n_nominal = max(1, int(round(eff_dur * eff_fps)))
    nominal_times = np.arange(n_nominal, dtype=np.float64) / eff_fps
    t_end = float(nominal_times[-1])

    gt = generate_ground_truth_trajectory(
        params=params,
        state0=np.asarray(state0, dtype=np.float64),
        t_span=(0.0, t_end),
        t_eval=nominal_times,
        rtol=eff_config.rtol,
        atol=eff_config.atol,
        label="synthetic_video_ground_truth",
    )

    rng = np.random.default_rng(eff_seed)
    occluded_set = _resolve_occlusion_set(eff_config, n_nominal)
    dropped_set = _resolve_dropped_set(eff_config, n_nominal, rng)

    out_path = Path(output_path)
    writer, actual_video_path, used_codec = _open_video_writer(
        out_path, eff_config.fourcc, eff_fps, (eff_w, eff_h)
    )

    # Pre-allocate static base background canvas.
    base_bg = np.full((eff_h, eff_w, 3), eff_config.background_bgr, dtype=np.uint8)
    if eff_config.draw_grid:
        _draw_background_grid(base_bg)

    kept_nominal_indices: list[int] = []
    kept_timestamps: list[float] = []
    kept_states: list[np.ndarray] = []
    kept_xy_m: list[list[float]] = []
    kept_p0_px: list[list[float]] = []
    kept_p1_px: list[list[float]] = []
    kept_p2_px: list[list[float]] = []
    kept_shake_px: list[list[float]] = []
    kept_occluded_p0: list[bool] = []
    kept_occluded_p1: list[bool] = []
    kept_occluded_p2: list[bool] = []
    kept_energy: list[float] = []

    occ_targets = {m.upper() for m in eff_config.occluded_markers}

    try:
        for k in range(n_nominal):
            if k in dropped_set:
                continue

            t = float(gt.timestamps[k])
            state_k = gt.states[k]
            x1_m, y1_m, x2_m, y2_m = float(gt.x1[k]), float(gt.y1[k]), float(gt.x2[k]), float(gt.y2[k])

            p0x_base, p0y_base = calibration.meters_to_pixel(0.0, 0.0)
            p1x_base, p1y_base = calibration.meters_to_pixel(x1_m, y1_m)
            p2x_base, p2y_base = calibration.meters_to_pixel(x2_m, y2_m)

            if eff_shake > 0.0:
                dx_shake = float(rng.normal(0.0, eff_shake))
                dy_shake = float(rng.normal(0.0, eff_shake))
            else:
                dx_shake = 0.0
                dy_shake = 0.0

            p0x, p0y = float(p0x_base) + dx_shake, float(p0y_base) + dy_shake
            p1x, p1y = float(p1x_base) + dx_shake, float(p1y_base) + dy_shake
            p2x, p2y = float(p2x_base) + dx_shake, float(p2y_base) + dy_shake

            frame = base_bg.copy()

            # Draw arms first so markers stay crisp and centered on joints.
            if eff_config.draw_arms:
                cv2.line(
                    frame,
                    (int(round(p0x)), int(round(p0y))),
                    (int(round(p1x)), int(round(p1y))),
                    eff_config.arm1_color_bgr,
                    eff_config.arm_thickness_px,
                    lineType=cv2.LINE_AA,
                )
                cv2.line(
                    frame,
                    (int(round(p1x)), int(round(p1y))),
                    (int(round(p2x)), int(round(p2y))),
                    eff_config.arm2_color_bgr,
                    eff_config.arm_thickness_px,
                    lineType=cv2.LINE_AA,
                )

            is_occ_frame = k in occluded_set
            occ_p0 = is_occ_frame and "P0" in occ_targets
            occ_p1 = is_occ_frame and "P1" in occ_targets
            occ_p2 = is_occ_frame and "P2" in occ_targets

            if not occ_p0:
                _draw_subpixel_circle(frame, p0x, p0y, eff_radius, eff_config.p0_color_bgr)
            else:
                _draw_subpixel_circle(frame, p0x, p0y, eff_radius + 4, eff_config.occlusion_color_bgr)

            if not occ_p1:
                _draw_subpixel_circle(frame, p1x, p1y, eff_radius, eff_config.p1_color_bgr)
            else:
                _draw_subpixel_circle(frame, p1x, p1y, eff_radius + 4, eff_config.occlusion_color_bgr)

            if not occ_p2:
                _draw_subpixel_circle(frame, p2x, p2y, eff_radius, eff_config.p2_color_bgr)
            else:
                _draw_subpixel_circle(frame, p2x, p2y, eff_radius + 4, eff_config.occlusion_color_bgr)

            # Directional motion blur along distal bob pixel velocity.
            if eff_mblur >= 3:
                th1, w1, th2, w2 = float(state_k[0]), float(state_k[1]), float(state_k[2]), float(state_k[3])
                vx_m = params.L1 * math.cos(th1) * w1 + params.L2 * math.cos(th2) * w2
                vy_m = params.L1 * math.sin(th1) * w1 + params.L2 * math.sin(th2) * w2
                # Image plane flips +Y upward -> +Y downward.
                frame = _apply_motion_blur(frame, vx_m * eff_ppm, -vy_m * eff_ppm, eff_mblur)

            if eff_gblur > 0.0:
                frame = cv2.GaussianBlur(frame, (0, 0), sigmaX=eff_gblur, sigmaY=eff_gblur)

            frame = _apply_lighting(
                frame,
                t,
                eff_lamp,
                eff_config.lighting_variation_freq_hz,
                eff_config.lighting_gradient,
            )

            if eff_noise > 0.0:
                noise = rng.normal(0.0, eff_noise, size=frame.shape).astype(np.float32)
                frame = np.clip(frame.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

            writer.write(frame)

            kept_nominal_indices.append(k)
            kept_timestamps.append(t)
            kept_states.append(state_k.copy())
            kept_xy_m.append([x1_m, y1_m, x2_m, y2_m])
            kept_p0_px.append([p0x, p0y])
            kept_p1_px.append([p1x, p1y])
            kept_p2_px.append([p2x, p2y])
            kept_shake_px.append([dx_shake, dy_shake])
            kept_occluded_p0.append(occ_p0)
            kept_occluded_p1.append(occ_p1)
            kept_occluded_p2.append(occ_p2)
            kept_energy.append(float(gt.energy[k]))
    finally:
        writer.release()

    ts_arr = np.asarray(kept_timestamps, dtype=np.float64)
    states_arr = np.asarray(kept_states, dtype=np.float64)
    xy_m_arr = np.asarray(kept_xy_m, dtype=np.float64)
    p0_arr = np.asarray(kept_p0_px, dtype=np.float64)
    p1_arr = np.asarray(kept_p1_px, dtype=np.float64)
    p2_arr = np.asarray(kept_p2_px, dtype=np.float64)
    shake_arr = np.asarray(kept_shake_px, dtype=np.float64)
    energy_arr = np.asarray(kept_energy, dtype=np.float64)
    occ_mask = np.stack(
        [
            np.asarray(kept_occluded_p0, dtype=bool),
            np.asarray(kept_occluded_p1, dtype=bool),
            np.asarray(kept_occluded_p2, dtype=bool),
        ],
        axis=1,
    )
    dropped_sorted = sorted(dropped_set)
    occluded_sorted = sorted(occluded_set)

    stem = actual_video_path.with_suffix("")
    resolved_gt_json = Path(gt_json_path) if gt_json_path is not None else Path(f"{stem}.ground_truth.json")
    resolved_gt_npz = Path(gt_npz_path) if gt_npz_path is not None else Path(f"{stem}.ground_truth.npz")
    resolved_cal_json = (
        Path(calibration_json_path)
        if calibration_json_path is not None
        else Path(f"{stem}.calibration.json")
    )

    result: dict[str, Any] = {
        "is_synthetic": True,
        "video_path": str(actual_video_path),
        "codec": used_codec,
        "width": eff_w,
        "height": eff_h,
        "fps": eff_fps,
        "duration_s": eff_dur,
        "nominal_frame_count": n_nominal,
        "written_frame_count": len(kept_nominal_indices),
        "kept_nominal_indices": kept_nominal_indices,
        "dropped_frame_indices": dropped_sorted,
        "occluded_frame_indices": occluded_sorted,
        "occluded_markers": list(eff_occ_markers),
        "marker_colors_bgr": {
            "P0": list(eff_config.p0_color_bgr),
            "P1": list(eff_config.p1_color_bgr),
            "P2": list(eff_config.p2_color_bgr),
        },
        "marker_radius_px": eff_radius,
        "params": params.to_dict(),
        "state0": np.asarray(state0, dtype=np.float64).tolist(),
        "calibration": calibration.to_dict(),
        "timestamps": ts_arr,
        "states": states_arr,
        "positions_m": {
            "x1": xy_m_arr[:, 0],
            "y1": xy_m_arr[:, 1],
            "x2": xy_m_arr[:, 2],
            "y2": xy_m_arr[:, 3],
        },
        "markers_px": {
            "P0": p0_arr,
            "P1": p1_arr,
            "P2": p2_arr,
        },
        "occlusion_mask": occ_mask,
        "shake_px": shake_arr,
        "energy_j": energy_arr,
        "oracle_metadata": dict(gt.metadata),
        "ground_truth_json_path": str(resolved_gt_json) if eff_config.export_ground_truth else None,
        "ground_truth_npz_path": str(resolved_gt_npz) if eff_config.export_ground_truth else None,
        "calibration_json_path": str(resolved_cal_json) if eff_config.export_calibration else None,
        "extra_metadata": dict(eff_config.extra_metadata),
    }

    if eff_config.export_ground_truth:
        resolved_gt_json.parent.mkdir(parents=True, exist_ok=True)
        json_payload = {
            "is_synthetic": True,
            "video_path": str(actual_video_path),
            "codec": used_codec,
            "width": eff_w,
            "height": eff_h,
            "fps": eff_fps,
            "duration_s": eff_dur,
            "nominal_frame_count": n_nominal,
            "written_frame_count": len(kept_nominal_indices),
            "kept_nominal_indices": kept_nominal_indices,
            "dropped_frame_indices": dropped_sorted,
            "occluded_frame_indices": occluded_sorted,
            "occluded_markers": list(eff_occ_markers),
            "marker_colors_bgr": result["marker_colors_bgr"],
            "marker_radius_px": eff_radius,
            "params": params.to_dict(),
            "state0": result["state0"],
            "timestamps": ts_arr.tolist(),
            "states": states_arr.tolist(),
            "positions_m": {
                "x1": xy_m_arr[:, 0].tolist(),
                "y1": xy_m_arr[:, 1].tolist(),
                "x2": xy_m_arr[:, 2].tolist(),
                "y2": xy_m_arr[:, 3].tolist(),
            },
            "markers_px": {
                "P0": p0_arr.tolist(),
                "P1": p1_arr.tolist(),
                "P2": p2_arr.tolist(),
            },
            "occlusion_mask_columns": ["P0", "P1", "P2"],
            "occlusion_mask": occ_mask.tolist(),
            "shake_px": shake_arr.tolist(),
            "energy_j": energy_arr.tolist(),
            "oracle_metadata": dict(gt.metadata),
            "extra_metadata": dict(eff_config.extra_metadata),
        }
        resolved_gt_json.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

        resolved_gt_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            resolved_gt_npz,
            is_synthetic=np.array(True),
            nominal_frame_count=np.array(n_nominal),
            kept_nominal_indices=np.asarray(kept_nominal_indices, dtype=np.int64),
            dropped_frame_indices=np.asarray(dropped_sorted, dtype=np.int64),
            timestamps=ts_arr,
            states=states_arr,
            x1=xy_m_arr[:, 0],
            y1=xy_m_arr[:, 1],
            x2=xy_m_arr[:, 2],
            y2=xy_m_arr[:, 3],
            p0_px=p0_arr,
            p1_px=p1_arr,
            p2_px=p2_arr,
            occlusion_mask=occ_mask,
            shake_px=shake_arr,
            energy=energy_arr,
            params_json=np.array(json.dumps(params.to_dict())),
            calibration_json=np.array(json.dumps(calibration.to_dict())),
        )

    if eff_config.export_calibration:
        resolved_cal_json.parent.mkdir(parents=True, exist_ok=True)
        cal_payload = calibration.to_dict()
        cal_payload["is_synthetic"] = True
        resolved_cal_json.write_text(json.dumps(cal_payload, indent=2), encoding="utf-8")

    return result

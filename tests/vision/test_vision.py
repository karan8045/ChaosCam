"""Tests for ChaosCam capture, vision, and tracking subsystems."""

from __future__ import annotations

import math
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from chaoscam.capture import (
    AcquisitionMode,
    CameraCapture,
    FrameRingBuffer,
    ImageSequenceReader,
    MonotonicClock,
    VideoReader,
    analyze_timestamps,
    enumerate_cameras,
    monotonic_time,
    open_media_reader,
)
from chaoscam.contracts import (
    CaptureFrame,
    FrameSourceType,
    MarkerDetection,
    MarkerID,
    SampleStatus,
)
from chaoscam.core.exceptions import CaptureError
from chaoscam.tracking import (
    MarkerTracker,
    OpticalFlowTracker,
    TrackerConfig,
    check_arm_lengths,
    evaluate_frame_quality,
    summarize_sequence_quality,
)
from chaoscam.vision import (
    ArUcoMarkerDetector,
    CameraStabilizer,
    HSVColorRange,
    apply_clahe,
    compute_brightness_contrast,
    detect_markers_hsv,
    diagnose_frame,
    estimate_blur,
    estimate_color_range_from_patch,
    resize_frame,
    segment_hsv,
)


def _draw_subpixel_disc(
    image: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    color_bgr: tuple[int, int, int],
    *,
    antialias_width: float = 1.0,
) -> None:
    """Draw a clean anti-aliased disc at arbitrary floating-point coordinates."""
    h, w = image.shape[:2]
    x0 = max(0, int(math.floor(cx - radius - 2)))
    x1 = min(w, int(math.ceil(cx + radius + 3)))
    y0 = max(0, int(math.floor(cy - radius - 2)))
    y1 = min(h, int(math.ceil(cy + radius + 3)))

    yy, xx = np.mgrid[y0:y1, x0:x1]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    alpha = np.clip((radius + 0.5 * antialias_width - dist) / antialias_width, 0.0, 1.0)
    roi = image[y0:y1, x0:x1].astype(np.float64)
    col = np.array(color_bgr, dtype=np.float64)[None, None, :]
    blended = roi * (1.0 - alpha[:, :, None]) + col * alpha[:, :, None]
    image[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)


def _make_pendulum_frame(
    p0: tuple[float, float] | None = (320.35, 120.72),
    p1: tuple[float, float] | None = (385.18, 225.43),
    p2: tuple[float, float] | None = (310.64, 330.29),
    *,
    width: int = 640,
    height: int = 480,
    radius: float = 11.0,
    noise_std: float = 0.0,
    p0_bgr: tuple[int, int, int] = (255, 100, 30),  # Blue
    p1_bgr: tuple[int, int, int] = (60, 220, 80),   # Green
    p2_bgr: tuple[int, int, int] = (50, 60, 245),   # Red (wrap-around ~H=178)
    bg_bgr: tuple[int, int, int] = (18, 22, 28),
    seed: int = 0,
) -> np.ndarray:
    img = np.empty((height, width, 3), dtype=np.uint8)
    img[:, :] = bg_bgr
    if p0 is not None:
        _draw_subpixel_disc(img, p0[0], p0[1], radius, p0_bgr)
    if p1 is not None:
        _draw_subpixel_disc(img, p1[0], p1[1], radius, p1_bgr)
    if p2 is not None:
        _draw_subpixel_disc(img, p2[0], p2[1], radius, p2_bgr)
    if noise_std > 0.0:
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, noise_std, size=img.shape)
        img = np.clip(img.astype(np.float64) + noise, 0, 255).astype(np.uint8)
    return img


# ---------------------------------------------------------------------------
# Capture: timestamps, ring buffer, video/image readers, camera graceful error
# ---------------------------------------------------------------------------


class TestTimestamps:
    def test_monotonic_clock(self) -> None:
        t0 = monotonic_time()
        clock = MonotonicClock()
        assert clock.elapsed() >= 0.0
        assert MonotonicClock.now() >= t0

    def test_clean_cfr_stream(self) -> None:
        fps = 60.0
        ts = np.arange(120, dtype=np.float64) / fps
        diag = analyze_timestamps(ts, expected_fps=fps)
        assert diag.frame_count == 120
        assert diag.mean_fps == pytest.approx(fps, rel=1e-3)
        assert diag.dropped_frames == 0
        assert diag.duplicate_frames == 0
        assert diag.jitter_ms < 0.01
        assert diag.is_vfr is False

    def test_detects_dropped_and_duplicate_frames(self) -> None:
        dt = 1.0 / 60.0
        # Start with clean 60 fps ticks, insert 1 duplicate and 2 dropped gaps (3 missing frames).
        ts = [
            0.0 * dt,
            1.0 * dt,
            2.0 * dt,
            2.0 * dt,   # duplicate
            3.0 * dt,
            5.0 * dt,   # 1 dropped frame (gap = 2*dt)
            6.0 * dt,
            9.0 * dt,   # 2 dropped frames (gap = 3*dt)
            10.0 * dt,
        ]
        diag = analyze_timestamps(ts, expected_fps=60.0)
        assert diag.dropped_frames == 3
        assert diag.duplicate_frames == 1
        assert diag.jitter_ms > 1.5
        assert diag.is_vfr is True

    def test_empty_and_single_timestamp(self) -> None:
        for arr in ([], [0.5]):
            diag = analyze_timestamps(arr)
            assert diag.mean_fps == 0.0
            assert diag.dropped_frames == 0
            assert diag.duplicate_frames == 0
            assert diag.is_vfr is False


class TestFrameRingBuffer:
    def test_ring_eviction_and_order(self) -> None:
        buf = FrameRingBuffer(capacity=3)
        for i in range(5):
            frame = CaptureFrame(
                frame_index=i,
                timestamp=float(i) * 0.01,
                image=np.zeros((8, 8, 3), dtype=np.uint8),
                source_type=FrameSourceType.SYNTHETIC,
            )
            buf.push(frame)
        assert buf.size == 3
        assert buf.dropped_count == 2
        assert buf.total_pushed == 5

        oldest = buf.pop_oldest()
        assert oldest is not None and oldest.frame_index == 2

        latest = buf.pop_latest(clear_older=True)
        assert latest is not None and latest.frame_index == 4
        assert buf.is_empty

    def test_multithreaded_wait_for_frame(self) -> None:
        buf = FrameRingBuffer(capacity=4)
        received: list[int] = []

        def producer() -> None:
            for i in range(3):
                buf.push(
                    CaptureFrame(
                        frame_index=i,
                        timestamp=float(i) * 0.01,
                        image=np.zeros((4, 4, 3), dtype=np.uint8),
                        source_type=FrameSourceType.SYNTHETIC,
                    )
                )

        t = threading.Thread(target=producer)
        t.start()
        f = buf.wait_for_frame(timeout=2.0, latest=False)
        t.join(timeout=2.0)
        assert f is not None
        received.append(f.frame_index)
        assert received[0] == 0


class TestReadersAndCamera:
    def test_image_sequence_reader_and_slow_motion(self, tmp_path: Path) -> None:
        seq_dir = tmp_path / "frames"
        seq_dir.mkdir()
        for i in range(5):
            img = _make_pendulum_frame(p2=(200.0 + i * 5.0, 300.0))
            cv2.imwrite(str(seq_dir / f"frame_{i:04d}.png"), img)

        with open_media_reader(seq_dir, fps=30.0, capture_fps=240.0, is_synthetic=True) as reader:
            assert isinstance(reader, ImageSequenceReader)
            assert reader.frame_count == 5
            assert reader.playback_fps == pytest.approx(30.0)
            assert reader.capture_fps == pytest.approx(240.0)
            assert reader.slow_motion_factor == pytest.approx(8.0)
            frames = list(reader)
            assert len(frames) == 5
            assert frames[0].is_synthetic is True
            assert frames[0].source_type == FrameSourceType.SYNTHETIC
            assert frames[4].timestamp == pytest.approx(4.0 / 240.0)
            diag = reader.analyze_timing()
            assert diag.mean_fps == pytest.approx(240.0, rel=1e-3)

    def test_video_reader_roundtrip_and_slow_motion(self, tmp_path: Path) -> None:
        video_path = tmp_path / "test_pendulum.avi"
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(str(video_path), fourcc, 30.0, (320, 240))
        assert writer.isOpened()
        for i in range(10):
            img = _make_pendulum_frame(
                p0=(160.0, 40.0),
                p1=(160.0 + i * 3.0, 110.0),
                p2=(160.0 + i * 6.0, 180.0),
                width=320,
                height=240,
                radius=8.0,
            )
            writer.write(img)
        writer.release()

        with VideoReader(video_path, slow_motion_factor=4.0) as reader:
            assert reader.is_open
            assert reader.width == 320
            assert reader.height == 240
            assert reader.slow_motion_factor == pytest.approx(4.0)
            assert reader.capture_fps == pytest.approx(reader.playback_fps * 4.0)
            frames = reader.read_all()
            assert len(frames) == 10
            assert frames[0].source_type == FrameSourceType.VIDEO_FILE
            # Timestamps must be strictly monotonic and scaled by 1/4.
            ts = [f.timestamp for f in frames]
            assert all(b > a for a, b in zip(ts, ts[1:]))
            assert ts[-1] == pytest.approx(9.0 / (30.0 * 4.0), rel=0.15)

    def test_camera_missing_hardware_raises_gracefully(self) -> None:
        assert isinstance(enumerate_cameras(max_index=0), list)
        cam = CameraCapture(camera_index=999, mode=AcquisitionMode.LIVE)
        with pytest.raises(CaptureError):
            cam.open()
        assert cam.is_open is False
        assert cam.get_controls().supported_controls == []


# ---------------------------------------------------------------------------
# Vision: preprocessing, HSV segmentation (red wrap-around), detection, stabilization
# ---------------------------------------------------------------------------


class TestPreprocessing:
    def test_blur_brightness_clahe_resize(self) -> None:
        sharp = _make_pendulum_frame()
        blurred = cv2.GaussianBlur(sharp, (15, 15), 5.0)
        assert estimate_blur(sharp) > estimate_blur(blurred)

        mean_b, std_b = compute_brightness_contrast(sharp)
        assert 0.0 <= mean_b <= 255.0
        assert std_b > 0.0

        diag = diagnose_frame(blurred, blur_threshold=1000.0)
        assert diag.is_blurry is True

        eq = apply_clahe(sharp)
        assert eq.shape == sharp.shape
        assert eq.dtype == np.uint8

        resized, scale = resize_frame(sharp, max_width=320)
        assert resized.shape[1] == 320
        assert scale == pytest.approx(0.5)


class TestSegmentationAndDetection:
    def test_subpixel_centroid_accuracy_clean_discs(self) -> None:
        gt = {
            MarkerID.P0: (320.37, 120.73),
            MarkerID.P1: (385.19, 225.41),
            MarkerID.P2: (310.64, 330.28),
        }
        img = _make_pendulum_frame(p0=gt[MarkerID.P0], p1=gt[MarkerID.P1], p2=gt[MarkerID.P2])
        dets = detect_markers_hsv(img)

        for mid, (gx, gy) in gt.items():
            det = dets[mid]
            assert det.status == SampleStatus.MEASURED
            err = math.hypot(det.x_px - gx, det.y_px - gy)
            assert err < 0.5, f"{mid.value} error {err:.3f} px >= 0.5 px"

    def test_red_hue_wraparound_both_sides(self) -> None:
        # Test red slightly below 180 (H~176) and slightly above 0 (H~4).
        for red_bgr in ((40, 20, 240), (20, 40, 240)):
            img = _make_pendulum_frame(p0=None, p1=None, p2=(200.5, 240.5), p2_bgr=red_bgr)
            dets = detect_markers_hsv(img)
            assert dets[MarkerID.P0].status == SampleStatus.MISSING
            assert dets[MarkerID.P1].status == SampleStatus.MISSING
            assert dets[MarkerID.P2].status == SampleStatus.MEASURED
            err = math.hypot(dets[MarkerID.P2].x_px - 200.5, dets[MarkerID.P2].y_px - 240.5)
            assert err < 0.5

    def test_click_to_calibrate_color_range_including_red_wrap(self) -> None:
        img = _make_pendulum_frame(
            p0=(120.0, 120.0),
            p1=(240.0, 120.0),
            p2=(360.0, 120.0),
            p2_bgr=(30, 20, 245),  # Straddles hue 0/179
        )
        red_range = estimate_color_range_from_patch(img, 360.0, 120.0, radius=6)
        assert isinstance(red_range, HSVColorRange)
        assert red_range.wraps_hue is True

        mask = segment_hsv(img, red_range)
        # Red disc area must be strongly segmented; blue/green excluded.
        assert np.count_nonzero(mask[115:126, 355:366]) > 80
        assert np.count_nonzero(mask[115:126, 115:126]) == 0
        assert np.count_nonzero(mask[115:126, 235:246]) == 0

    def test_noisy_frame_still_detects_all_markers(self) -> None:
        gt_p2 = (290.4, 340.6)
        img = _make_pendulum_frame(p2=gt_p2, noise_std=10.0, seed=42)
        dets = detect_markers_hsv(img)
        assert all(dets[m].status == SampleStatus.MEASURED for m in MarkerID)
        assert math.hypot(dets[MarkerID.P2].x_px - gt_p2[0], dets[MarkerID.P2].y_px - gt_p2[1]) < 1.0

    def test_aruco_hook_graceful(self) -> None:
        detector = ArUcoMarkerDetector()
        img = _make_pendulum_frame()
        dets = detector.detect(img)
        assert all(dets[m].status == SampleStatus.MISSING for m in MarkerID)


class TestStabilization:
    def test_phase_correlation_estimates_translation(self) -> None:
        rng = np.random.default_rng(7)
        base = rng.integers(30, 200, size=(240, 320, 3), dtype=np.uint8)
        cv2.circle(base, (160, 120), 25, (240, 240, 240), -1)
        dx_true, dy_true = 6.0, -4.0
        m = np.array([[1.0, 0.0, dx_true], [0.0, 1.0, dy_true]], dtype=np.float32)
        shifted = cv2.warpAffine(base, m, (320, 240), borderMode=cv2.BORDER_REPLICATE)

        stab = CameraStabilizer(method="phase_correlation")
        stab.set_reference(base)
        _, est = stab.stabilize_frame(shifted)
        assert est.reliable is True
        assert est.dx_px == pytest.approx(dx_true, abs=0.5)
        assert est.dy_px == pytest.approx(dy_true, abs=0.5)


# ---------------------------------------------------------------------------
# Tracking: missing markers, optical flow ESTIMATED fallback, geometry, quality
# ---------------------------------------------------------------------------


class TestGeometryConstraints:
    def test_flags_arm_length_outlier(self) -> None:
        markers = {
            MarkerID.P0: MarkerDetection(MarkerID.P0, 100.0, 100.0, 0.95, SampleStatus.MEASURED),
            MarkerID.P1: MarkerDetection(MarkerID.P1, 200.0, 100.0, 0.95, SampleStatus.MEASURED),
            # P2 jumps to 220 px away instead of expected 100 px.
            MarkerID.P2: MarkerDetection(MarkerID.P2, 420.0, 100.0, 0.90, SampleStatus.MEASURED),
        }
        res = check_arm_lengths(markers, expected_L1_px=100.0, expected_L2_px=100.0, tolerance_frac=0.2)
        assert res.arm1_valid is True
        assert res.arm2_valid is False
        assert MarkerID.P2 in res.outlier_markers
        assert res.is_valid is False
        assert len(res.warnings) >= 1


class TestMarkerTracker:
    def test_missing_marker_returns_missing_never_fabricated(self) -> None:
        tracker = MarkerTracker(TrackerConfig(use_optical_flow_fallback=True, use_kalman_gating=True))

        # Frame 0 & 1: all three markers visible and moving.
        f0 = CaptureFrame(
            frame_index=0,
            timestamp=0.0,
            image=_make_pendulum_frame(p2=(300.0, 320.0)),
            source_type=FrameSourceType.SYNTHETIC,
        )
        f1 = CaptureFrame(
            frame_index=1,
            timestamp=1.0 / 60.0,
            image=_make_pendulum_frame(p2=(306.0, 318.0)),
            source_type=FrameSourceType.SYNTHETIC,
        )
        # Frame 2: P2 completely occluded/removed (flat background).
        f2 = CaptureFrame(
            frame_index=2,
            timestamp=2.0 / 60.0,
            image=_make_pendulum_frame(p2=None),
            source_type=FrameSourceType.SYNTHETIC,
        )

        obs0 = tracker.process_frame(f0)
        obs1 = tracker.process_frame(f1)
        obs2 = tracker.process_frame(f2)

        assert obs0.is_synthetic is True
        assert obs0.has_all_markers is True
        assert obs1.has_all_markers is True

        p2_det = obs2.get(MarkerID.P2)
        assert p2_det.status == SampleStatus.MISSING
        assert math.isnan(p2_det.x_px)
        assert math.isnan(p2_det.y_px)
        assert p2_det.confidence == 0.0
        assert obs2.has_all_markers is False

    def test_optical_flow_fallback_marks_estimated(self) -> None:
        tracker = MarkerTracker(
            TrackerConfig(
                use_optical_flow_fallback=True,
                max_flow_fb_error_px=2.5,
                min_flow_patch_corr=0.4,
            )
        )

        # Frame 0: normal red P2 disc.
        img0 = _make_pendulum_frame(p2=(300.0, 300.0), p2_bgr=(40, 50, 245))
        obs0 = tracker.process_frame(
            CaptureFrame(0, 0.0, img0, source_type=FrameSourceType.SYNTHETIC)
        )
        assert obs0.get(MarkerID.P2).status == SampleStatus.MEASURED

        # Frame 1: P2 moved slightly AND desaturated/shifted to gray-white so HSV misses it,
        # while the grayscale disc remains clearly trackable by optical flow!
        img1 = _make_pendulum_frame(p2=(304.0, 302.0), p2_bgr=(195, 195, 195))
        obs1 = tracker.process_frame(
            CaptureFrame(1, 1.0 / 60.0, img1, source_type=FrameSourceType.SYNTHETIC)
        )

        p2 = obs1.get(MarkerID.P2)
        assert p2.status == SampleStatus.ESTIMATED
        assert p2.status != SampleStatus.MEASURED
        assert p2.method == "optical_flow"
        assert math.hypot(p2.x_px - 304.0, p2.y_px - 302.0) < 2.0

    def test_optical_flow_helper_rejects_blank_target(self) -> None:
        img0 = _make_pendulum_frame(p0=None, p1=None, p2=(200.0, 200.0))
        img1 = _make_pendulum_frame(p0=None, p1=None, p2=None)
        flow = OpticalFlowTracker()
        res = flow.track_points(
            cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY),
            {MarkerID.P2: (200.0, 200.0)},
        )
        assert res[MarkerID.P2].status_ok is False
        assert math.isnan(res[MarkerID.P2].x_px)

    def test_kalman_gate_ignores_far_distractor(self) -> None:
        tracker = MarkerTracker(
            TrackerConfig(
                use_kalman_gating=True,
                gate_radius_px=60.0,
                use_optical_flow_fallback=False,
            )
        )
        f0 = CaptureFrame(0, 0.0, _make_pendulum_frame(p2=(300.0, 300.0)), FrameSourceType.SYNTHETIC)
        obs0 = tracker.process_frame(f0)
        assert obs0.get(MarkerID.P2).status == SampleStatus.MEASURED

        # Real P2 disappears; a red distractor appears far outside the gate.
        f1 = CaptureFrame(
            1, 1.0 / 60.0, _make_pendulum_frame(p2=(50.0, 50.0)), FrameSourceType.SYNTHETIC
        )
        obs1 = tracker.process_frame(f1)
        assert obs1.get(MarkerID.P2).status == SampleStatus.MISSING

    def test_quality_score_and_sequence_summary(self) -> None:
        tracker = MarkerTracker(TrackerConfig(use_optical_flow_fallback=False))
        obs_list = [
            tracker.process_frame(CaptureFrame(0, 0.0, _make_pendulum_frame(), FrameSourceType.SYNTHETIC)),
            tracker.process_frame(CaptureFrame(1, 0.02, _make_pendulum_frame(p2=None), FrameSourceType.SYNTHETIC)),
        ]
        q0 = evaluate_frame_quality(obs_list[0].markers)
        q1 = evaluate_frame_quality(obs_list[1].markers)
        assert 0.0 <= q1.quality_score < q0.quality_score <= 1.0
        assert q1.missing_count == 1

        summary = summarize_sequence_quality(obs_list)
        assert summary.frame_count == 2
        assert summary.complete_frame_ratio == pytest.approx(0.5)
        assert summary.per_marker_missing_ratio["P2"] == pytest.approx(0.5)
        assert summary.per_marker_missing_ratio["P0"] == pytest.approx(0.0)

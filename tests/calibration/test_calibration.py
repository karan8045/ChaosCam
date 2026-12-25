"""Unit tests for ChaosCam calibration, guided experiments, and Arrow of Time."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from chaoscam.calibration import (
    CalibrationWizard,
    calibrate_camera_checkerboard,
    calibrate_from_arm_lengths,
    calibrate_manual_ruler,
    check_camera_shift,
    check_out_of_plane_motion,
    compute_planar_homography,
    has_charuco_support,
    undistort_image,
    undistort_points,
    validate_pixels_per_meter,
)
from chaoscam.contracts.diagnostics import CalibrationData
from chaoscam.contracts.observation import FrameObservation, MarkerDetection, MarkerID, SampleStatus
from chaoscam.contracts.parameters import ModelType, PendulumParameters, SolverConfig
from chaoscam.contracts.physical_state import Trajectory
from chaoscam.core.exceptions import CalibrationError
from chaoscam.experiments import (
    EXPERIMENTS,
    ExperimentManager,
    compare_arrow_of_time,
    get_experiment,
    list_experiments,
    run_reverse_time_experiment,
)


def _make_obs(
    idx: int,
    t: float,
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float] | None = None,
    p2_missing: bool = False,
) -> FrameObservation:
    markers = {
        MarkerID.P0: MarkerDetection(MarkerID.P0, p0[0], p0[1], 0.99, SampleStatus.MEASURED),
        MarkerID.P1: MarkerDetection(MarkerID.P1, p1[0], p1[1], 0.99, SampleStatus.MEASURED),
    }
    if p2_missing or p2 is None:
        markers[MarkerID.P2] = MarkerDetection.missing(MarkerID.P2)
    else:
        markers[MarkerID.P2] = MarkerDetection(MarkerID.P2, p2[0], p2[1], 0.99, SampleStatus.MEASURED)
    return FrameObservation(frame_index=idx, timestamp=t, markers=markers, quality_score=0.99)


def _generate_planar_observations(
    n: int,
    ppm: float,
    pivot_px: tuple[float, float],
    L1: float,
    L2: float,
    rng: np.random.Generator,
    noise_px: float = 0.0,
    out_of_plane_scale: float = 1.0,
) -> list[FrameObservation]:
    obs: list[FrameObservation] = []
    for i in range(n):
        t = i / 60.0
        th1 = 0.8 * math.sin(1.7 * t)
        th2 = 1.1 * math.cos(2.3 * t)
        x1 = L1 * out_of_plane_scale * math.sin(th1)
        y1 = -L1 * math.cos(th1)
        x2 = x1 + L2 * out_of_plane_scale * math.sin(th2)
        y2 = y1 - L2 * math.cos(th2)
        p0 = (pivot_px[0] + rng.normal(0, noise_px), pivot_px[1] + rng.normal(0, noise_px))
        p1 = (pivot_px[0] + x1 * ppm + rng.normal(0, noise_px), pivot_px[1] - y1 * ppm + rng.normal(0, noise_px))
        p2 = (pivot_px[0] + x2 * ppm + rng.normal(0, noise_px), pivot_px[1] - y2 * ppm + rng.normal(0, noise_px))
        obs.append(_make_obs(i, t, p0, p1, p2))
    return obs


# ---------------------------------------------------------------------------
# Manual scale calibration tests
# ---------------------------------------------------------------------------

def test_manual_ruler_calibration_exact_and_y_flip():
    cal = calibrate_manual_ruler(
        p1_px=(540.0, 500.0),
        p2_px=(640.0, 500.0),
        reference_length_m=0.10,
        pivot_px=(640.0, 200.0),
        endpoint_uncertainty_px=1.0,
        arm1_m=0.25,
        arm2_m=0.25,
    )
    assert cal.is_valid
    assert cal.method == "manual_ruler"
    assert cal.pixels_per_meter == pytest.approx(1000.0, rel=1e-9)
    assert cal.scale_uncertainty_pct == pytest.approx(100.0 * math.sqrt(2.0) / 100.0, rel=1e-6)

    # Check +Y down (image) -> +Y up (physical)
    xm, ym = cal.pixel_to_meters(740.0, 450.0)
    assert float(xm) == pytest.approx(0.10, abs=1e-9)
    assert float(ym) == pytest.approx(-0.25, abs=1e-9)

    px, py = cal.meters_to_pixel(0.10, -0.25)
    assert float(px) == pytest.approx(740.0, abs=1e-9)
    assert float(py) == pytest.approx(450.0, abs=1e-9)


def test_manual_ruler_invalid_inputs():
    with pytest.raises(CalibrationError):
        calibrate_manual_ruler((100, 100), (100, 100), 0.10, (640, 240))
    with pytest.raises(CalibrationError):
        calibrate_manual_ruler((100, 100), (200, 100), -0.10, (640, 240))
    ok, warns = validate_pixels_per_meter(5.0)
    assert not ok
    assert warns


# ---------------------------------------------------------------------------
# Arm-length calibration tests
# ---------------------------------------------------------------------------

def test_arm_length_calibration_median_robust_and_uncertainty():
    rng = np.random.default_rng(42)
    ppm_true = 800.0
    obs = _generate_planar_observations(40, ppm_true, (640.0, 200.0), 0.25, 0.20, rng, noise_px=0.5)
    # Inject two severe outlier detections to verify median robustness.
    obs[5] = _make_obs(5, obs[5].timestamp, (640.0, 200.0), (640.0, 620.0), (900.0, 620.0))
    obs[12] = _make_obs(12, obs[12].timestamp, (640.0, 200.0), (640.0, 210.0), p2_missing=True)

    res = calibrate_from_arm_lengths(obs, arm1_m=0.25, arm2_m=0.20, min_valid_frames=10)
    assert res.calibration.pixels_per_meter == pytest.approx(ppm_true, rel=0.01)
    assert res.arm1_stats.median_px == pytest.approx(200.0, abs=1.5)
    assert res.arm2_stats is not None
    assert res.arm2_stats.median_px == pytest.approx(160.0, abs=1.5)
    assert res.calibration.scale_uncertainty_pct > 0.0
    assert res.inter_arm_discrepancy_pct is not None
    assert res.inter_arm_discrepancy_pct < 2.0


def test_arm_length_calibration_flags_high_variation_and_discrepancy():
    obs = []
    for i in range(20):
        # Deliberately oscillate apparent arm1 length strongly and give arm2 wrong scale.
        l1_px = 180.0 + (28.0 if i % 2 == 0 else -28.0)
        l2_px = 230.0  # Nominal arm2=0.25 => 920 px/m vs ~720 px/m for arm1!
        obs.append(_make_obs(i, i / 60.0, (640.0, 200.0), (640.0, 200.0 + l1_px), (640.0 + l2_px, 200.0 + l1_px)))

    res = calibrate_from_arm_lengths(obs, arm1_m=0.25, arm2_m=0.25, max_cv_pct=5.0)
    assert not res.calibration.is_valid
    assert len(res.warnings) >= 2
    assert res.inter_arm_discrepancy_pct is not None and res.inter_arm_discrepancy_pct > 3.0


# ---------------------------------------------------------------------------
# 4-point planar homography & tilted perspective recovery tests
# ---------------------------------------------------------------------------

def test_homography_exact_roundtrip():
    world_pts = np.array(
        [
            [-0.08, +0.08],
            [+0.08, +0.08],
            [+0.08, -0.08],
            [-0.08, -0.08],
        ],
        dtype=np.float64,
    )
    # Standard fronto-parallel mapping at 1000 px/m centered at (640, 240)
    img_pts = np.column_stack([640.0 + world_pts[:, 0] * 1000.0, 240.0 - world_pts[:, 1] * 1000.0])

    res = compute_planar_homography(img_pts, world_pts)
    assert res.calibration.is_valid
    assert res.reprojection_error_px < 1e-9
    assert res.calibration.pivot_px[0] == pytest.approx(640.0, abs=1e-7)
    assert res.calibration.pivot_px[1] == pytest.approx(240.0, abs=1e-7)

    xm, ym = res.calibration.pixel_to_meters(img_pts[:, 0], img_pts[:, 1])
    np.testing.assert_allclose(np.column_stack([xm, ym]), world_pts, atol=1e-9)

    px, py = res.calibration.meters_to_pixel(world_pts[:, 0], world_pts[:, 1])
    np.testing.assert_allclose(np.column_stack([px, py]), img_pts, atol=1e-7)


def test_homography_recovers_tilted_3d_perspective():
    # Build a synthetic pinhole camera viewing the vertical Z=0 swing plane (+X right, +Y UP, +Z toward camera)
    # at a 30-deg yaw & 15-deg pitch. Base rotation R_base=diag(1,-1,-1) aligns physical +Y UP with OpenCV's +Y DOWN camera.
    K = np.array([[950.0, 0.0, 640.0], [0.0, 950.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_tilt, _ = cv2.Rodrigues(np.array([math.radians(15.0), math.radians(-30.0), math.radians(4.0)], dtype=np.float64))
    R_base = np.diag([1.0, -1.0, -1.0])
    rvec, _ = cv2.Rodrigues(R_tilt @ R_base)
    tvec = np.array([0.05, -0.04, 1.15], dtype=np.float64)

    def project_world_2d(xy_m: np.ndarray) -> np.ndarray:
        obj = np.column_stack([xy_m, np.zeros((xy_m.shape[0], 1), dtype=np.float64)])
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, np.zeros(5))
        return proj.reshape(-1, 2)

    calib_world = np.array(
        [[-0.08, 0.08], [0.08, 0.08], [0.08, -0.08], [-0.08, -0.08]], dtype=np.float64
    )
    calib_img = project_world_2d(calib_world)

    res = compute_planar_homography(calib_img, calib_world, image_size=(1280, 720))
    assert res.calibration.is_valid
    assert res.reprojection_error_px < 1e-8
    assert res.aspect_distortion_ratio > 1.05

    # Verify arbitrary out-of-target pendulum points on the tilted swing plane recover sub-micrometer accuracy!
    test_world = np.array(
        [[0.0, 0.0], [0.22, -0.18], [-0.25, -0.31], [0.15, 0.24], [-0.19, -0.05]], dtype=np.float64
    )
    test_img = project_world_2d(test_world)
    rec_x, rec_y = res.calibration.pixel_to_meters(test_img[:, 0], test_img[:, 1])
    np.testing.assert_allclose(np.column_stack([rec_x, rec_y]), test_world, atol=1e-6)


def test_homography_collinear_raises():
    img_pts = np.array([[0, 0], [100, 0], [200, 0], [300, 0]], dtype=np.float64)
    wld_pts = np.array([[0, 0], [0.1, 0], [0.2, 0], [0.3, 0]], dtype=np.float64)
    with pytest.raises(CalibrationError):
        compute_planar_homography(img_pts, wld_pts)


# ---------------------------------------------------------------------------
# Out-of-plane & camera-shift warnings
# ---------------------------------------------------------------------------

def test_out_of_plane_and_camera_shift_warnings():
    rng = np.random.default_rng(7)
    ppm = 900.0
    cal = CalibrationData(pixels_per_meter=ppm, pivot_px=(640.0, 200.0), arm1_m=0.25, arm2_m=0.25)

    # Normal planar observations => no warning
    good_obs = _generate_planar_observations(30, ppm, (640.0, 200.0), 0.25, 0.25, rng, noise_px=0.2)
    oop_good = check_out_of_plane_motion(good_obs, cal, arm1_m=0.25, arm2_m=0.25)
    assert not oop_good["has_warning"]

    # Foreshortened out-of-plane swing (~30 deg out of plane -> cos(30°)=0.866)
    bad_obs = _generate_planar_observations(
        30, ppm, (640.0, 200.0), 0.25, 0.25, rng, noise_px=0.2, out_of_plane_scale=0.82
    )
    oop_bad = check_out_of_plane_motion(bad_obs, cal, arm1_m=0.25, arm2_m=0.25, tolerance_pct=4.0)
    assert oop_bad["has_warning"]
    assert oop_bad["estimated_max_angle_deg"] > 10.0

    # Shifted stationary pivot P0 => camera shift warning
    shifted_obs = [_make_obs(i, i / 60.0, (640.0 + i * 0.5, 200.0), (640.0, 425.0), (640.0, 650.0)) for i in range(15)]
    shift = check_camera_shift(shifted_obs, reference_pivot_px=(640.0, 200.0), drift_threshold_px=3.0)
    assert shift["has_warning"]
    assert shift["max_drift_px"] > 5.0


# ---------------------------------------------------------------------------
# Camera intrinsics & undistortion tests
# ---------------------------------------------------------------------------

def test_checkerboard_camera_calibration_and_undistort():
    board_size = (7, 5)
    sq = 0.03
    img_size = (1280, 720)
    K_true = np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_true = np.array([-0.15, 0.05, 0.0, 0.0, 0.0], dtype=np.float64)

    objp = np.zeros((board_size[0] * board_size[1], 3), dtype=np.float32)
    objp[:, :2] = np.mgrid[0:board_size[0], 0:board_size[1]].T.reshape(-1, 2) * sq

    poses = [
        (np.array([0.2, -0.3, 0.05]), np.array([-0.1, -0.05, 0.65])),
        (np.array([-0.25, 0.25, -0.1]), np.array([0.05, -0.08, 0.70])),
        (np.array([0.35, 0.15, 0.12]), np.array([-0.08, 0.02, 0.62])),
        (np.array([-0.15, -0.35, -0.08]), np.array([0.08, -0.02, 0.75])),
        (np.array([0.1, 0.3, 0.2]), np.array([-0.02, -0.06, 0.58])),
        (np.array([-0.3, -0.1, 0.0]), np.array([0.02, 0.03, 0.80])),
    ]
    views = [cv2.projectPoints(objp, r, t, K_true, dist_true)[0] for r, t in poses]

    res = calibrate_camera_checkerboard(
        detected_corners=views, board_size=board_size, square_size_m=sq, image_size=img_size, min_views=4
    )
    assert res.rms_reprojection_error_px < 0.05
    np.testing.assert_allclose(res.camera_matrix[0, 0], 900.0, rtol=0.02)
    np.testing.assert_allclose(res.dist_coeffs[0], -0.15, atol=0.03)

    # Undistort points round-trip check
    pts_und = undistort_points(views[0].reshape(-1, 2), res.camera_matrix, res.dist_coeffs)
    assert pts_und.shape == (board_size[0] * board_size[1], 2)

    dummy_img = np.zeros((img_size[1], img_size[0], 3), dtype=np.uint8)
    und_img = undistort_image(dummy_img, res.camera_matrix, res.dist_coeffs)
    assert und_img.shape == dummy_img.shape

    # ChArUco helper reports boolean cleanly
    assert isinstance(has_charuco_support(), bool)


# ---------------------------------------------------------------------------
# CalibrationWizard JSON save/load & validation tests
# ---------------------------------------------------------------------------

def test_calibration_wizard_save_load_json_and_validate(tmp_path: Path):
    wizard = CalibrationWizard(image_size=(1280, 720))
    world_pts = np.array([[-0.08, 0.08], [0.08, 0.08], [0.08, -0.08], [-0.08, -0.08]])
    img_pts = np.column_stack([640.0 + world_pts[:, 0] * 1000.0, 240.0 - world_pts[:, 1] * 1000.0])

    h_res = wizard.run_homography_4pt(img_pts, world_pts, arm1_m=0.25, arm2_m=0.25)
    out_file = tmp_path / "cal.json"
    wizard.save_calibration(h_res.calibration, out_file)

    raw = json.loads(out_file.read_text(encoding="utf-8"))
    assert "calibration" in raw and "schema_version" in raw

    loaded = CalibrationWizard.load_calibration(out_file)
    assert isinstance(loaded, CalibrationData)
    assert loaded.method == "homography_4pt"
    assert loaded.homography is not None
    np.testing.assert_allclose(loaded.homography, h_res.calibration.homography, atol=1e-12)

    rng = np.random.default_rng(1)
    obs = _generate_planar_observations(20, 1000.0, (640.0, 240.0), 0.25, 0.25, rng, noise_px=0.2)
    report = wizard.validate(loaded, observations=obs)
    assert report.is_valid
    assert not report.out_of_plane_warning
    assert not report.camera_shift_warning


# ---------------------------------------------------------------------------
# Guided experiments A–J & ExperimentManager tests
# ---------------------------------------------------------------------------

def test_all_ten_guided_experiments_present_and_complete(tmp_path: Path):
    expected_ids = [chr(c) for c in range(ord("A"), ord("J") + 1)]
    assert sorted(EXPERIMENTS.keys()) == expected_ids

    specs = list_experiments()
    assert len(specs) == 10
    for spec in specs:
        assert spec.title
        assert spec.objective
        assert len(spec.required_materials) >= 1
        assert len(spec.setup_instructions) >= 1
        assert spec.theory_summary
        assert len(spec.procedure_steps) >= 2
        assert spec.expected_behavior
        assert len(spec.error_sources) >= 1
        assert len(spec.limitations) >= 1
        assert spec.recommended_duration_s > 0

    spec_j = get_experiment("j")
    assert "Arrow of Time" in spec_j.title

    mgr = ExperimentManager(registry_path=tmp_path / "runs.json")
    preset = mgr.create_preset_config("C", param_overrides={"L1": 0.30})
    assert preset["params"].L1 == pytest.approx(0.30)
    assert preset["params"].model_type == ModelType.RIGID_BODY

    run = mgr.register_run("A", label="First baseline", notes="smoke test")
    mgr.update_run_metrics(run.run_id, {"mode_freq_error_pct": 0.4}, status="completed")
    mgr.save_registry()

    mgr2 = ExperimentManager(registry_path=tmp_path / "runs.json")
    loaded_run = mgr2.get_run(run.run_id)
    assert loaded_run.status == "completed"
    assert loaded_run.metrics["mode_freq_error_pct"] == pytest.approx(0.4)


# ---------------------------------------------------------------------------
# Reverse Time ("Arrow of Time") tests with standalone RK4 integrator
# ---------------------------------------------------------------------------

def _standalone_rk4_integrate(
    state0: np.ndarray,
    t_span: tuple[float, float],
    params: PendulumParameters,
    config: SolverConfig,
    t_eval: np.ndarray | None,
) -> Trajectory:
    """Self-contained RK4 solver for the uncoupled damped/undamped pendulum test."""

    def rhs(y: np.ndarray) -> np.ndarray:
        th1, w1, th2, w2 = y
        a1 = -(params.g / params.L1) * math.sin(th1) - (params.c1 / (params.m1 * params.L1**2)) * w1
        a2 = -(params.g / params.L2) * math.sin(th2) - (params.c2 / (params.m2 * params.L2**2)) * w2
        return np.array([w1, a1, w2, a2], dtype=np.float64)

    t0, tf = t_span
    ts = t_eval if t_eval is not None else np.linspace(t0, tf, 201)
    states = np.zeros((ts.shape[0], 4), dtype=np.float64)
    y = np.asarray(state0, dtype=np.float64).copy()
    states[0] = y
    substeps = 20
    for i in range(1, ts.shape[0]):
        h = (ts[i] - ts[i - 1]) / substeps
        for _ in range(substeps):
            k1 = rhs(y)
            k2 = rhs(y + 0.5 * h * k1)
            k3 = rhs(y + 0.5 * h * k2)
            k4 = rhs(y + h * k3)
            y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        states[i] = y
    return Trajectory(timestamps=ts, states=states, params=params, solver="RK4_TEST")


def test_reverse_time_conservative_vs_damped_vs_perturbed():
    base = PendulumParameters(m1=0.1, m2=0.1, L1=0.25, L2=0.25, g=9.80665)
    comp = compare_arrow_of_time(
        state0=(1.2, 0.3, 0.9, -0.4),
        duration_s=2.0,
        base_params=base,
        damping_c1=0.02,
        damping_c2=0.01,
        perturbation_rad=1e-2,
        reversibility_tol=1e-3,
        integrate_fn=_standalone_rk4_integrate,
    )
    assert comp.conservative.is_reversible
    assert comp.conservative.full_state_return_error < 1e-7
    assert comp.conservative.position_return_error_m < 1e-7

    assert not comp.damped.is_reversible
    assert comp.damped.full_state_return_error > 0.1

    assert not comp.perturbed.is_reversible
    assert comp.perturbed.full_state_return_error > 1e-3
    assert "Arrow of Time" in comp.summary

    # Verify velocity re-flip works accurately for non-zero initial velocity.
    res_single = run_reverse_time_experiment(
        (0.5, 1.2, -0.7, -0.8),
        1.5,
        base,
        integrate_fn=_standalone_rk4_integrate,
    )
    np.testing.assert_allclose(res_single.returned_reflip_state, np.array([0.5, 1.2, -0.7, -0.8]), atol=1e-7)

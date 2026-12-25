"""Scientific validation tests for the independent SymPy oracle, analytical limits,
ground-truth trajectory generator, synthetic video generator, and benchmarks.

These tests verify Agent 09's independent validation suite directly and include
optional cross-checks against ``chaoscam.physics`` when available.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from chaoscam.contracts.parameters import ModelType, PendulumParameters
from chaoscam.validation.analytical_limits import (
    LORENZ_REFERENCE_LYAPUNOV,
    derive_point_mass_symbolic,
    derive_rigid_body_symbolic,
    harmonic_oscillator_expected_lyapunov,
    harmonic_oscillator_rhs,
    harmonic_oscillator_solution,
    linearized_jacobian,
    lorenz_fixed_points,
    lorenz_jacobian,
    lorenz_rhs,
    normal_mode_eigenvectors,
    normal_mode_frequencies,
    normal_mode_trajectory,
    stable_linear_system_expected_lyapunov,
    stable_linear_system_rhs,
    stable_linear_system_solution,
    static_equilibrium_residual,
    sympy_derivatives,
    sympy_energy,
    verify_rigid_body_limit_symbolic,
    viscous_dissipation_integral,
    viscous_dissipation_power,
)
from chaoscam.validation.benchmarks import format_benchmark_markdown, run_benchmarks
from chaoscam.validation.ground_truth import (
    GroundTruthTrajectory,
    generate_ground_truth_trajectory,
)
from chaoscam.validation.synthetic_video import (
    SyntheticVideoConfig,
    generate_synthetic_video,
)


def _locate_bgr_centroid(frame: np.ndarray, target_bgr: tuple[int, int, int], tol: float = 40.0) -> tuple[float, float] | None:
    """Simple independent BGR color centroid detector for synthetic marker verification."""
    diff = np.linalg.norm(frame.astype(np.float32) - np.asarray(target_bgr, dtype=np.float32), axis=2)
    mask = diff < tol
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return float(np.mean(xs)), float(np.mean(ys))


def test_validation_modules_do_not_import_physics() -> None:
    """Guarantee independent oracle modules never import chaoscam.physics."""
    validation_dir = Path(__file__).resolve().parents[2] / "src" / "chaoscam" / "validation"
    for filename in ("analytical_limits.py", "ground_truth.py", "synthetic_video.py"):
        src = (validation_dir / filename).read_text(encoding="utf-8")
        assert "import chaoscam.physics" not in src
        assert "from chaoscam.physics" not in src


def test_sympy_symbolic_derivations_and_rigid_body_limit() -> None:
    """TEST 06 (symbolic): rigid-body EOMs reduce identically to point-mass EOMs."""
    pm = derive_point_mass_symbolic()
    rb = derive_rigid_body_symbolic()
    assert pm.mass_matrix.shape == (2, 2)
    assert rb.mass_matrix.shape == (2, 2)

    check = verify_rigid_body_limit_symbolic()
    assert check["is_exact"] is True
    assert check["energy_diff"] == 0


def test_rigid_body_limit_numerical_precision() -> None:
    """TEST 06 (numerical): r1=L1, r2=L2, I1=I2=0 matches point mass to < 1e-13."""
    pm_params = PendulumParameters(
        m1=0.35, m2=0.22, L1=0.41, L2=0.29, g=9.80665, c1=0.02, c2=0.015,
        model_type=ModelType.POINT_MASS,
    )
    rb_params = PendulumParameters(
        m1=0.35, m2=0.22, L1=0.41, L2=0.29, g=9.80665, c1=0.02, c2=0.015,
        model_type=ModelType.RIGID_BODY,
        r1=0.41, r2=0.29, I1=0.0, I2=0.0,
    )

    rng = np.random.default_rng(123)
    for _ in range(15):
        state = rng.uniform([-math.pi, -6.0, -math.pi, -6.0], [math.pi, 6.0, math.pi, 6.0])
        d_pm = sympy_derivatives(state, pm_params)
        d_rb = sympy_derivatives(state, rb_params)
        assert np.max(np.abs(d_pm - d_rb)) < 1e-13

        e_pm = sympy_energy(state, pm_params)
        e_rb = sympy_energy(state, rb_params)
        assert abs(float(e_pm["total"]) - float(e_rb["total"])) < 1e-14


def test_01_static_equilibrium() -> None:
    """TEST 01: hanging (0,0,0,0) and inverted (pi,0,pi,0) equilibria stay at rest."""
    params = PendulumParameters(m1=0.2, m2=0.15, L1=0.3, L2=0.25, g=9.80665)
    assert static_equilibrium_residual(params) < 1e-15
    assert static_equilibrium_residual(params, np.array([math.pi, 0.0, math.pi, 0.0])) < 1e-14

    gt = generate_ground_truth_trajectory(
        params=params,
        state0=np.zeros(4),
        t_span=(0.0, 10.0),
        dt=0.05,
    )
    assert gt.is_synthetic is True
    assert np.max(np.abs(gt.states)) < 1e-14


def test_02_03_geometric_constraints_and_energy_conservation() -> None:
    """TEST 02 & 03: arm lengths < 1e-12 m and conservative energy drift < 1e-9 J over 20 s."""
    params = PendulumParameters(m1=0.2, m2=0.15, L1=0.3, L2=0.25, g=9.80665)
    state0 = np.array([1.4, 0.2, -0.9, -0.3])
    gt = generate_ground_truth_trajectory(
        params=params,
        state0=state0,
        t_span=(0.0, 20.0),
        dt=0.02,
        rtol=1e-11,
        atol=1e-13,
        max_step=0.01,
    )
    assert gt.is_synthetic is True
    assert gt.metadata["max_arm1_constraint_error_m"] < 1e-12
    assert gt.metadata["max_arm2_constraint_error_m"] < 1e-12
    assert gt.metadata["max_energy_drift_j"] < 1e-9


def test_04_viscous_dissipation_power_integral() -> None:
    """TEST 04: viscous dissipation integral matches E(t) - E(0)."""
    params = PendulumParameters(m1=0.2, m2=0.2, L1=0.3, L2=0.3, g=9.80665, c1=0.03, c2=0.02)
    state0 = np.array([1.2, 0.5, -0.7, -0.8])
    gt = generate_ground_truth_trajectory(
        params=params,
        state0=state0,
        t_span=(0.0, 5.0),
        dt=0.002,
        rtol=1e-11,
        atol=1e-13,
        max_step=0.005,
    )
    delta_e = gt.energy - gt.energy[0]
    diss_int = viscous_dissipation_integral(gt.timestamps, gt.states, params)
    assert float(delta_e[-1]) < -1e-2  # genuinely loses energy
    assert np.all(viscous_dissipation_power(gt.states, params) <= 0.0)
    err_fine = float(np.max(np.abs(delta_e - diss_int)))
    assert err_fine < 5e-5
    assert err_fine / abs(float(delta_e[-1])) < 1e-4

    # Verify O(dt^2) convergence of trapezoidal quadrature (proves exact power balance).
    gt_coarse = generate_ground_truth_trajectory(
        params=params,
        state0=state0,
        t_span=(0.0, 5.0),
        dt=0.004,
        rtol=1e-11,
        atol=1e-13,
        max_step=0.005,
    )
    err_coarse = float(
        np.max(
            np.abs(
                (gt_coarse.energy - gt_coarse.energy[0])
                - viscous_dissipation_integral(gt_coarse.timestamps, gt_coarse.states, params)
            )
        )
    )
    assert 3.8 <= (err_coarse / err_fine) <= 4.2


def test_05_small_angle_normal_modes_and_jacobian() -> None:
    """TEST 05: small-angle equal-m,L frequencies match sqrt((g/L)*(2 +/- sqrt(2)))."""
    g = 9.80665
    L = 0.25
    params = PendulumParameters(m1=0.1, m2=0.1, L1=L, L2=L, g=g)
    w_slow, w_fast = normal_mode_frequencies(g, L)
    assert math.isclose(w_slow**2, (g / L) * (2.0 - math.sqrt(2.0)), rel_tol=1e-14)
    assert math.isclose(w_fast**2, (g / L) * (2.0 + math.sqrt(2.0)), rel_tol=1e-14)

    e_slow, e_fast = normal_mode_eigenvectors()
    assert math.isclose(float(e_slow[1] / e_slow[0]), math.sqrt(2.0), rel_tol=1e-14)
    assert math.isclose(float(e_fast[1] / e_fast[0]), -math.sqrt(2.0), rel_tol=1e-14)

    # Verify SymPy linearized Jacobian eigenvalues match exact normal-mode frequencies.
    jac = linearized_jacobian(params)
    eps = 1e-6
    jac_fd = np.zeros((4, 4), dtype=np.float64)
    for j in range(4):
        dp = np.zeros(4)
        dp[j] = eps
        jac_fd[:, j] = (sympy_derivatives(dp, params) - sympy_derivatives(-dp, params)) / (2.0 * eps)
    assert np.max(np.abs(jac - jac_fd)) < 1e-9

    eigvals = np.linalg.eigvals(jac)
    assert np.max(np.abs(eigvals.real)) < 1e-12
    pos_imag = sorted(abs(ev.imag) for ev in eigvals if ev.imag > 0)
    assert math.isclose(pos_imag[0], w_slow, rel_tol=1e-12)
    assert math.isclose(pos_imag[1], w_fast, rel_tol=1e-12)

    # Verify nonlinear DOP853 agrees tightly with analytical small-angle solution & frequency.
    amp = 0.005
    for mode, omega in (("slow", w_slow), ("fast", w_fast)):
        t_eval = np.linspace(0.0, 4.0, 4001)
        analytic = normal_mode_trajectory(t_eval, params, mode=mode, amplitude=amp)
        gt = generate_ground_truth_trajectory(
            params=params,
            state0=analytic[0],
            t_span=(0.0, 4.0),
            t_eval=t_eval,
        )
        max_rel_angle_err = np.max(np.abs(gt.states[:, [0, 2]] - analytic[:, [0, 2]])) / (amp * math.sqrt(2.0))
        assert max_rel_angle_err < 5e-3  # < 0.5%

        # Estimate dominant frequency from positive-going zero crossings of theta1.
        th1 = gt.states[:, 0]
        crossings = []
        for i in range(len(th1) - 1):
            if th1[i] <= 0.0 < th1[i + 1]:
                frac = -th1[i] / (th1[i + 1] - th1[i])
                crossings.append(t_eval[i] + frac * (t_eval[i + 1] - t_eval[i]))
        assert len(crossings) >= 2
        est_period = float(np.mean(np.diff(crossings)))
        est_omega = 2.0 * math.pi / est_period
        assert abs(est_omega - omega) / omega < 5e-3  # < 0.5%


def test_ground_truth_npz_round_trip(tmp_path: Path) -> None:
    """GroundTruthTrajectory persists and reloads cleanly with is_synthetic=True."""
    params = PendulumParameters(m1=0.2, m2=0.1, L1=0.3, L2=0.2, model_type=ModelType.RIGID_BODY)
    gt = generate_ground_truth_trajectory(params, [0.8, 0.0, -0.4, 0.2], (0.0, 1.0), dt=0.05)
    npz_path = tmp_path / "gt.npz"
    gt.save_npz(npz_path)

    loaded = GroundTruthTrajectory.load_npz(npz_path)
    assert loaded.is_synthetic is True
    assert loaded.params.model_type == ModelType.RIGID_BODY
    np.testing.assert_allclose(loaded.timestamps, gt.timestamps)
    np.testing.assert_allclose(loaded.states, gt.states)
    np.testing.assert_allclose(loaded.energy, gt.energy)


def test_benchmark_oracles_harmonic_linear_lorenz() -> None:
    """Verify harmonic oscillator, stable linear system, and Lorenz-63 independent oracles."""
    # Harmonic oscillator
    omega = 2.5
    t = np.linspace(0.0, 2.0, 50)
    ho_sol = harmonic_oscillator_solution(t, x0=1.2, v0=-0.4, omega=omega)
    assert np.allclose(harmonic_oscillator_rhs(0.0, ho_sol[0], omega), [ho_sol[0, 1], -(omega**2) * ho_sol[0, 0]])
    energies = 0.5 * (ho_sol[:, 1] ** 2 + (omega**2) * ho_sol[:, 0] ** 2)
    assert np.max(np.abs(energies - energies[0])) < 1e-13
    assert harmonic_oscillator_expected_lyapunov() == (0.0, 0.0)

    # Stable linear system
    rates = (-0.7, -3.1)
    s0 = np.array([2.0, -1.5])
    ls_sol = stable_linear_system_solution(t, s0, rates)
    assert np.allclose(stable_linear_system_rhs(0.0, ls_sol[0], rates), rates * s0)
    assert np.all(np.abs(ls_sol[-1]) < np.abs(ls_sol[0]))
    assert stable_linear_system_expected_lyapunov(rates) == (-0.7, -3.1)

    # Lorenz-63
    sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0
    for fp in lorenz_fixed_points(sigma, rho, beta):
        assert np.max(np.abs(lorenz_rhs(0.0, fp, sigma, rho, beta))) < 1e-12

    test_pt = np.array([1.5, -2.3, 25.4])
    jac = lorenz_jacobian(test_pt, sigma, rho, beta)
    # Phase-space divergence equals trace(J) == -(sigma + 1 + beta)
    assert math.isclose(float(np.trace(jac)), -(sigma + 1.0 + beta), rel_tol=1e-14)
    assert math.isclose(sum(LORENZ_REFERENCE_LYAPUNOV), -(sigma + 1.0 + beta), abs_tol=1e-3)

    # Finite-difference check on Lorenz Jacobian
    eps = 1e-6
    jac_fd = np.zeros((3, 3), dtype=np.float64)
    for j in range(3):
        dp = np.zeros(3)
        dp[j] = eps
        jac_fd[:, j] = (lorenz_rhs(0.0, test_pt + dp) - lorenz_rhs(0.0, test_pt - dp)) / (2.0 * eps)
    assert np.max(np.abs(jac - jac_fd)) < 1e-8


def test_cross_check_against_chaoscam_physics_if_available() -> None:
    """When chaoscam.physics is installed, cross-verify against SymPy oracle."""
    lagrangian = pytest.importorskip("chaoscam.physics.lagrangian")
    energy_mod = pytest.importorskip("chaoscam.physics.energy")

    rng = np.random.default_rng(7)
    for model_type in (ModelType.POINT_MASS, ModelType.RIGID_BODY):
        params = PendulumParameters(
            m1=0.25, m2=0.18, L1=0.32, L2=0.27, g=9.80665, c1=0.02, c2=0.01,
            model_type=model_type,
        )
        for _ in range(10):
            state = rng.uniform([-math.pi, -5.0, -math.pi, -5.0], [math.pi, 5.0, math.pi, 5.0])
            d_oracle = sympy_derivatives(state, params)
            d_phys = lagrangian.derivatives(state, params)
            assert np.max(np.abs(d_oracle - d_phys)) < 1e-12

            e_oracle = float(sympy_energy(state, params)["total"])
            e_phys = float(energy_mod.compute_energy(state, params)["total"])
            assert abs(e_oracle - e_phys) < 1e-13


def test_synthetic_video_clean_accuracy_and_metadata(tmp_path: Path) -> None:
    """Clean synthetic video exports accurate BGR markers, JSON/NPZ/calibration, is_synthetic=True."""
    params = PendulumParameters(m1=0.1, m2=0.1, L1=0.25, L2=0.25)
    video_path = tmp_path / "clean.mp4"
    info = generate_synthetic_video(
        video_path,
        params,
        state0=[1.0, 0.0, -0.5, 0.0],
        config=SyntheticVideoConfig(
            width=640,
            height=480,
            fps=30.0,
            duration_s=0.5,
            marker_radius_px=10,
            arm_thickness_px=2,
            draw_arms=True,
            fourcc="MJPG",
        ),
    )

    assert info["is_synthetic"] is True
    assert info["written_frame_count"] == 15
    assert info["nominal_frame_count"] == 15
    assert info["dropped_frame_indices"] == []

    # Verify exported JSON, NPZ, and calibration JSON all carry is_synthetic=True.
    gt_json = json.loads(Path(info["ground_truth_json_path"]).read_text(encoding="utf-8"))
    assert gt_json["is_synthetic"] is True
    assert len(gt_json["timestamps"]) == 15

    cal_json = json.loads(Path(info["calibration_json_path"]).read_text(encoding="utf-8"))
    assert cal_json["is_synthetic"] is True

    with np.load(info["ground_truth_npz_path"], allow_pickle=False) as data:
        assert bool(data["is_synthetic"]) is True
        assert data["states"].shape == (15, 4)
        assert data["occlusion_mask"].shape == (15, 3)

    # Read back frames and verify P0(B), P1(G), P2(R) centroids match ground truth (< 1.5 px under MJPG).
    cap = cv2.VideoCapture(info["video_path"])
    assert cap.isOpened()
    read_count = 0
    errors_px: list[float] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            assert frame.shape == (480, 640, 3)
            for mid, bgr in (("P0", (255, 0, 0)), ("P1", (0, 255, 0)), ("P2", (0, 0, 255))):
                det = _locate_bgr_centroid(frame, bgr, tol=80.0)
                assert det is not None, f"Marker {mid} missing in clean frame {read_count}"
                gt_xy = info["markers_px"][mid][read_count]
                errors_px.append(math.hypot(det[0] - gt_xy[0], det[1] - gt_xy[1]))
            read_count += 1
    finally:
        cap.release()

    assert read_count == 15
    assert float(np.median(errors_px)) < 1.0


def test_synthetic_video_occlusion_drops_and_degradations(tmp_path: Path) -> None:
    """Synthetic video properly executes occlusion, frame drops, noise, blur, shake, and lighting."""
    params = PendulumParameters(m1=0.1, m2=0.1, L1=0.25, L2=0.25)
    video_path = tmp_path / "degraded.avi"
    info = generate_synthetic_video(
        video_path,
        params,
        state0=[1.2, 0.3, -0.7, -0.2],
        config=SyntheticVideoConfig(
            width=320,
            height=240,
            fps=30.0,
            duration_s=1.0,
            sensor_noise_std=4.0,
            gaussian_blur_sigma=0.8,
            motion_blur_kernel=5,
            camera_shake_px=1.5,
            lighting_variation_amp=0.15,
            lighting_gradient=0.05,
            occlusion_ranges=((4, 6),),
            occluded_markers=("P2",),
            drop_frame_indices=(2, 10, 11, 20),
            fourcc="MJPG",
            seed=99,
        ),
    )

    assert info["is_synthetic"] is True
    assert info["nominal_frame_count"] == 30
    assert info["dropped_frame_indices"] == [2, 10, 11, 20]
    assert info["written_frame_count"] == 26
    assert len(info["timestamps"]) == 26

    # Check occlusion mask lines up with kept nominal indices 4, 5, 6.
    occ_p2 = info["occlusion_mask"][:, 2]
    kept = info["kept_nominal_indices"]
    occluded_nominal = [kept[i] for i, flag in enumerate(occ_p2) if flag]
    assert occluded_nominal == [4, 5, 6]
    assert np.all(~info["occlusion_mask"][:, 0])
    assert np.all(~info["occlusion_mask"][:, 1])

    # Confirm actual video frame count and that occluded frames hide red P2 marker.
    cap = cv2.VideoCapture(info["video_path"])
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
    finally:
        cap.release()

    assert len(frames) == 26
    for i, flag in enumerate(occ_p2):
        if flag:
            assert _locate_bgr_centroid(frames[i], (0, 0, 255), tol=90.0) is None


def test_benchmarks_runner_returns_real_measured_results() -> None:
    """Benchmark runner returns structured dict with real positive timings and metadata."""
    res = run_benchmarks(include_optional=True)
    assert res["metadata"]["is_measured"] is True
    assert "python_version" in res["metadata"]

    for required in ("oracle_derivatives", "oracle_dop853", "synthetic_video_generation"):
        entry = res["benchmarks"][required]
        assert entry["status"] == "ok"
        assert entry["elapsed_ms"] > 0.0
        assert entry["peak_memory_kb"] >= 0.0

    md = format_benchmark_markdown(res)
    assert "| Benchmark | Status |" in md
    assert "oracle_derivatives" in md

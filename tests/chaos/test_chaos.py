"""Comprehensive tests for chaoscam.chaos and chaoscam.nonlinear subsystems."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from chaoscam.chaos import (
    ChaosMapConfig,
    StateNormConfig,
    analyze_butterfly_effect,
    benettin_largest_lyapunov,
    compute_divergence_curve,
    dimensionless_norm,
    fit_exponential_region,
    generate_chaos_map,
    kaplan_yorke_dimension,
    lorenz_jacobian,
    lorenz_rhs,
    rosenstein_lyapunov,
    state_difference,
    variational_lyapunov_spectrum,
)
from chaoscam.contracts.parameters import PendulumParameters
from chaoscam.nonlinear import (
    compute_poincare_section,
    compute_recurrence_matrix,
    delay_embed,
    estimate_delay_ami,
    estimate_delay_autocorrelation,
    extract_phase_plane,
    false_nearest_neighbors,
    integrate_poincare_section,
    phase_space_summary,
)


# ---------------------------------------------------------------------------
# Divergence & Norm Utilities
# ---------------------------------------------------------------------------


def test_state_difference_wraps_angles_only() -> None:
    a = np.array([np.pi - 0.1, 2.0, -np.pi + 0.05, -1.0])
    b = np.array([-np.pi + 0.1, 1.5, np.pi - 0.05, 0.5])
    diff = state_difference(a, b, wrap_indices=(0, 2))
    assert np.isclose(diff[0], -0.2, atol=1e-12)
    assert np.isclose(diff[1], 0.5, atol=1e-12)
    assert np.isclose(diff[2], 0.1, atol=1e-12)
    assert np.isclose(diff[3], -1.5, atol=1e-12)


def test_dimensionless_norm_uses_characteristic_omega_scale() -> None:
    params = PendulumParameters(L1=0.25, g=10.0)
    cfg = StateNormConfig.for_pendulum(params)
    omega_scale = np.sqrt(10.0 / 0.25)
    assert np.isclose(cfg.scales[1], omega_scale)
    diff = np.array([0.0, omega_scale, 0.0, 0.0])
    assert np.isclose(dimensionless_norm(diff, params=params), 1.0)


def test_fit_exponential_region_never_forces_positive_slope() -> None:
    t = np.linspace(0.0, 10.0, 200)
    # Decaying curve -> negative slope reported honestly
    y_decay = -0.35 * t + 1.0
    res_dec = fit_exponential_region(t, y_decay)
    assert res_dec.is_valid
    assert res_dec.status == "decaying"
    assert res_dec.slope is not None and np.isclose(res_dec.slope, -0.35, atol=1e-9)

    # Constant curve -> flat status, zero slope
    y_flat = np.full_like(t, -2.0)
    res_flat = fit_exponential_region(t, y_flat)
    assert res_flat.status == "flat"
    assert res_flat.slope == 0.0

    # Pure exponential growth with saturation plateau
    y_grow = np.minimum(0.5 * t - 5.0, 0.0)
    res_grow = fit_exponential_region(t, y_grow, saturation_fraction=0.85)
    assert res_grow.status == "ok"
    assert res_grow.slope is not None and np.isclose(res_grow.slope, 0.5, atol=1e-2)
    assert res_grow.r_squared is not None and res_grow.r_squared > 0.99


# ---------------------------------------------------------------------------
# Variational QR Full Spectrum Benchmarks
# ---------------------------------------------------------------------------


def test_variational_qr_stable_linear_system() -> None:
    a_mat = np.array([[-0.5, 0.0], [0.0, -2.0]], dtype=np.float64)
    res = variational_lyapunov_spectrum(
        np.array([1.0, -1.0]),
        rhs=lambda y: a_mat @ y,
        jacobian=lambda _y: a_mat,
        total_time=12.0,
        transient_time=0.0,
        qr_dt=0.2,
    )
    assert res.status == "converged"
    assert res.exponent is not None and np.isclose(res.exponent, -0.5, atol=1e-3)
    assert res.spectrum is not None
    assert np.allclose(res.spectrum, [-0.5, -2.0], atol=1e-3)
    assert np.isclose(kaplan_yorke_dimension(res.spectrum), 0.0)


def test_variational_qr_harmonic_oscillator_zero_spectrum() -> None:
    omega = 2.0
    a_mat = np.array([[0.0, 1.0], [-(omega**2), 0.0]], dtype=np.float64)
    res = variational_lyapunov_spectrum(
        np.array([1.0, 0.0]),
        rhs=lambda y: a_mat @ y,
        jacobian=None,  # exercise finite-difference Jacobian fallback!
        total_time=50.0,
        transient_time=0.0,
        qr_dt=0.2,
    )
    assert res.status == "converged"
    assert res.spectrum is not None
    assert np.allclose(res.spectrum, [0.0, 0.0], atol=2e-2)
    assert res.metadata["jacobian_source"] == "finite_difference"


def test_variational_qr_lorenz_attractor() -> None:
    res = variational_lyapunov_spectrum(
        np.array([1.0, 1.0, 1.0]),
        rhs=lorenz_rhs,
        jacobian=lorenz_jacobian,
        total_time=150.0,
        transient_time=10.0,
        qr_dt=0.1,
        rtol=1e-9,
        atol=1e-11,
    )
    assert res.status == "converged", res.notes
    assert res.spectrum is not None and len(res.spectrum) == 3
    lam1, lam2, lam3 = res.spectrum
    assert abs(lam1 - 0.9056) < 0.08, f"Unexpected Lorenz lambda1={lam1}"
    assert abs(lam2) < 0.08, f"Unexpected Lorenz lambda2={lam2}"
    # Sum of Lorenz exponents equals -(sigma + 1 + beta) = -13.6667
    expected_sum = -(10.0 + 1.0 + 8.0 / 3.0)
    assert abs((lam1 + lam2 + lam3) - expected_sum) < 0.05
    d_ky = kaplan_yorke_dimension(res.spectrum)
    assert 2.0 < d_ky < 2.15


def test_variational_qr_double_pendulum_symplectic_pairing() -> None:
    params = PendulumParameters(m1=1.0, m2=1.0, L1=1.0, L2=1.0, g=9.81)
    # High-energy conservative state
    state0 = np.array([2.2, 0.0, 2.2, 0.0])
    res = variational_lyapunov_spectrum(
        state0,
        params=params,
        total_time=25.0,
        transient_time=0.0,
        qr_dt=0.05,
        rtol=1e-9,
        atol=1e-11,
    )
    assert res.spectrum is not None and len(res.spectrum) == 4
    # Conservative Hamiltonian system: sum of Lyapunov exponents ~= 0
    assert abs(sum(res.spectrum)) < 0.05
    assert res.metadata["jacobian_source"] == "lagrangian_analytic"


# ---------------------------------------------------------------------------
# Benettin Two-Trajectory Method A
# ---------------------------------------------------------------------------


def test_benettin_double_pendulum_chaotic_vs_small_angle() -> None:
    params = PendulumParameters(m1=1.0, m2=1.0, L1=1.0, L2=1.0, g=9.81)

    # Regular small-angle oscillation -> near-zero exponent (never forced positive!)
    res_reg = benettin_largest_lyapunov(
        np.array([0.05, 0.0, 0.04, 0.0]),
        params=params,
        d0=1e-7,
        renorm_dt=0.05,
        total_time=20.0,
        transient_time=0.0,
    )
    assert res_reg.time_series_lambda is not None
    reg_val = res_reg.metadata["raw_exponent"]
    assert abs(reg_val) < 0.15, f"Small-angle pendulum should have ~0 lambda, got {reg_val}"

    # High-energy chaotic initial condition -> clearly positive exponent
    res_chaos = benettin_largest_lyapunov(
        np.array([2.4, 0.0, -1.6, 0.0]),
        params=params,
        d0=1e-7,
        renorm_dt=0.05,
        total_time=30.0,
        transient_time=1.0,
    )
    assert res_chaos.time_series_lambda is not None
    chaos_val = res_chaos.metadata["raw_exponent"]
    assert chaos_val > 0.4, f"Expected clearly positive chaotic lambda, got {chaos_val}"
    assert chaos_val > reg_val + 0.35


# ---------------------------------------------------------------------------
# Rosenstein Experimental Estimator Method C (Honest Controls!)
# ---------------------------------------------------------------------------


def test_rosenstein_negative_control_noisy_sine_wave() -> None:
    rng = np.random.default_rng(42)
    dt = 0.02
    t = np.arange(0.0, 40.0, dt)
    signal = np.sin(2.0 * np.pi * 0.5 * t) + 0.05 * rng.standard_normal(t.size)

    res = rosenstein_lyapunov(signal, timestamps=t, seed=42)
    # Must NOT falsely report converged strong chaos on a noisy sine wave!
    assert res.status == "inconclusive", f"Expected inconclusive on noisy sine, got {res.status}: {res.notes}"
    assert res.exponent is None
    assert res.time_series_t is not None and res.time_series_lambda is not None


def test_rosenstein_negative_control_decaying_pendulum_like() -> None:
    dt = 0.02
    t = np.arange(0.0, 30.0, dt)
    signal = np.exp(-0.15 * t) * np.sin(2.0 * np.pi * 0.6 * t)

    res = rosenstein_lyapunov(signal, timestamps=t)
    assert res.status == "inconclusive"
    assert res.exponent is None
    assert res.metadata["stationarity_ratio"] < 0.5


def test_rosenstein_short_and_non_monotonic_validation() -> None:
    res_short = rosenstein_lyapunov(np.sin(np.linspace(0, 2, 10)), dt=0.1)
    assert res_short.status == "inconclusive"
    assert res_short.exponent is None

    bad_t = np.array([0.0, 0.1, 0.05, 0.2] * 10)
    res_bad_t = rosenstein_lyapunov(np.sin(bad_t), timestamps=bad_t)
    assert res_bad_t.status == "failed"


def test_rosenstein_lorenz_time_series() -> None:
    from scipy.integrate import solve_ivp

    dt = 0.02
    sol = solve_ivp(
        lambda _t, y: lorenz_rhs(y),
        (0.0, 120.0),
        np.array([1.0, 1.0, 1.0]),
        method="DOP853",
        t_eval=np.arange(0.0, 120.0, dt),
        rtol=1e-9,
        atol=1e-11,
    )
    # Discard transient
    t = sol.t[1000:] - sol.t[1000]
    x = sol.y[0, 1000:]

    res = rosenstein_lyapunov(
        x,
        timestamps=t,
        embedding_dim=3,
        delay_samples=8,
        max_lag_steps=150,
        seed=0,
    )
    assert res.status == "converged", res.notes
    assert res.exponent is not None
    assert 0.55 < res.exponent < 1.35, f"Expected Lorenz lambda1 ~ 0.9, got {res.exponent}"
    assert res.confidence_interval is not None and res.confidence_interval[0] > 0.0


# ---------------------------------------------------------------------------
# Butterfly Effect Divergence Analyzer
# ---------------------------------------------------------------------------


def test_butterfly_effect_and_precision_floor_warning() -> None:
    params = PendulumParameters(m1=1.0, m2=1.0, L1=1.0, L2=1.0, g=9.81)
    state0 = np.array([2.2, 0.0, -1.5, 0.0])
    res = analyze_butterfly_effect(
        state0,
        params,
        perturbation_scales=(1e-2, 1e-5, 1e-11),
        total_time=4.0,
        dt=0.02,
        rtol=1e-9,
        atol=1e-11,
    )
    assert len(res.runs) == 3
    assert res.runs[0].precision_floor_warning is False
    assert res.runs[2].precision_floor_warning is True
    assert res.runs[0].endpoint_xy2_sep_m >= 0.0
    assert res.runs[0].divergence_curve.separation.shape == res.reference_timestamps.shape


# ---------------------------------------------------------------------------
# Interactive Chaos Map (Small 16x16 Grid + Cancellation + Constant Energy)
# ---------------------------------------------------------------------------


def test_chaos_map_small_grid_and_cancellation() -> None:
    params = PendulumParameters(m1=1.0, m2=1.0, L1=1.0, L2=1.0, g=9.81)
    progress_calls: list[tuple[int, int]] = []
    cfg = ChaosMapConfig(
        theta1_range=(-0.5, 0.5),
        theta2_range=(-0.5, 0.5),
        nx=16,
        ny=16,
        total_time=1.0,
        diagnostic="ftle",
        params=params,
        n_workers=1,
    )
    res = generate_chaos_map(cfg, progress_callback=lambda c, t: progress_calls.append((c, t)))
    assert not res.cancelled
    assert res.values.shape == (16, 16)
    assert res.completed_cells == 256
    assert np.all(np.isfinite(res.values))
    assert progress_calls[-1] == (256, 256)

    # Test cooperative cancellation
    cancel_ev = threading.Event()
    cancel_ev.set()
    res_cancel = generate_chaos_map(cfg, cancel_event=cancel_ev)
    assert res_cancel.cancelled
    assert res_cancel.completed_cells == 0


def test_chaos_map_constant_energy_masks_forbidden_cells() -> None:
    params = PendulumParameters(m1=1.0, m2=1.0, L1=1.0, L2=1.0, g=9.81)
    # Potential at (0, 0) is -2*m*g*L = -19.62 J; at (pi, pi) is +19.62 J
    cfg = ChaosMapConfig(
        theta1_range=(0.0, np.pi),
        theta2_range=(0.0, np.pi),
        nx=4,
        ny=4,
        total_time=0.5,
        diagnostic="max_ke",
        params=params,
        constant_energy_target=-15.0,
    )
    res = generate_chaos_map(cfg)
    assert np.isfinite(res.values[0, 0])  # downward state allowed
    assert np.isnan(res.values[-1, -1])  # inverted state forbidden


# ---------------------------------------------------------------------------
# Nonlinear Analysis: Embedding, Phase Space, Poincaré, Recurrence
# ---------------------------------------------------------------------------


def test_embedding_delay_and_fnn_on_sine_wave() -> None:
    dt = 0.05
    t = np.arange(0.0, 40.0, dt)
    x = np.sin(2.0 * np.pi * 0.5 * t)

    acf_res = estimate_delay_autocorrelation(x, max_lag=40, method="first_zero")
    # Quarter period of 0.5 Hz at dt=0.05 is 10 samples
    assert 8 <= acf_res.delay_samples <= 12

    ami_res = estimate_delay_ami(x, max_lag=30)
    assert 1 <= ami_res.delay_samples <= 20

    emb = delay_embed(x, dimension=3, delay_samples=10, timestamps=t)
    assert emb.embedded.shape == (t.size - 20, 3)

    fnn = false_nearest_neighbors(x, delay_samples=10, max_dim=5)
    assert fnn.converged
    assert fnn.recommended_dim is not None and fnn.recommended_dim <= 3


def test_poincare_section_exact_crossing_interpolation() -> None:
    # Construct synthetic trajectory where theta2(t) = 2.0 * t + 0.3 (exact linear wrap)
    # Crosses theta2 = 0 mod 2*pi positively at t_k = (2*pi*k - 0.3) / 2.0
    t = np.linspace(0.0, 12.0, 600)
    th2 = 2.0 * t + 0.3
    th1 = np.sin(t)
    states = np.column_stack([th1, np.cos(t), th2, np.full_like(t, 2.0)])

    sec_lin = compute_poincare_section(
        states, t, section_var="theta2", section_value=0.0, direction="positive", interpolation="linear"
    )
    sec_cub = compute_poincare_section(
        states, t, section_var="theta2", section_value=0.0, direction="positive", interpolation="cubic"
    )
    expected_t = np.array([(2.0 * np.pi * k - 0.3) / 2.0 for k in range(1, 5)])
    expected_t = expected_t[(expected_t > 0.0) & (expected_t < 12.0)]

    assert len(sec_lin) == len(expected_t)
    assert len(sec_cub) == len(expected_t)
    assert np.allclose(sec_lin.crossing_times, expected_t, atol=1e-6)
    assert np.allclose(sec_cub.crossing_times, expected_t, atol=1e-6)
    assert np.allclose(sec_cub.points_x, np.sin(expected_t), atol=1e-5)

    # Also confirm zero spurious crossings at +-pi branch cut when already wrapped!
    states_wrapped = states.copy()
    states_wrapped[:, 2] = np.arctan2(np.sin(th2), np.cos(th2))
    sec_wrap = compute_poincare_section(
        states_wrapped, t, section_var="theta2", section_value=0.0, direction="positive", interpolation="cubic"
    )
    assert len(sec_wrap) == len(expected_t)
    assert np.allclose(sec_wrap.crossing_times, expected_t, atol=1e-5)


def test_poincare_integrate_event_driven() -> None:
    params = PendulumParameters(m1=1.0, m2=1.0, L1=1.0, L2=1.0, g=9.81)
    sec = integrate_poincare_section(
        np.array([1.2, 0.0, -0.5, 0.5]),
        params,
        (0.0, 10.0),
        section_var="theta2",
        section_value=0.0,
        direction="positive",
    )
    assert len(sec) >= 2
    assert np.allclose(sec.crossing_states[:, 2], 0.0, atol=1e-9)
    assert np.all(sec.crossing_states[:, 3] > 0.0)


def test_chaos_map_parallel_and_cache(tmp_path) -> None:
    params = PendulumParameters(m1=1.0, m2=1.0, L1=1.0, L2=1.0, g=9.81)
    cfg = ChaosMapConfig(
        theta1_range=(-0.3, 0.3),
        theta2_range=(-0.3, 0.3),
        nx=4,
        ny=4,
        total_time=0.5,
        diagnostic="flip_count",
        params=params,
        n_workers=2,
        cache_dir=str(tmp_path),
    )
    res1 = generate_chaos_map(cfg)
    assert not res1.from_cache
    assert res1.completed_cells == 16
    assert np.all(res1.values == 0.0)

    res2 = generate_chaos_map(cfg)
    assert res2.from_cache
    assert np.array_equal(res1.values, res2.values)


def test_recurrence_matrix_periodic_vs_random() -> None:
    rng = np.random.default_rng(7)
    t = np.linspace(0.0, 20.0, 250)
    # 2D phase-space orbit (periodic circle) avoids 1D anti-phase self-intersections
    periodic = np.column_stack([np.sin(2.0 * np.pi * 0.4 * t), np.cos(2.0 * np.pi * 0.4 * t)])
    noise = rng.standard_normal((t.size, 2))

    rec_per = compute_recurrence_matrix(periodic, target_rr=0.08, theiler_window=2)
    rec_noi = compute_recurrence_matrix(noise, target_rr=0.08, theiler_window=2)

    assert rec_per.matrix.shape == (250, 250)
    assert np.array_equal(rec_per.matrix, rec_per.matrix.T)
    assert np.isclose(rec_per.recurrence_rate, 0.08, atol=0.015)
    # Periodic orbit must have markedly higher determinism than 2D white noise!
    assert rec_per.determinism > 0.85
    assert rec_per.determinism > rec_noi.determinism + 0.50


def test_phase_space_projection_and_summary() -> None:
    params = PendulumParameters(m1=0.2, m2=0.2, L1=0.3, L2=0.3, g=9.81)
    t = np.linspace(0.0, 4.0, 100)
    states = np.column_stack([0.2 * np.sin(t), 0.2 * np.cos(t), -0.1 * np.sin(t), -0.1 * np.cos(t)])
    proj = extract_phase_plane(states, "theta1", "omega1", params=params)
    assert proj.x.shape == (100,)
    assert proj.x_unit == "rad"
    assert proj.y_unit == "rad/s"
    summary = phase_space_summary(states, params=params)
    assert summary["n_samples"] == 100
    assert summary["flip_count_link1"] == 0
    assert "max_kinetic_j" in summary

"""Comprehensive tests for ChaosCam solvers and simulation subsystems."""

from __future__ import annotations

import math

import numpy as np
import pytest

from chaoscam.contracts.observation import SampleStatus
from chaoscam.contracts.parameters import ModelType, PendulumParameters, SolverConfig, SolverMethod
from chaoscam.contracts.physical_state import PhysicalState
from chaoscam.core.exceptions import ForecastIntegrityError, NumericalInstabilityError
from chaoscam.physics.energy import compute_energy
from chaoscam.physics.lagrangian import derivatives, state_jacobian_analytic
from chaoscam.simulation import (
    EnsembleConfig,
    EnsembleSimulator,
    PerturbationKind,
    PlaybackState,
    ReplayBuffer,
    ReplaySample,
    SimulationEngine,
    TwinMode,
    TwinSynchronizationCoordinator,
    get_preset,
    list_presets,
)
from chaoscam.solvers import (
    analyze_step_convergence,
    compare_solvers,
    implicit_midpoint_integrate_with_info,
    implicit_midpoint_step,
    rk4_integrate,
    rk4_integrate_trajectory,
    rk4_step,
    solve_trajectory,
)


@pytest.fixture
def point_mass_params() -> PendulumParameters:
    return PendulumParameters(m1=0.1, m2=0.1, L1=0.25, L2=0.25, g=9.80665, model_type=ModelType.POINT_MASS)


@pytest.fixture
def rigid_body_params() -> PendulumParameters:
    return PendulumParameters(m1=0.12, m2=0.08, L1=0.30, L2=0.22, g=9.80665, model_type=ModelType.RIGID_BODY)


# ---------------------------------------------------------------------------
# RK4 solver tests
# ---------------------------------------------------------------------------


def test_rk4_non_uniform_and_time_dependent_ode() -> None:
    # y' = -2*t*y, y(0) = 1 -> exact y(t) = exp(-t^2)
    t_eval = np.array([0.0, 0.03, 0.04, 0.11, 0.19, 0.25, 0.40, 0.55, 0.80, 1.0])
    sol = rk4_integrate(lambda t, y: -2.0 * t * y, np.array([1.0]), t_eval, max_step=0.01)
    exact = np.exp(-t_eval * t_eval)[:, np.newaxis]
    assert np.max(np.abs(sol - exact)) < 1e-8


def test_rk4_step_autonomous_and_nan_guard() -> None:
    # Harmonic oscillator: x' = v, v' = -x
    y = np.array([1.0, 0.0])
    y_next = rk4_step(lambda s: np.array([s[1], -s[0]]), y, 0.01)
    exact = np.array([math.cos(0.01), -math.sin(0.01)])
    assert np.allclose(y_next, exact, atol=1e-10)

    with pytest.raises(NumericalInstabilityError):
        rk4_step(lambda s: np.array([math.nan, 0.0]), y, 0.01)

    with pytest.raises(NumericalInstabilityError):
        rk4_step(lambda s: np.array([1e12, 0.0]), y, 1.0, max_abs_state=1e6)


def test_rk4_fourth_order_convergence(point_mass_params: PendulumParameters) -> None:
    # Use asymptotic step sizes relative to the fast normal-mode frequency (~11.5 rad/s for L=0.25m)
    state0 = np.array([0.4, 0.0, 0.2, 0.0])
    result = analyze_step_convergence(
        state0,
        (0.0, 1.0),
        point_mass_params,
        method=SolverMethod.RK4,
        step_sizes=[0.005, 0.0025, 0.00125, 0.000625],
        error_metric="final_l2",
    )
    assert result.expected_order == 4.0
    assert 3.8 <= result.estimated_order <= 4.1, (
        f"Expected RK4 ~4th order, got {result.estimated_order:.3f} (orders={result.observed_orders})"
    )
    assert np.all(np.diff(result.errors) < 0.0)


# ---------------------------------------------------------------------------
# Implicit midpoint geometric integrator tests
# ---------------------------------------------------------------------------


def test_implicit_midpoint_second_order_convergence(point_mass_params: PendulumParameters) -> None:
    state0 = np.array([1.0, 0.0, -0.5, 0.0])
    result = analyze_step_convergence(
        state0,
        (0.0, 1.0),
        point_mass_params,
        method=SolverMethod.IMPLICIT_MIDPOINT,
        step_sizes=[0.02, 0.01, 0.005, 0.0025],
        error_metric="final_l2",
    )
    assert result.expected_order == 2.0
    assert 1.85 <= result.estimated_order <= 2.15, (
        f"Expected implicit midpoint ~2nd order, got {result.estimated_order:.3f}"
    )


def test_implicit_midpoint_newton_matches_fixed_point(point_mass_params: PendulumParameters) -> None:
    y0 = np.array([1.3, 0.4, -0.9, -0.2])
    y_newton, info_n = implicit_midpoint_step(
        lambda y: derivatives(y, point_mass_params),
        y0,
        0.005,
        jacobian=lambda y: state_jacobian_analytic(y, point_mass_params),
        method="newton",
        tol=1e-13,
    )
    y_fp, info_fp = implicit_midpoint_step(
        lambda y: derivatives(y, point_mass_params),
        y0,
        0.005,
        method="fixed_point",
        tol=1e-13,
    )
    assert info_n["method"] == "newton"
    assert info_fp["method"] == "fixed_point"
    assert info_n["njev"] > 0
    assert info_n["iterations"] <= info_fp["iterations"]
    assert np.allclose(y_newton, y_fp, atol=1e-11)


def test_implicit_midpoint_long_time_energy_preservation(point_mass_params: PendulumParameters) -> None:
    # Over 20 s on a nonlinear chaotic pendulum, symplectic implicit midpoint
    # keeps energy error bounded with negligible secular drift (unlike explicit fixed-step).
    state0 = np.array([1.6, 0.0, -0.9, 0.0])
    t_eval = np.linspace(0.0, 20.0, 401)
    states_imp, info_imp = implicit_midpoint_integrate_with_info(
        lambda y: derivatives(y, point_mass_params),
        state0,
        t_eval,
        jacobian=lambda y: state_jacobian_analytic(y, point_mass_params),
        max_step=0.005,
        tol=1e-12,
        method="newton",
    )
    assert info_imp["njev"] > 0
    e_imp = np.asarray(compute_energy(states_imp, point_mass_params)["total"])
    e0 = float(e_imp[0])
    max_drift = float(np.max(np.abs(e_imp - e0)))
    assert max_drift < 2e-3

    # Check absence of secular energy drift: linear trend slope should be near zero
    slope = float(np.polyfit(t_eval, e_imp - e0, 1)[0])
    assert abs(slope) < 5e-6


# ---------------------------------------------------------------------------
# Adaptive solver & DOP853 accuracy tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fixture_name", ["point_mass_params", "rigid_body_params"])
def test_dop853_energy_drift_under_1e9_over_20s(
    fixture_name: str, request: pytest.FixtureRequest
) -> None:
    params: PendulumParameters = request.getfixturevalue(fixture_name)
    state0 = np.array([1.8, 0.2, -1.1, -0.3])
    cfg = SolverConfig(method=SolverMethod.DOP853, rtol=1e-11, atol=1e-13, max_step=0.01, dt=0.02)
    traj = solve_trajectory(state0, (0.0, 20.0), params, config=cfg)
    assert traj.energies is not None
    drift = float(np.max(np.abs(traj.energies - traj.energies[0])))
    assert drift < 1e-9, f"DOP853 20s energy drift for {params.model_type} was {drift:.3e} J"
    assert traj.metadata["nfev"] > 0
    assert traj.metadata["wall_time_s"] >= 0.0


def test_cross_solver_short_time_agreement(point_mass_params: PendulumParameters) -> None:
    state0 = np.array([1.5, 0.3, -1.0, -0.2])
    report = compare_solvers(
        state0,
        (0.0, 1.0),
        point_mass_params,
        configs={
            SolverMethod.IMPLICIT_MIDPOINT: SolverConfig(
                method=SolverMethod.IMPLICIT_MIDPOINT, dt=0.00025, max_step=0.00025, atol=1e-12
            )
        },
        tolerance=1e-4,
    )
    assert len(report.entries) == 4
    assert report.all_within_tolerance, f"Cross-solver report failed: {report.entries}"
    assert report.max_pairwise_diff < 2e-4


def test_dense_output_exact_nonuniform_timestamps(point_mass_params: PendulumParameters) -> None:
    state0 = np.array([1.1, 0.0, -0.4, 0.0])
    t_eval = np.array([0.0, 0.00123, 0.04789, 0.314159, 0.9999, 1.5])
    cfg = SolverConfig(method=SolverMethod.DOP853, rtol=1e-10, atol=1e-12, max_step=0.01)
    traj = solve_trajectory(state0, (0.0, 1.5), point_mass_params, config=cfg, t_eval=t_eval, dense_output=True)
    assert np.array_equal(traj.timestamps, t_eval)
    assert traj.states.shape == (len(t_eval), 4)
    assert "dense_output_sol" in traj.metadata


@pytest.mark.parametrize(
    "method",
    [SolverMethod.RK4, SolverMethod.RK45, SolverMethod.DOP853, SolverMethod.IMPLICIT_MIDPOINT],
)
def test_backward_integration_round_trip(
    method: SolverMethod, point_mass_params: PendulumParameters
) -> None:
    state0 = np.array([1.1, 0.2, -0.6, -0.1])
    cfg = SolverConfig(method=method, rtol=1e-10, atol=1e-12, dt=0.002, max_step=0.01)
    fwd = solve_trajectory(state0, (0.0, 1.5), point_mass_params, config=cfg)
    bwd = solve_trajectory(fwd.states[-1], (1.5, 0.0), point_mass_params, config=cfg)
    assert bwd.metadata["backward"] is True
    assert bwd.timestamps[0] == 1.5 and bwd.timestamps[-1] == 0.0
    tol = 1e-12 if method == SolverMethod.IMPLICIT_MIDPOINT else 1e-6
    assert np.allclose(bwd.states[-1], state0, atol=tol)


# ---------------------------------------------------------------------------
# Vectorized ensemble simulator tests
# ---------------------------------------------------------------------------


def test_vectorized_ensemble_100_parity_with_scalar(point_mass_params: PendulumParameters) -> None:
    rng = np.random.default_rng(123)
    base = np.array([1.2, 0.1, -0.8, -0.2])
    offsets = rng.normal(0.0, 0.05, size=(100, 4))
    states0 = base[np.newaxis, :] + offsets
    t_eval = np.linspace(0.0, 1.0, 51)

    sim = EnsembleSimulator()
    ens = sim.run_states(states0, t_eval, point_mass_params, max_step=0.002)
    assert ens.states.shape == (51, 100, 4)

    # Check parity across several sampled members against scalar RK4 trajectory
    for idx in (0, 17, 50, 99):
        scalar_traj = rk4_integrate_trajectory(
            states0[idx], t_eval, point_mass_params, max_step=0.002, compute_energies=False
        )
        assert np.allclose(ens.states[:, idx, :], scalar_traj.states, rtol=1e-12, atol=1e-12)

    assert ens.pairwise_separation(0, 1).shape == (51,)
    assert ens.ensemble_spread().shape == (51,)
    assert ens.position_spread_m().shape == (51,)
    member_traj = ens.member_trajectory(0)
    assert member_traj.states.shape == (51, 4)


def test_vectorized_ensemble_heterogeneous_params_parity() -> None:
    base_params = PendulumParameters(
        m1=0.1, m2=0.12, L1=0.25, L2=0.22, c1=0.01, c2=0.005, drag_coeff=0.02, model_type=ModelType.RIGID_BODY
    )
    state0 = np.array([1.4, 0.0, -0.6, 0.0])
    t_eval = np.linspace(0.0, 0.8, 21)
    cfg = EnsembleConfig(
        n_members=10,
        perturbation_kind=PerturbationKind.UNCERTAINTY_CLOUD,
        state_std=(1e-3, 0.0, 1e-3, 0.0),
        param_std={"L1": 0.01, "m2": 0.01, "c1": 0.002},
        seed=7,
        dt=0.002,
    )
    sim = EnsembleSimulator()
    ens = sim.run(state0, t_eval, base_params, cfg)
    assert ens.perturbation_kind == PerturbationKind.UNCERTAINTY_CLOUD
    assert ens.params_list is not None and len(ens.params_list) == 10
    assert ens.metadata["heterogeneous_params"] is True

    for idx in (0, 4, 9):
        scalar = rk4_integrate_trajectory(
            ens.states[0, idx, :], t_eval, ens.params_list[idx], max_step=0.002, compute_energies=False
        )
        assert np.allclose(ens.states[:, idx, :], scalar.states, rtol=1e-12, atol=1e-12)


def test_vectorized_ensemble_1000_members_and_deliberate_mode(
    point_mass_params: PendulumParameters,
) -> None:
    sim = EnsembleSimulator()
    state0 = np.array([2.2, 0.0, -1.5, 0.0])
    t_eval = np.linspace(0.0, 0.2, 11)
    ens_1000 = sim.run(
        state0,
        t_eval,
        point_mass_params,
        EnsembleConfig(
            n_members=1000,
            perturbation_kind=PerturbationKind.UNCERTAINTY_CLOUD,
            state_covariance=np.diag([1e-4, 1e-4, 1e-4, 1e-4]),
            dt=0.004,
            seed=99,
        ),
    )
    assert ens_1000.states.shape == (11, 1000, 4)
    assert np.all(np.isfinite(ens_1000.states))

    # Deliberate 2-member exact perturbation offset check
    ens_2 = sim.run(
        state0,
        t_eval,
        point_mass_params,
        EnsembleConfig(
            n_members=2,
            perturbation_kind=PerturbationKind.DELIBERATE,
            state_std=(1e-3, 0.0, 0.0, 0.0),
            include_nominal=True,
            dt=0.002,
        ),
    )
    assert np.allclose(ens_2.initial_offsets[0], 0.0)
    assert np.allclose(ens_2.initial_offsets[1], [1e-3, 0.0, 0.0, 0.0])


# ---------------------------------------------------------------------------
# ReplayBuffer tests
# ---------------------------------------------------------------------------


def test_replay_buffer_bounded_seek_step_rewind(point_mass_params: PendulumParameters) -> None:
    buf = ReplayBuffer(max_length=5)
    for i in range(8):
        buf.append(
            ReplaySample(
                timestamp=float(i) * 0.1,
                state=np.array([float(i), 0.0, -float(i), 0.0]),
                energies={"total": -0.5 + 0.01 * i},
            )
        )
    assert len(buf) == 5
    assert buf.time_range == (pytest.approx(0.3), pytest.approx(0.7))
    assert buf.current is not None and buf.current.timestamp == pytest.approx(0.7)

    rewound = buf.rewind()
    assert rewound.timestamp == pytest.approx(0.3)
    assert buf.at_start

    fwd = buf.step_forward(2)
    assert fwd.timestamp == pytest.approx(0.5)

    back = buf.step_backward(1)
    assert back.timestamp == pytest.approx(0.4)

    sought = buf.seek_time(0.62)
    assert sought.timestamp == pytest.approx(0.6)

    traj = buf.to_trajectory(point_mass_params)
    assert len(traj) == 5
    assert traj.energies is not None and traj.energies.shape == (5,)


# ---------------------------------------------------------------------------
# SimulationEngine tests
# ---------------------------------------------------------------------------


def test_simulation_engine_pause_play_step_rewind_and_time_separation() -> None:
    engine = SimulationEngine(time_scale=0.5)
    assert engine.is_paused
    assert engine.sim_time == 0.0
    assert engine.wall_time_elapsed == 0.0

    # Advancing wall time while paused accumulates wall time ONLY
    engine.advance_wall_time(0.1)
    assert engine.wall_time_elapsed == pytest.approx(0.1)
    assert engine.sim_time == pytest.approx(0.0)

    # Playing advances physical time by wall_dt * time_scale
    engine.play()
    assert engine.playback_state == PlaybackState.PLAYING
    engine.advance_wall_time(0.2)
    assert engine.wall_time_elapsed == pytest.approx(0.3)
    assert engine.sim_time == pytest.approx(0.1)

    # Manual step works even while paused
    engine.pause()
    engine.step(0.05)
    assert engine.sim_time == pytest.approx(0.15)
    t_before_rewind = engine.sim_time

    # Rewind restores t=0 and pauses
    state_r = engine.rewind()
    assert engine.is_paused
    assert state_r.timestamp == pytest.approx(0.0)
    assert engine.sim_time == pytest.approx(0.0)

    # Stepping forward again resumes from tail cleanly
    engine.step(0.05)
    assert engine.sim_time == pytest.approx(t_before_rewind + 0.05)


def test_simulation_engine_all_presets_and_comparison_mode() -> None:
    expected_presets = {
        "small_angle",
        "low_energy_periodic",
        "strongly_nonlinear",
        "high_energy_rotation",
        "coupled_oscillation",
        "damped_motion",
        "sensitive_ic",
    }
    assert expected_presets.issubset(set(list_presets()))

    engine = SimulationEngine()
    for name in expected_presets:
        preset = get_preset(name)
        engine.load_preset(name)
        e0 = float(compute_energy(engine.state.as_array(), engine.params)["total"])
        engine.step(0.2)
        e1 = float(compute_energy(engine.state.as_array(), engine.params)["total"])
        assert np.all(np.isfinite(engine.state.as_array()))
        if preset.params.is_conservative:
            assert abs(e1 - e0) < 1e-7
        else:
            assert e1 < e0  # damped motion strictly dissipates energy

    # Comparison mode: POINT_MASS vs RIGID_BODY diverge from identical IC
    engine.load_preset("strongly_nonlinear")
    rb_params = PendulumParameters(
        m1=engine.params.m1,
        m2=engine.params.m2,
        L1=engine.params.L1,
        L2=engine.params.L2,
        model_type=ModelType.RIGID_BODY,
    )
    engine.enable_comparison(rb_params)
    engine.step(0.5)
    snap = engine.get_snapshot()
    assert snap["comparison_enabled"] is True
    assert snap["comparison_state_diff_norm"] > 1e-3
    assert snap["comparison_tip_distance_m"] > 1e-4


# ---------------------------------------------------------------------------
# TwinSynchronizationCoordinator tests
# ---------------------------------------------------------------------------


def test_twin_synchronization_strict_mode_separation(point_mass_params: PendulumParameters) -> None:
    s0 = PhysicalState(0.0, 1.4, 0.0, -0.8, 0.0, status=SampleStatus.ESTIMATED)
    cfg = SolverConfig(method=SolverMethod.DOP853, rtol=1e-10, atol=1e-12, max_step=0.01)

    coord = TwinSynchronizationCoordinator(s0, point_mass_params, cfg, strict_mode=True)
    assert coord.mode == TwinMode.ASSIMILATED_TWIN

    # Advance and assimilate in ASSIMILATED_TWIN mode
    coord.advance_to(0.2)
    obs = PhysicalState(0.2, 1.5, 0.1, -0.7, -0.1, status=SampleStatus.ESTIMATED)
    coord.assimilate(obs, gain=1.0)
    status = coord.get_status()
    assert status.correction_count == 1
    assert status.last_correction_norm > 0.0

    # Launch frozen open-loop forecast from current state
    frozen_origin = coord.launch_open_loop_forecast()
    assert coord.mode == TwinMode.OPEN_LOOP_FORECAST
    assert frozen_origin.timestamp == pytest.approx(0.2)

    # Independent reference integration of the frozen origin state
    ref_ol = solve_trajectory(frozen_origin.as_array(), (0.2, 0.6), point_mass_params, config=cfg)

    # Strict mode rejects accidental assimilation while active mode is OPEN_LOOP_FORECAST
    obs_later = PhysicalState(0.4, 0.2, 1.5, 0.9, -1.2, status=SampleStatus.ESTIMATED)
    with pytest.raises(ForecastIntegrityError):
        coord.assimilate(obs_later, gain=1.0)

    # Explicit background twin update corrects ASSIMILATED_TWIN ONLY; open-loop stays untouched
    coord.advance_to(0.4)
    coord.assimilate(obs_later, gain=1.0, allow_background_twin_update=True)
    coord.advance_to(0.6)

    ol_state = coord.get_open_loop_state()
    assert ol_state is not None
    assert np.allclose(ol_state.as_array(), ref_ol.states[-1], atol=1e-10)

    div = coord.divergence_metrics()
    assert div is not None
    assert div["state_l2_diff"] > 0.1
    assert div["tip_distance_m"] > 0.01

    # Audit trail guarantees ZERO assimilate events targeted OPEN_LOOP_FORECAST
    for ev in coord.history:
        if ev.mode == TwinMode.OPEN_LOOP_FORECAST:
            assert ev.kind != "assimilate"
            assert ev.correction_norm == 0.0

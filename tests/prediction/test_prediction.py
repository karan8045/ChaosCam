"""Comprehensive test suite for ChaosCam estimation, prediction, and identification."""

from __future__ import annotations

import math

import numpy as np
import pytest

from chaoscam.contracts import (
    CalibrationData,
    FrameObservation,
    MarkerDetection,
    MarkerID,
    PendulumParameters,
    PhysicalState,
    SampleStatus,
    SolverConfig,
    SolverMethod,
)
from chaoscam.core.exceptions import ForecastIntegrityError
from chaoscam.estimation import (
    DoublePendulumEKF,
    DoublePendulumUKF,
    endpoint_jacobian,
    estimate_velocity_backward_diff,
    estimate_velocity_local_poly,
    estimate_velocity_savgol,
    observations_to_angles,
    propagate_endpoint_covariance,
    propagate_endpoint_covariance_mc,
)
from chaoscam.identification import (
    analyze_identifiability,
    estimate_viscous_damping,
    fit_parameters,
)
from chaoscam.prediction import (
    ForecastArchive,
    Forecaster,
    constant_position_baseline,
    constant_velocity_baseline,
    convert_tolerance,
    endpoint_positional_error,
    estimate_predictability_horizon,
    estimate_theoretical_horizon,
    evaluate_forecast,
    horizon_specific_errors,
    integrate_open_loop,
    linearized_small_angle_baseline,
    prediction_interval_coverage,
    propagate_uncertainty_envelope,
    states_to_cartesian,
    wrapped_angular_error,
)


def _make_calibration(ppm: float = 400.0, pivot_px: tuple[float, float] = (640.0, 240.0)) -> CalibrationData:
    return CalibrationData(
        pixels_per_meter=ppm,
        pivot_px=pivot_px,
        is_valid=True,
        method="synthetic_test",
    )


def _make_obs_from_angles(
    frame_index: int,
    timestamp: float,
    theta1: float,
    theta2: float,
    params: PendulumParameters,
    calibration: CalibrationData,
    *,
    status: SampleStatus = SampleStatus.MEASURED,
    missing_markers: tuple[MarkerID, ...] = (),
) -> FrameObservation:
    x1 = params.L1 * math.sin(theta1)
    y1 = -params.L1 * math.cos(theta1)
    x2 = x1 + params.L2 * math.sin(theta2)
    y2 = y1 - params.L2 * math.cos(theta2)

    p0_px = calibration.meters_to_pixel(0.0, 0.0)
    p1_px = calibration.meters_to_pixel(x1, y1)
    p2_px = calibration.meters_to_pixel(x2, y2)

    markers: dict[MarkerID, MarkerDetection] = {}
    for mid, (px, py) in (
        (MarkerID.P0, p0_px),
        (MarkerID.P1, p1_px),
        (MarkerID.P2, p2_px),
    ):
        if mid in missing_markers:
            markers[mid] = MarkerDetection.missing(mid)
        else:
            markers[mid] = MarkerDetection(
                marker_id=mid,
                x_px=float(px),
                y_px=float(py),
                confidence=0.98,
                status=status,
            )
    return FrameObservation(
        frame_index=frame_index,
        timestamp=timestamp,
        markers=markers,
        quality_score=1.0 if not missing_markers else 0.3,
    )


# ---------------------------------------------------------------------------
# 1. Angle reconstruction & wrapping across +/- pi
# ---------------------------------------------------------------------------


def test_angle_reconstruction_coordinate_convention() -> None:
    params = PendulumParameters(L1=0.25, L2=0.30)
    cal = _make_calibration()

    cases = [
        (0.0, 0.0),  # Straight down
        (math.pi / 2, -math.pi / 2),  # Horizontal right / left
        (math.pi - 0.05, -math.pi + 0.05),  # Near upright top
        (-0.8, 1.2),  # Arbitrary quadrants
    ]
    obs = [
        _make_obs_from_angles(i, i * 0.02, th1, th2, params, cal)
        for i, (th1, th2) in enumerate(cases)
    ]
    res = observations_to_angles(obs, cal)
    for i, (th1, th2) in enumerate(cases):
        assert res["theta1_wrapped"][i] == pytest.approx(th1, abs=1e-10)
        assert res["theta2_wrapped"][i] == pytest.approx(th2, abs=1e-10)
        assert res["arm1_m"][i] == pytest.approx(params.L1, abs=1e-10)
        assert res["arm2_m"][i] == pytest.approx(params.L2, abs=1e-10)
        assert res["status"][i] == SampleStatus.MEASURED


def test_angle_wrapping_across_pi_zero_velocity_spike() -> None:
    params = PendulumParameters(L1=0.25, L2=0.25)
    cal = _make_calibration()

    omega1_true = 4.0  # rad/s crossing +pi -> -pi repeatedly
    omega2_true = -5.5  # rad/s crossing -pi -> +pi repeatedly
    t = np.linspace(0.0, 2.0, 201)
    th1_true = 2.0 + omega1_true * t
    th2_true = -2.0 + omega2_true * t

    obs = [
        _make_obs_from_angles(i, float(t[i]), float(th1_true[i]), float(th2_true[i]), params, cal)
        for i in range(t.size)
    ]
    res = observations_to_angles(obs, cal)

    # Wrapped angles stay in (-pi, pi]
    assert np.all(res["theta1_wrapped"] > -np.pi - 1e-12)
    assert np.all(res["theta1_wrapped"] <= np.pi + 1e-12)
    # Unwrapped angles match continuous ground truth
    assert np.allclose(res["theta1_unwrapped"], th1_true, atol=1e-9)
    assert np.allclose(res["theta2_unwrapped"], th2_true, atol=1e-9)

    # Backward diff & local poly have ZERO velocity spike across +/- pi transitions
    v1_bd = estimate_velocity_backward_diff(t, res["theta1_unwrapped"])
    v2_lp = estimate_velocity_local_poly(t, res["theta2_unwrapped"], window_s=0.06, polyorder=2)
    assert v1_bd.is_offline is False
    assert np.allclose(v1_bd.velocity[1:], omega1_true, atol=1e-6)
    assert np.allclose(v2_lp.velocity[v2_lp.valid_mask], omega2_true, atol=1e-5)


def test_missing_marker_propagation() -> None:
    params = PendulumParameters(L1=0.25, L2=0.25)
    cal = _make_calibration()
    t = np.linspace(0.0, 0.2, 11)
    th1_true = 2.8 + 3.0 * t  # Crosses pi in the middle!
    th2_true = -0.3 + 1.0 * t

    obs = []
    for i in range(t.size):
        miss: tuple[MarkerID, ...] = ()
        if i == 3:
            miss = (MarkerID.P0,)  # Invalidates theta1, keeps theta2!
        elif i == 5:
            miss = (MarkerID.P1,)  # Invalidates both theta1 and theta2!
        elif i == 7:
            miss = (MarkerID.P2,)  # Keeps theta1, invalidates theta2!
        obs.append(
            _make_obs_from_angles(i, float(t[i]), float(th1_true[i]), float(th2_true[i]), params, cal, missing_markers=miss)
        )

    res = observations_to_angles(obs, cal)
    assert res["status1"][3] == SampleStatus.MISSING
    assert np.isnan(res["theta1_wrapped"][3])
    assert np.isnan(res["theta1_unwrapped"][3])
    assert res["status2"][3] == SampleStatus.MEASURED
    assert res["status"][3] == SampleStatus.MISSING

    assert res["status1"][5] == SampleStatus.MISSING
    assert res["status2"][5] == SampleStatus.MISSING
    assert np.isnan(res["theta1_unwrapped"][5])
    assert np.isnan(res["theta2_unwrapped"][5])

    assert res["status1"][7] == SampleStatus.MEASURED
    assert res["status2"][7] == SampleStatus.MISSING
    assert np.isnan(res["theta2_unwrapped"][7])

    assert res["missing_count"] == 3
    assert res["valid_count"] == 8

    # Valid unwrapped samples remain continuous despite missing frames across +/- pi
    valid1 = ~res["missing_mask1"]
    assert np.allclose(res["theta1_unwrapped"][valid1], th1_true[valid1], atol=1e-9)


# ---------------------------------------------------------------------------
# 2. Timestamp-aware velocity estimation (dropped frames & offline labels)
# ---------------------------------------------------------------------------


def test_velocity_estimation_dropped_frames_and_methods() -> None:
    # Non-uniform timestamps simulating dropped frames and jitter
    rng = np.random.default_rng(42)
    base_t = np.linspace(0.0, 2.0, 120)
    keep = np.ones(base_t.size, dtype=bool)
    keep[[15, 16, 40, 41, 42, 75, 90]] = False
    t = base_t[keep] + rng.uniform(-0.002, 0.002, size=int(np.sum(keep)))
    t = np.sort(t)

    # Smooth analytic trajectory: theta(t) = 1.2 * sin(2.5 * t)
    omega = 2.5
    theta = 1.2 * np.sin(omega * t)
    dtheta_true = 1.2 * omega * np.cos(omega * t)

    # Inject a NaN missing sample
    theta_with_nan = theta.copy()
    theta_with_nan[20] = np.nan

    # 1. Causal backward diff (order 1 & 2)
    bd1 = estimate_velocity_backward_diff(t, theta_with_nan, order=1, max_gap_s=0.1)
    bd2 = estimate_velocity_backward_diff(t, theta_with_nan, order=2, max_gap_s=0.1)
    assert bd1.is_offline is False
    assert bd2.is_offline is False
    assert np.isnan(bd1.velocity[0])
    assert np.isnan(bd1.velocity[20])
    assert bd1.status[20] == SampleStatus.MISSING
    valid2 = bd2.valid_mask
    assert np.sqrt(np.mean((bd2.velocity[valid2] - dtheta_true[valid2]) ** 2)) < 0.08

    # 2. Savitzky-Golay (explicitly offline!)
    sg = estimate_velocity_savgol(t, theta_with_nan, window_length=7, polyorder=2, max_dt_cv=0.05)
    assert sg.is_offline is True
    assert np.isnan(sg.velocity[20])
    assert sg.metadata["non_uniform_dt"] is True
    assert len(sg.metadata["warnings"]) >= 1

    # 3. Local polynomial regression (handles dropped frames accurately!)
    lp = estimate_velocity_local_poly(t, theta_with_nan, window_s=0.12, polyorder=2, causal=False)
    assert lp.is_offline is True
    assert np.isnan(lp.velocity[20])
    valid_lp = lp.valid_mask
    rmse_lp = float(np.sqrt(np.mean((lp.velocity[valid_lp] - dtheta_true[valid_lp]) ** 2)))
    assert rmse_lp < 0.05

    # Causal local polynomial is explicitly not offline
    lp_c = estimate_velocity_local_poly(t, theta_with_nan, window_s=0.16, polyorder=2, causal=True)
    assert lp_c.is_offline is False
    valid_lpc = lp_c.valid_mask
    rmse_lpc = float(np.sqrt(np.mean((lp_c.velocity[valid_lpc] - dtheta_true[valid_lpc]) ** 2)))
    assert rmse_lpc < 0.12


# ---------------------------------------------------------------------------
# 3. EKF & UKF filtering on noisy synthetic measurements + missing updates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("filter_cls", [DoublePendulumEKF, DoublePendulumUKF])
def test_kalman_filter_tracking_wrapping_and_missing(filter_cls) -> None:
    params = PendulumParameters(m1=0.15, m2=0.1, L1=0.25, L2=0.25, c1=0.002, c2=0.001)
    y0 = np.array([2.8, 3.2, -2.5, -2.0], dtype=np.float64)  # High energy, crosses +/-pi
    t = np.linspace(0.0, 2.0, 201)
    truth = integrate_open_loop(y0, t, params)

    rng = np.random.default_rng(123)
    meas_std = 0.025
    meas_angles = np.column_stack([truth[:, 0], truth[:, 2]]) + rng.normal(
        0.0, meas_std, size=(t.size, 2)
    )
    # Wrap measurements into (-pi, pi] to test wrapped innovations across +/-pi
    meas_angles = np.arctan2(np.sin(meas_angles), np.cos(meas_angles))

    # Inject a blackout window of missing observations (frames 80..94) and a partial frame
    measurements: list[np.ndarray | None] = [row.copy() for row in meas_angles]
    for k in range(80, 95):
        measurements[k] = None
    measurements[50] = np.array([meas_angles[50, 0], np.nan])

    init_state = PhysicalState.from_array(0.0, y0 + np.array([0.04, -0.15, -0.04, 0.15]))
    filt = filter_cls(
        params=params,
        initial_state=init_state,
        initial_cov=np.diag([0.08**2, 0.5**2, 0.08**2, 0.5**2]),
        process_noise=np.diag([1e-5, 1e-2, 1e-5, 1e-2]),
        measurement_noise=np.diag([meas_std**2, meas_std**2]),
    )
    result = filt.filter_sequence(t, measurements)

    assert np.all(np.isfinite(result.states))
    assert np.all(result.missing_mask[80:95])
    assert not result.missing_mask[50]

    # Covariance grows naturally during missing-observation blackout
    trace_before = float(np.trace(result.covariances[79]))
    trace_end_gap = float(np.trace(result.covariances[94]))
    assert trace_end_gap > trace_before

    # All covariances remain symmetric positive-definite
    for k in range(t.size):
        cov = result.covariances[k]
        assert np.allclose(cov, cov.T, atol=1e-12)
        assert float(np.min(np.linalg.eigvalsh(cov))) > 0.0

    # Filtered angle RMSE beats raw noisy measurement RMSE on observed frames
    obs_idx = np.flatnonzero(~result.missing_mask)
    obs_idx = obs_idx[obs_idx != 50]
    err_filt_1 = wrapped_angular_error(result.states[obs_idx, 0], truth[obs_idx, 0])
    err_filt_2 = wrapped_angular_error(result.states[obs_idx, 2], truth[obs_idx, 2])
    filt_rmse = float(np.sqrt(np.mean(0.5 * (err_filt_1**2 + err_filt_2**2))))
    assert filt_rmse < meas_std * 0.85

    # Recovered angular velocities are accurate after brief convergence
    vel_err_1 = result.states[30:79, 1] - truth[30:79, 1]
    vel_err_2 = result.states[30:79, 3] - truth[30:79, 3]
    vel_rmse = float(np.sqrt(np.mean(0.5 * (vel_err_1**2 + vel_err_2**2))))
    assert vel_rmse < 0.25


# ---------------------------------------------------------------------------
# 4. Endpoint covariance propagation (Jacobian vs Monte Carlo)
# ---------------------------------------------------------------------------


def test_covariance_propagation_jacobian_vs_mc() -> None:
    params = PendulumParameters(L1=0.25, L2=0.30)
    state = np.array([0.7, 0.5, -0.4, -0.2], dtype=np.float64)
    cov = np.diag([0.005**2, 0.1**2, 0.006**2, 0.1**2])

    ec_jac = propagate_endpoint_covariance(state, cov, params)
    ec_mc = propagate_endpoint_covariance_mc(state, cov, params, n_samples=20000, rng=7)

    assert np.allclose(ec_jac.cov_xy2, ec_mc.cov_xy2, rtol=0.06, atol=1e-7)
    assert ec_jac.radial_std2 == pytest.approx(ec_mc.radial_std2, rel=0.04)

    # Verify analytic Jacobian against central finite differences
    j1, j2 = endpoint_jacobian(state, params)
    eps = 1e-7
    for k in (0, 2):
        step = np.zeros(4)
        step[k] = eps
        p1, p2 = states_to_cartesian(np.vstack([state + step, state - step]), params)
        assert np.allclose(j1[:, k], (p1[0] - p1[1]) / (2 * eps), atol=1e-8)
        assert np.allclose(j2[:, k], (p2[0] - p2[1]) / (2 * eps), atol=1e-8)


# ---------------------------------------------------------------------------
# 5. Forecast immutability, zero future leakage & ForecastArchive
# ---------------------------------------------------------------------------


def test_forecast_immutability_and_zero_future_leakage(tmp_path) -> None:
    params = PendulumParameters(L1=0.25, L2=0.25)
    cov0 = np.diag([0.01**2, 0.05**2, 0.01**2, 0.05**2])
    origin = PhysicalState(timestamp=1.0, theta1=0.8, omega1=0.0, theta2=1.1, omega2=0.0, covariance=cov0)
    forecaster = Forecaster(params, SolverConfig(method=SolverMethod.DOP853))

    fc = forecaster.issue_forecast(
        origin,
        horizon_s=1.0,
        dt=0.02,
        propagate_uncertainty=True,
        n_ensemble=16,
        rng=0,
        created_wall_time=0.9,
        target_time=1.0,
    )
    assert fc.is_retrospective is False
    assert fc.uncertainty_xy2 is not None
    assert fc.uncertainty_xy2.shape == fc.timestamps.shape

    # Read-only arrays raise ValueError on write
    with pytest.raises(ValueError):
        fc.timestamps[0] = 999.0
    with pytest.raises(ValueError):
        fc.predicted_states[0, 0] = 999.0
    with pytest.raises(ValueError):
        fc.predicted_xy2[0, 0] = 999.0
    with pytest.raises(ValueError):
        fc.origin_covariance[0, 0] = 999.0
    with pytest.raises(ValueError):
        fc.uncertainty_xy2[0] = 999.0

    # Mutating caller's origin object does not mutate forecast
    orig_th1 = fc.origin_state.theta1
    origin.theta1 = -99.0
    cov0[0, 0] = 99.0
    assert fc.origin_state.theta1 == orig_th1
    assert fc.origin_covariance[0, 0] == pytest.approx(0.01**2)

    # Future leakage raises ForecastIntegrityError
    with pytest.raises(ForecastIntegrityError):
        forecaster.issue_forecast(
            PhysicalState(timestamp=1.0, theta1=0.5, omega1=0.0, theta2=0.5, omega2=0.0),
            horizon_s=1.0,
            max_observation_time=1.05,
        )

    # Retrospective flag set explicitly when created_wall_time > target_time
    fc_retro = forecaster.issue_forecast(
        PhysicalState(timestamp=1.0, theta1=0.5, omega1=0.0, theta2=0.5, omega2=0.0),
        horizon_s=1.0,
        created_wall_time=5.0,
        target_time=2.0,
    )
    assert fc_retro.is_retrospective is True

    # ForecastArchive immutability & integrity enforcement
    archive = ForecastArchive()
    archive.append(fc)
    assert len(archive) == 1
    assert fc.forecast_id in archive
    assert archive.verify_integrity() is True

    # Overwrite attempt raises ForecastIntegrityError
    with pytest.raises(ForecastIntegrityError):
        archive.append(fc)
    with pytest.raises(ForecastIntegrityError):
        archive[fc.forecast_id] = fc
    with pytest.raises(ForecastIntegrityError):
        del archive[fc.forecast_id]
    with pytest.raises(ForecastIntegrityError):
        archive.clear()
    with pytest.raises(ForecastIntegrityError):
        archive.pop(fc.forecast_id)
    with pytest.raises(ForecastIntegrityError):
        archive.remove(fc.forecast_id)

    # Mutating original external Forecast object cannot corrupt archived copy
    fc.label = "tampered_external"
    fetched = archive.get(fc.forecast_id)
    assert fetched.label == "open_loop_physics"

    # Mutating internal storage directly is caught by SHA-256 digest check
    archive._records[fc.forecast_id].label = "tampered_internal"
    with pytest.raises(ForecastIntegrityError):
        archive.verify_integrity()
    archive._records[fc.forecast_id].label = "open_loop_physics"

    # JSON round-trip preserves integrity
    out_file = tmp_path / "archive.json"
    archive.save_json(out_file)
    reloaded = ForecastArchive.load_json(out_file)
    assert len(reloaded) == 1
    assert reloaded.verify_integrity() is True


# ---------------------------------------------------------------------------
# 6. Error metrics, baselines & uncertainty envelope
# ---------------------------------------------------------------------------


def test_error_metrics_and_baselines_large_angle() -> None:
    params = PendulumParameters(m1=0.1, m2=0.1, L1=0.25, L2=0.25)
    origin = PhysicalState(timestamp=0.0, theta1=1.6, omega1=0.2, theta2=2.0, omega2=-0.3)
    forecaster = Forecaster(params)

    fc = forecaster.issue_forecast(origin, horizon_s=1.5, dt=0.01)
    truth_states = fc.predicted_states.copy()
    _, truth_xy2 = states_to_cartesian(truth_states, params)

    # Inject a missing observation row; metrics must ignore NaN honestly
    obs_xy2 = truth_xy2.copy()
    obs_xy2[25] = np.nan

    b_pos = constant_position_baseline(origin, fc.timestamps, params)
    b_vel = constant_velocity_baseline(origin, fc.timestamps, params)
    b_lin = linearized_small_angle_baseline(origin, fc.timestamps, params)

    s_phys = evaluate_forecast(fc, fc.timestamps, obs_xy2=obs_xy2, obs_states=truth_states)
    s_pos = evaluate_forecast(b_pos, fc.timestamps, obs_xy2=obs_xy2, obs_states=truth_states)
    s_vel = evaluate_forecast(b_vel, fc.timestamps, obs_xy2=obs_xy2, obs_states=truth_states)
    s_lin = evaluate_forecast(b_lin, fc.timestamps, obs_xy2=obs_xy2, obs_states=truth_states)

    assert s_phys.rmse_m == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(s_phys.error_series_m[25])
    assert s_phys.rmse_m < s_lin.rmse_m
    assert s_phys.rmse_m < s_vel.rmse_m
    assert s_phys.rmse_m < s_pos.rmse_m
    assert s_lin.rmse_m > 0.05  # Small-angle approximation breaks down at large angles

    # Helper checks
    errs = endpoint_positional_error(b_pos.predicted_xy2, obs_xy2)
    lead_errs = horizon_specific_errors(fc.timestamps, 0.0, errs, [0.5, 1.0])
    assert lead_errs[0.5] is not None and lead_errs[0.5] > 0.0
    assert prediction_interval_coverage(np.array([0.01, 0.02, 0.05]), np.array([0.01, 0.01, 0.01]), k_sigma=2.0) == pytest.approx(2.0 / 3.0)


def test_uncertainty_envelope_growth() -> None:
    params = PendulumParameters(m1=0.1, m2=0.1, L1=0.25, L2=0.25)
    y0 = np.array([2.2, 0.0, 2.5, 0.0], dtype=np.float64)  # Chaotic high-energy start
    cov0 = np.diag([1e-3**2, 1e-2**2, 1e-3**2, 1e-2**2])
    t = np.linspace(0.0, 2.5, 51)
    env = propagate_uncertainty_envelope(y0, cov0, t, params, n_ensemble=24, rng=99)
    assert env.radial_std_m.shape == t.shape
    assert np.all(np.isfinite(env.radial_std_m))
    assert np.all(env.radial_std_m >= 0.0)
    assert env.radial_std_m[-1] > env.radial_std_m[0] * 5.0


# ---------------------------------------------------------------------------
# 7. Predictability Horizon estimator & conditional theoretical guard
# ---------------------------------------------------------------------------


def test_predictability_horizon_crossing_and_formula_guard() -> None:
    t = np.linspace(0.0, 2.0, 201)  # dt = 0.01
    err = np.zeros_like(t)
    # Brief transient spike above 0.05 m at t=0.30..0.33 (only 0.03 s)
    err[30:34] = 0.06
    # Sustained crossing above 0.05 m starting at t=1.00
    err[100:] = 0.05 + 0.2 * (t[100:] - 1.0)
    err[100] = 0.052

    hz = estimate_predictability_horizon(
        t, err, origin_time=0.0, tolerance=50.0, unit="mm", sustained_s=0.1
    )
    assert hz.crossed is True
    assert hz.sustained_crossed is True
    assert hz.first_crossing_s == pytest.approx(0.29833, abs=0.005)
    assert hz.sustained_crossing_s == pytest.approx(1.00, abs=1e-6)

    # Unit conversions
    assert convert_tolerance(50.0, "mm", "m") == pytest.approx(0.05)
    assert convert_tolerance(20.0, "px", "m", pixels_per_meter=400.0) == pytest.approx(0.05)
    assert convert_tolerance(180.0, "deg", "rad") == pytest.approx(math.pi)
    with pytest.raises(ValueError):
        convert_tolerance(10.0, "px", "m")
    with pytest.raises(ValueError):
        convert_tolerance(10.0, "deg", "m")

    # Non-crossing / censored trajectory
    hz_none = estimate_predictability_horizon(t, np.full_like(t, 0.01), tolerance=0.05, unit="m")
    assert hz_none.crossed is False
    assert hz_none.first_crossing_s is None
    assert hz_none.metadata["censored"] is True

    # Conditional theoretical approximation guards
    th_ok = estimate_theoretical_horizon(lyapunov_exponent=2.0, initial_error=0.001, tolerance=0.05)
    assert th_ok.status == "valid_approximation"
    assert th_ok.is_model_based_approximation is True
    assert "model-based approximation" in th_ok.label
    assert th_ok.horizon_s == pytest.approx(0.5 * math.log(50.0), rel=1e-12)

    assert estimate_theoretical_horizon(0.0, 0.001, 0.05).status == "invalid"
    assert estimate_theoretical_horizon(-1.5, 0.001, 0.05).status == "invalid"
    assert estimate_theoretical_horizon(2.0, 0.0, 0.05).status == "invalid"
    assert estimate_theoretical_horizon(2.0, 0.1, 0.05).status == "invalid"


# ---------------------------------------------------------------------------
# 8. System identification: damping, lengths & identifiability diagnostics
# ---------------------------------------------------------------------------


def test_damping_and_length_parameter_recovery() -> None:
    true_params = PendulumParameters(m1=0.2, m2=0.15, L1=0.28, L2=0.22, c1=0.012, c2=0.006)
    y0 = np.array([1.2, 0.0, -0.8, 0.0], dtype=np.float64)
    t = np.linspace(0.0, 4.0, 201)
    truth = integrate_open_loop(y0, t, true_params)

    rng = np.random.default_rng(2026)
    noisy_angles = np.column_stack([truth[:, 0], truth[:, 2]]) + rng.normal(
        0.0, 0.004, size=(t.size, 2)
    )
    # Inject a missing sample and a single outlier to exercise soft_l1 + NaN handling
    noisy_angles[40] = np.nan
    noisy_angles[90, 0] += 0.25

    # Recover damping (c1, c2) with masses/lengths fixed
    base_no_damp = PendulumParameters(m1=0.2, m2=0.15, L1=0.28, L2=0.22, c1=0.0, c2=0.0)
    damp_res = estimate_viscous_damping(
        timestamps=t,
        initial_state=y0,
        base_params=base_no_damp,
        obs_angles=noisy_angles,
        obs_states=truth,
    )
    assert damp_res.fit_result.converged is True
    assert damp_res.c1 == pytest.approx(true_params.c1, abs=0.0025)
    assert damp_res.c2 == pytest.approx(true_params.c2, abs=0.0025)
    assert damp_res.energy_fractional_loss is not None and damp_res.energy_fractional_loss > 0.2
    assert math.isfinite(damp_res.fit_result.std_errors["c1"])
    assert math.isfinite(damp_res.fit_result.std_errors["c2"])
    assert damp_res.fit_result.correlation_matrix.shape == (2, 2)

    # Recover link lengths (L1, L2) with damping/masses fixed
    base_wrong_len = PendulumParameters(m1=0.2, m2=0.15, L1=0.23, L2=0.27, c1=0.012, c2=0.006)
    len_fit = fit_parameters(
        timestamps=t[:120],
        initial_state=y0,
        base_params=base_wrong_len,
        fit_params=("L1", "L2"),
        obs_angles=noisy_angles[:120],
        bounds={"L1": (0.1, 0.6), "L2": (0.1, 0.6)},
    )
    assert len_fit.converged is True
    assert len_fit.fitted_values["L1"] == pytest.approx(true_params.L1, abs=0.005)
    assert len_fit.fitted_values["L2"] == pytest.approx(true_params.L2, abs=0.005)
    assert len_fit.fitted_params.c1 == pytest.approx(true_params.c1)  # Fixed param untouched
    assert len_fit.identifiability.status == "identifiable"


def test_identifiability_detects_collinear_and_zero_sensitivity_params() -> None:
    # Column 1 is exact multiple of Column 0; Column 2 is identically zero
    col0 = np.linspace(1.0, 5.0, 50)
    jac = np.column_stack([col0, 2.0 * col0, np.zeros(50)])
    report = analyze_identifiability(
        jac, ("m1", "m2", "c1"), residual_variance=1e-4, param_values=(0.1, 0.2, 0.0)
    )
    assert report.status == "non_identifiable"
    assert report.effective_rank == 1
    assert "c1" in report.zero_sensitivity_params
    assert math.isinf(report.std_errors["c1"])

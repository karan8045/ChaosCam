"""Forecast error metrics and simple baseline predictors.

Metrics explicitly ignore ``NaN`` / missing observations so missing samples are
never counted as zero error. Baseline predictors emit standard :class:`Forecast`
objects so they can be evaluated through the exact same pipeline.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.linalg import expm

from chaoscam.contracts.forecast import Forecast, ForecastErrorSummary
from chaoscam.contracts.parameters import PendulumParameters, SolverConfig
from chaoscam.contracts.physical_state import PhysicalState, wrap_angle
from chaoscam.physics.lagrangian import small_angle_normal_modes
from chaoscam.prediction.forecaster import states_to_cartesian
from chaoscam.prediction.horizon import estimate_predictability_horizon


def endpoint_positional_error(
    pred_xy2: np.ndarray, obs_xy2: np.ndarray
) -> np.ndarray:
    """Return Euclidean endpoint error (m) per sample, preserving ``NaN`` for missing."""
    p = np.asarray(pred_xy2, dtype=np.float64)
    o = np.asarray(obs_xy2, dtype=np.float64)
    if p.shape != o.shape or p.ndim != 2 or p.shape[1] != 2:
        raise ValueError(f"Expected matching (N, 2) arrays, got {p.shape} and {o.shape}")
    diff = p - o
    valid = np.all(np.isfinite(diff), axis=1)
    err = np.full(p.shape[0], np.nan, dtype=np.float64)
    err[valid] = np.linalg.norm(diff[valid], axis=1)
    return err


def wrapped_angular_error(
    pred_angles: np.ndarray, obs_angles: np.ndarray
) -> np.ndarray:
    """Return signed wrapped angular difference ``pred - obs`` in ``(-pi, pi]``."""
    p = np.asarray(pred_angles, dtype=np.float64)
    o = np.asarray(obs_angles, dtype=np.float64)
    if p.shape != o.shape:
        raise ValueError(f"Shape mismatch: {p.shape} vs {o.shape}")
    out = np.full(p.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(p) & np.isfinite(o)
    out[valid] = wrap_angle(p[valid] - o[valid])
    return out


def compute_error_stats(
    error_series: np.ndarray,
    *,
    normalization_scale: float | None = None,
) -> dict[str, float]:
    """Compute MAE, RMSE, max error, and optional normalized RMSE ignoring ``NaN``."""
    err = np.asarray(error_series, dtype=np.float64)
    valid = np.isfinite(err)
    if not np.any(valid):
        return {
            "mae": float("nan"),
            "rmse": float("nan"),
            "max_error": float("nan"),
            "normalized_rmse": float("nan"),
            "valid_count": 0.0,
        }
    e = np.abs(err[valid])
    mae = float(np.mean(e))
    rmse = float(np.sqrt(np.mean(e * e)))
    max_err = float(np.max(e))
    norm_rmse = (
        rmse / float(normalization_scale)
        if normalization_scale is not None and normalization_scale > 0.0
        else float("nan")
    )
    return {
        "mae": mae,
        "rmse": rmse,
        "max_error": max_err,
        "normalized_rmse": norm_rmse,
        "valid_count": float(e.size),
    }


def horizon_specific_errors(
    timestamps: np.ndarray,
    origin_time: float,
    error_series_m: np.ndarray,
    lead_times_s: Sequence[float],
    *,
    tolerance_match_s: float = 0.025,
) -> dict[float, float | None]:
    """Return error at requested lead times ``t - origin_time`` (``None`` if missing/absent)."""
    t = np.asarray(timestamps, dtype=np.float64)
    err = np.asarray(error_series_m, dtype=np.float64)
    lead = t - float(origin_time)
    out: dict[float, float | None] = {}
    for lt in lead_times_s:
        idx = int(np.argmin(np.abs(lead - lt)))
        if abs(float(lead[idx] - lt)) <= tolerance_match_s and math.isfinite(float(err[idx])):
            out[float(lt)] = float(err[idx])
        else:
            out[float(lt)] = None
    return out


def prediction_interval_coverage(
    error_series_m: np.ndarray,
    uncertainty_std_m: np.ndarray,
    *,
    k_sigma: float = 1.96,
) -> float | None:
    """Return fraction of valid samples where ``error <= k_sigma * uncertainty_std_m``."""
    err = np.asarray(error_series_m, dtype=np.float64)
    unc = np.asarray(uncertainty_std_m, dtype=np.float64)
    if err.shape != unc.shape:
        raise ValueError(f"Shape mismatch: {err.shape} vs {unc.shape}")
    valid = np.isfinite(err) & np.isfinite(unc) & (unc >= 0.0)
    if not np.any(valid):
        return None
    covered = err[valid] <= k_sigma * unc[valid]
    return float(np.mean(covered))


def _align_forecast_to_observations(
    forecast: Forecast,
    obs_timestamps: np.ndarray,
    obs_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate forecast predictions strictly inside ``[t_f[0], t_f[-1]]`` onto obs times."""
    t_obs = np.asarray(obs_timestamps, dtype=np.float64)
    t_fc = forecast.timestamps
    in_range = (t_obs >= t_fc[0] - 1e-12) & (t_obs <= t_fc[-1] + 1e-12)
    t_sel = t_obs[in_range]
    v_sel = obs_values[in_range]
    pred_interp = np.empty((t_sel.size, obs_values.shape[1]), dtype=np.float64)
    return t_sel, v_sel, pred_interp


def evaluate_forecast(
    forecast: Forecast,
    obs_timestamps: np.ndarray,
    *,
    obs_xy2: np.ndarray | None = None,
    obs_states: np.ndarray | None = None,
    tolerance_m: float = 0.05,
    sustained_s: float = 0.0,
    lead_times_s: Sequence[float] = (0.1, 0.25, 0.5, 1.0, 2.0),
    k_sigma: float = 1.96,
) -> ForecastErrorSummary:
    """Compare an immutable :class:`Forecast` against subsequent observations."""
    if obs_xy2 is None and obs_states is None:
        raise ValueError("Provide at least one of obs_xy2 or obs_states")

    t_obs = np.asarray(obs_timestamps, dtype=np.float64)
    t_fc = forecast.timestamps
    in_range = (t_obs >= t_fc[0] - 1e-12) & (t_obs <= t_fc[-1] + 1e-12)
    t_eval = t_obs[in_range]

    if obs_states is not None:
        st_obs = np.asarray(obs_states, dtype=np.float64)[in_range]
        _, xy2_from_st = states_to_cartesian(st_obs, forecast.params)
        xy2_eval = xy2_from_st if obs_xy2 is None else np.asarray(obs_xy2, dtype=np.float64)[in_range]
    else:
        st_obs = None
        xy2_eval = np.asarray(obs_xy2, dtype=np.float64)[in_range]

    if t_eval.size == 0:
        return ForecastErrorSummary(
            forecast_id=forecast.forecast_id,
            horizon_s=forecast.horizon_seconds,
            mae_m=float("nan"),
            rmse_m=float("nan"),
            max_error_m=float("nan"),
            angular_rmse_rad=float("nan"),
            observed_horizon_s=None,
            tolerance_m=float(tolerance_m),
            timestamps=np.array([], dtype=np.float64),
            error_series_m=np.array([], dtype=np.float64),
            is_reliable=False,
            metadata={"reason": "No overlapping observations within forecast window"},
        )

    pred_x2 = np.interp(t_eval, t_fc, forecast.predicted_xy2[:, 0])
    pred_y2 = np.interp(t_eval, t_fc, forecast.predicted_xy2[:, 1])
    pred_xy2_eval = np.column_stack([pred_x2, pred_y2])
    err_m = endpoint_positional_error(pred_xy2_eval, xy2_eval)

    reach = forecast.params.L1 + forecast.params.L2
    stats = compute_error_stats(err_m, normalization_scale=reach)

    ang_rmse = float("nan")
    if st_obs is not None:
        # Interpolate circularly via sin/cos to avoid +/-pi interpolation artifacts
        pred_th1 = np.arctan2(
            np.interp(t_eval, t_fc, np.sin(forecast.predicted_states[:, 0])),
            np.interp(t_eval, t_fc, np.cos(forecast.predicted_states[:, 0])),
        )
        pred_th2 = np.arctan2(
            np.interp(t_eval, t_fc, np.sin(forecast.predicted_states[:, 2])),
            np.interp(t_eval, t_fc, np.cos(forecast.predicted_states[:, 2])),
        )
        d1 = wrapped_angular_error(pred_th1, st_obs[:, 0])
        d2 = wrapped_angular_error(pred_th2, st_obs[:, 2])
        valid_ang = np.isfinite(d1) & np.isfinite(d2)
        if np.any(valid_ang):
            ang_rmse = float(np.sqrt(np.mean(0.5 * (d1[valid_ang] ** 2 + d2[valid_ang] ** 2))))

    hz = estimate_predictability_horizon(
        timestamps=t_eval,
        error_series=err_m,
        origin_time=forecast.origin_time,
        tolerance=tolerance_m,
        unit="m",
        sustained_s=sustained_s,
    )
    observed_hz = hz.sustained_crossing_s if sustained_s > 0.0 else hz.first_crossing_s

    coverage: float | None = None
    if forecast.uncertainty_xy2 is not None:
        unc_eval = np.interp(t_eval, t_fc, forecast.uncertainty_xy2)
        coverage = prediction_interval_coverage(err_m, unc_eval, k_sigma=k_sigma)

    lead_errs = horizon_specific_errors(t_eval, forecast.origin_time, err_m, lead_times_s)
    is_reliable = bool(stats["valid_count"] >= 2 and math.isfinite(stats["rmse"]))

    return ForecastErrorSummary(
        forecast_id=forecast.forecast_id,
        horizon_s=forecast.horizon_seconds,
        mae_m=stats["mae"],
        rmse_m=stats["rmse"],
        max_error_m=stats["max_error"],
        angular_rmse_rad=ang_rmse,
        observed_horizon_s=observed_hz,
        tolerance_m=float(tolerance_m),
        timestamps=t_eval.copy(),
        error_series_m=err_m,
        is_reliable=is_reliable,
        metadata={
            "normalized_rmse": stats["normalized_rmse"],
            "normalization_reach_m": reach,
            "valid_count": int(stats["valid_count"]),
            "horizon_first_crossing_s": hz.first_crossing_s,
            "horizon_sustained_crossing_s": hz.sustained_crossing_s,
            "horizon_crossed": hz.crossed,
            "lead_time_errors_m": lead_errs,
            "prediction_interval_coverage": coverage,
            "k_sigma": k_sigma,
            "label": forecast.label,
        },
    )


def constant_position_baseline(
    origin_state: PhysicalState,
    timestamps: np.ndarray,
    params: PendulumParameters,
    *,
    solver_config: SolverConfig | None = None,
) -> Forecast:
    """Baseline holding initial angles constant with zero angular velocity."""
    t_arr = np.asarray(timestamps, dtype=np.float64)
    n = t_arr.size
    states = np.empty((n, 4), dtype=np.float64)
    states[:, 0] = origin_state.theta1
    states[:, 1] = 0.0
    states[:, 2] = origin_state.theta2
    states[:, 3] = 0.0
    xy1, xy2 = states_to_cartesian(states, params)
    return Forecast(
        origin_time=float(origin_state.timestamp),
        origin_state=PhysicalState.from_array(
            origin_state.timestamp, origin_state.as_array(), status=origin_state.status
        ),
        params=params,
        solver_config=SolverConfig() if solver_config is None else solver_config,
        timestamps=t_arr,
        predicted_states=states,
        predicted_xy1=xy1,
        predicted_xy2=xy2,
        horizon_seconds=float(t_arr[-1] - t_arr[0]) if n > 1 else 0.0,
        label="baseline_constant_position",
    )


def constant_velocity_baseline(
    origin_state: PhysicalState,
    timestamps: np.ndarray,
    params: PendulumParameters,
    *,
    solver_config: SolverConfig | None = None,
) -> Forecast:
    """Baseline extrapolating angles linearly at constant initial angular velocity."""
    t_arr = np.asarray(timestamps, dtype=np.float64)
    dt = t_arr - float(origin_state.timestamp)
    states = np.empty((t_arr.size, 4), dtype=np.float64)
    states[:, 0] = origin_state.theta1 + origin_state.omega1 * dt
    states[:, 1] = origin_state.omega1
    states[:, 2] = origin_state.theta2 + origin_state.omega2 * dt
    states[:, 3] = origin_state.omega2
    xy1, xy2 = states_to_cartesian(states, params)
    return Forecast(
        origin_time=float(origin_state.timestamp),
        origin_state=PhysicalState.from_array(
            origin_state.timestamp, origin_state.as_array(), status=origin_state.status
        ),
        params=params,
        solver_config=SolverConfig() if solver_config is None else solver_config,
        timestamps=t_arr,
        predicted_states=states,
        predicted_xy1=xy1,
        predicted_xy2=xy2,
        horizon_seconds=float(t_arr[-1] - t_arr[0]) if t_arr.size > 1 else 0.0,
        label="baseline_constant_velocity",
    )


def linearized_small_angle_baseline(
    origin_state: PhysicalState,
    timestamps: np.ndarray,
    params: PendulumParameters,
    *,
    solver_config: SolverConfig | None = None,
) -> Forecast:
    """Baseline integrating the small-angle linearized matrix ``dx/dt = A x`` exactly."""
    t_arr = np.asarray(timestamps, dtype=np.float64)
    modes = small_angle_normal_modes(params)
    a_mat = modes.state_matrix
    x0 = origin_state.as_array()
    states = np.empty((t_arr.size, 4), dtype=np.float64)
    for i, ti in enumerate(t_arr):
        dt = float(ti - origin_state.timestamp)
        states[i] = expm(a_mat * dt) @ x0
    xy1, xy2 = states_to_cartesian(states, params)
    return Forecast(
        origin_time=float(origin_state.timestamp),
        origin_state=PhysicalState.from_array(
            origin_state.timestamp, origin_state.as_array(), status=origin_state.status
        ),
        params=params,
        solver_config=SolverConfig() if solver_config is None else solver_config,
        timestamps=t_arr,
        predicted_states=states,
        predicted_xy1=xy1,
        predicted_xy2=xy2,
        horizon_seconds=float(t_arr[-1] - t_arr[0]) if t_arr.size > 1 else 0.0,
        label="baseline_linearized_small_angle",
        metadata={"normal_mode_frequencies_hz": modes.frequencies_hz.tolist()},
    )

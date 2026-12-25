"""Immutable open-loop double-pendulum forecaster with zero future leakage.

Uses ``scipy.integrate.solve_ivp`` (and local fixed-step RK4 / implicit midpoint
fallback) directly over ``chaoscam.physics.lagrangian.derivatives`` so forecasting
does not depend on external solver subsystem timing.
"""

from __future__ import annotations

import copy
import math
import time
import uuid
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from chaoscam.contracts.forecast import Forecast
from chaoscam.contracts.parameters import PendulumParameters, SolverConfig, SolverMethod
from chaoscam.contracts.physical_state import PhysicalState
from chaoscam.core.exceptions import ForecastIntegrityError, NumericalInstabilityError
from chaoscam.physics.lagrangian import derivatives


def states_to_cartesian(
    states: np.ndarray, params: PendulumParameters
) -> tuple[np.ndarray, np.ndarray]:
    """Convert ``(N, 4)`` state array to ``(xy1, xy2)`` arrays of shape ``(N, 2)`` (m, +Y up)."""
    arr = np.asarray(states, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"Expected states shape (N, 4), got {arr.shape}")
    th1 = arr[:, 0]
    th2 = arr[:, 2]
    x1 = params.L1 * np.sin(th1)
    y1 = -params.L1 * np.cos(th1)
    x2 = x1 + params.L2 * np.sin(th2)
    y2 = y1 - params.L2 * np.cos(th2)
    return np.column_stack([x1, y1]), np.column_stack([x2, y2])


def _rk4_integrate_grid(
    y0: np.ndarray,
    timestamps: np.ndarray,
    params: PendulumParameters,
    max_step: float,
) -> np.ndarray:
    n = timestamps.size
    out = np.empty((n, 4), dtype=np.float64)
    y = y0.astype(np.float64, copy=True)
    out[0] = y
    for i in range(n - 1):
        dt_total = float(timestamps[i + 1] - timestamps[i])
        n_sub = max(1, int(math.ceil(dt_total / max_step)))
        h = dt_total / n_sub
        for _ in range(n_sub):
            k1 = derivatives(y, params)
            k2 = derivatives(y + 0.5 * h * k1, params)
            k3 = derivatives(y + 0.5 * h * k2, params)
            k4 = derivatives(y + h * k3, params)
            y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if not np.all(np.isfinite(y)):
            raise NumericalInstabilityError(
                f"Non-finite state encountered during RK4 forecast at t={timestamps[i+1]}"
            )
        out[i + 1] = y
    return out


def _implicit_midpoint_grid(
    y0: np.ndarray,
    timestamps: np.ndarray,
    params: PendulumParameters,
    max_step: float,
    tol: float = 1e-11,
    max_iter: int = 25,
) -> np.ndarray:
    n = timestamps.size
    out = np.empty((n, 4), dtype=np.float64)
    y = y0.astype(np.float64, copy=True)
    out[0] = y
    for i in range(n - 1):
        dt_total = float(timestamps[i + 1] - timestamps[i])
        n_sub = max(1, int(math.ceil(dt_total / max_step)))
        h = dt_total / n_sub
        for _ in range(n_sub):
            # Fixed-point / damped iteration with explicit predictor
            y_next = y + h * derivatives(y, params)
            converged = False
            for _ in range(max_iter):
                mid = 0.5 * (y + y_next)
                y_new = y + h * derivatives(mid, params)
                if np.max(np.abs(y_new - y_next)) < tol:
                    y_next = y_new
                    converged = True
                    break
                y_next = y_new
            if not converged or not np.all(np.isfinite(y_next)):
                # Fall back to single Radau step for stiff subinterval
                sol = solve_ivp(
                    lambda _t, s: derivatives(s, params),
                    (0.0, h),
                    y,
                    method="Radau",
                    rtol=1e-9,
                    atol=1e-11,
                )
                if not sol.success:
                    raise NumericalInstabilityError(
                        f"Implicit midpoint step failed: {sol.message}"
                    )
                y_next = sol.y[:, -1]
            y = y_next
        out[i + 1] = y
    return out


def integrate_open_loop(
    state0: np.ndarray,
    timestamps: np.ndarray,
    params: PendulumParameters,
    solver_config: SolverConfig | None = None,
) -> np.ndarray:
    """Integrate the double pendulum open-loop at exact ``timestamps``.

    Returns:
        Array of shape ``(len(timestamps), 4)`` with state order
        ``[theta1, omega1, theta2, omega2]``.
    """
    cfg = SolverConfig() if solver_config is None else solver_config
    y0 = np.asarray(state0, dtype=np.float64).reshape(4)
    if not np.all(np.isfinite(y0)):
        raise NumericalInstabilityError(f"Non-finite initial state for forecast: {y0}")
    t_eval = np.asarray(timestamps, dtype=np.float64)
    if t_eval.ndim != 1 or t_eval.size == 0:
        raise ValueError("timestamps must be a non-empty 1D array")
    if t_eval.size > 1 and np.any(np.diff(t_eval) <= 0.0):
        raise ValueError("timestamps must be strictly increasing")
    if t_eval.size == 1:
        return y0[np.newaxis, :].copy()

    if cfg.method == SolverMethod.RK4:
        return _rk4_integrate_grid(y0, t_eval, params, max_step=min(cfg.dt, cfg.max_step))
    if cfg.method == SolverMethod.IMPLICIT_MIDPOINT:
        return _implicit_midpoint_grid(
            y0, t_eval, params, max_step=min(cfg.dt, cfg.max_step), tol=max(cfg.atol, 1e-12)
        )

    method_name = cfg.method.value  # "RK45" or "DOP853"
    sol = solve_ivp(
        fun=lambda _t, y: derivatives(y, params),
        t_span=(float(t_eval[0]), float(t_eval[-1])),
        y0=y0,
        method=method_name,
        t_eval=t_eval,
        rtol=cfg.rtol,
        atol=cfg.atol,
        max_step=cfg.max_step,
    )
    if not sol.success or sol.y.shape[1] != t_eval.size:
        raise NumericalInstabilityError(
            f"Open-loop integration failed ({method_name}): {sol.message}"
        )
    states = sol.y.T.astype(np.float64, copy=True)
    if not np.all(np.isfinite(states)):
        raise NumericalInstabilityError("Non-finite state encountered in open-loop forecast")
    return states


def _clone_origin_state(origin_state: PhysicalState) -> PhysicalState:
    arr = origin_state.as_array().copy()
    cov = (
        None
        if origin_state.covariance is None
        else np.array(origin_state.covariance, dtype=np.float64, copy=True)
    )
    if cov is not None:
        cov.setflags(write=False)
    return PhysicalState.from_array(
        timestamp=float(origin_state.timestamp),
        arr=arr,
        status=origin_state.status,
        covariance=cov,
    )


class Forecaster:
    """Immutable open-loop forecaster strictly isolated from future observations."""

    def __init__(
        self,
        params: PendulumParameters,
        solver_config: SolverConfig | None = None,
        *,
        default_dt: float = 0.01,
    ) -> None:
        if not math.isfinite(default_dt) or default_dt <= 0.0:
            raise ValueError(f"default_dt must be finite and positive, got {default_dt}")
        self.params = params
        self.solver_config = SolverConfig() if solver_config is None else solver_config
        self.default_dt = float(default_dt)

    def _build_timestamps(
        self,
        origin_time: float,
        horizon_s: float,
        dt: float | None,
        timestamps: np.ndarray | None,
    ) -> tuple[np.ndarray, float]:
        if timestamps is not None:
            t_arr = np.asarray(timestamps, dtype=np.float64)
            if t_arr.ndim != 1 or t_arr.size < 2:
                raise ValueError("timestamps must be a 1D array with at least 2 points")
            if not np.all(np.isfinite(t_arr)):
                raise ValueError("timestamps must be finite")
            if np.any(np.diff(t_arr) <= 0.0):
                raise ValueError("timestamps must be strictly increasing")
            if float(t_arr[0]) < origin_time - 1e-12:
                raise ValueError(
                    f"Forecast timestamps start before origin_time ({t_arr[0]} < {origin_time})"
                )
            if abs(float(t_arr[0]) - origin_time) > 1e-12:
                t_arr = np.concatenate([[origin_time], t_arr])
            actual_horizon = float(t_arr[-1] - origin_time)
            return t_arr, actual_horizon

        if not math.isfinite(horizon_s) or horizon_s <= 0.0:
            raise ValueError(f"horizon_s must be finite and positive, got {horizon_s}")
        step = self.default_dt if dt is None else float(dt)
        if not math.isfinite(step) or step <= 0.0:
            raise ValueError(f"dt must be finite and positive, got {step}")

        n_steps = max(1, int(math.ceil(horizon_s / step)))
        t_arr = np.linspace(origin_time, origin_time + horizon_s, n_steps + 1, dtype=np.float64)
        return t_arr, float(horizon_s)

    def issue_forecast(
        self,
        origin_state: PhysicalState,
        horizon_s: float,
        *,
        dt: float | None = None,
        timestamps: np.ndarray | None = None,
        origin_covariance: np.ndarray | None = None,
        params: PendulumParameters | None = None,
        solver_config: SolverConfig | None = None,
        propagate_uncertainty: bool = False,
        n_ensemble: int = 32,
        rng: np.random.Generator | int | None = None,
        created_wall_time: float | None = None,
        target_time: float | None = None,
        max_observation_time: float | None = None,
        is_retrospective: bool | None = None,
        label: str = "open_loop_physics",
        forecast_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Forecast:
        """Generate an immutable open-loop :class:`Forecast` from ``origin_state``.

        Strictly enforces zero future leakage:
        - Never accepts observations beyond ``origin_time``.
        - Raises :class:`ForecastIntegrityError` if ``max_observation_time > origin_time``.
        - Marks ``is_retrospective=True`` whenever ``created_wall_time > target_time``
          (for explicitly supplied ``created_wall_time`` or Unix-epoch ``origin_time``).
        """
        origin_time = float(origin_state.timestamp)
        if not math.isfinite(origin_time):
            raise ValueError(f"origin_state.timestamp must be finite, got {origin_time}")

        # Zero-future-leakage guard
        if max_observation_time is not None:
            if not math.isfinite(max_observation_time):
                raise ValueError("max_observation_time must be finite")
            if float(max_observation_time) > origin_time + 1e-12:
                raise ForecastIntegrityError(
                    f"Future data leakage detected: max_observation_time "
                    f"({max_observation_time}) > origin_time ({origin_time})"
                )

        use_params = self.params if params is None else params
        use_cfg = self.solver_config if solver_config is None else solver_config

        t_eval, actual_horizon = self._build_timestamps(
            origin_time, float(horizon_s), dt, timestamps
        )

        # Deep-copy origin state and covariance so external mutations cannot leak in
        state_copy = _clone_origin_state(origin_state)
        raw_cov = origin_covariance if origin_covariance is not None else origin_state.covariance
        cov_copy: np.ndarray | None = None
        if raw_cov is not None:
            cov_arr = np.asarray(raw_cov, dtype=np.float64)
            if cov_arr.shape != (4, 4):
                raise ValueError(f"origin_covariance must have shape (4, 4), got {cov_arr.shape}")
            cov_copy = cov_arr.copy()

        # Explicit retrospective check
        wall_time_provided = created_wall_time is not None
        wall_time = float(time.time() if created_wall_time is None else created_wall_time)
        cmp_target = float(origin_time if target_time is None else target_time)
        if is_retrospective is None:
            if wall_time_provided or origin_time > 1e8:
                retro = bool(wall_time > cmp_target)
            else:
                retro = False
        else:
            retro = bool(is_retrospective)

        # Run open-loop physics integration
        pred_states = integrate_open_loop(state_copy.as_array(), t_eval, use_params, use_cfg)
        xy1, xy2 = states_to_cartesian(pred_states, use_params)

        uncertainty_xy2: np.ndarray | None = None
        meta = {} if metadata is None else copy.deepcopy(metadata)
        meta.setdefault("target_time", float(origin_time + actual_horizon))
        meta.setdefault("mode", "open_loop")

        if propagate_uncertainty and cov_copy is not None:
            from chaoscam.prediction.uncertainty import propagate_uncertainty_envelope

            envelope = propagate_uncertainty_envelope(
                origin_state=state_copy.as_array(),
                origin_covariance=cov_copy,
                timestamps=t_eval,
                params=use_params,
                solver_config=use_cfg,
                n_ensemble=n_ensemble,
                rng=rng,
            )
            uncertainty_xy2 = envelope.radial_std_m
            meta["uncertainty_method"] = envelope.method
            meta["uncertainty_n_ensemble"] = envelope.n_ensemble

        return Forecast(
            forecast_id=uuid.uuid4().hex[:12] if forecast_id is None else str(forecast_id),
            origin_time=origin_time,
            origin_state=state_copy,
            origin_covariance=cov_copy,
            params=use_params,
            solver_config=use_cfg,
            timestamps=t_eval,
            predicted_states=pred_states,
            predicted_xy1=xy1,
            predicted_xy2=xy2,
            uncertainty_xy2=uncertainty_xy2,
            horizon_seconds=actual_horizon,
            created_wall_time=wall_time,
            is_retrospective=retro,
            label=str(label),
            metadata=meta,
        )

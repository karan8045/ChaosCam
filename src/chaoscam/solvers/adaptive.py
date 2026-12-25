"""Unified trajectory solver supporting RK4, RK45, DOP853, and IMPLICIT_MIDPOINT."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from chaoscam.contracts.parameters import PendulumParameters, SolverConfig, SolverMethod
from chaoscam.contracts.physical_state import PhysicalState, Trajectory
from chaoscam.core.exceptions import NumericalInstabilityError
from chaoscam.physics.energy import compute_energy
from chaoscam.physics.inertia import get_inertial_constants
from chaoscam.physics.lagrangian import derivatives, state_jacobian_analytic
from chaoscam.solvers.implicit_midpoint import implicit_midpoint_integrate_with_info
from chaoscam.solvers.rk4 import (
    DEFAULT_MAX_ABS_STATE,
    _check_state_finite,
    _coerce_state0,
    _validate_t_eval,
    rk4_integrate_with_info,
)

_SPAN_BOUND_TOL = 1e-12


def _build_default_t_eval(t0: float, tf: float, dt: float) -> np.ndarray:
    """Build a uniform monotonic grid from ``t0`` to ``tf`` including both endpoints."""
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"config.dt must be finite and positive, got {dt}")
    span = tf - t0
    if span == 0.0:
        return np.array([t0], dtype=np.float64)
    n_steps = max(1, int(math.ceil(abs(span) / dt)))
    return np.linspace(t0, tf, n_steps + 1, dtype=np.float64)


def _prepare_t_eval(
    t0: float,
    tf: float,
    config: SolverConfig,
    t_eval: np.ndarray | None,
) -> np.ndarray:
    """Validate or construct evaluation timestamps matching ``t_span`` direction."""
    if t_eval is None:
        return _build_default_t_eval(t0, tf, config.dt)

    t_arr, direction = _validate_t_eval(t_eval)
    if tf > t0 and direction < 0 and t_arr.size >= 2 and t_arr[-1] < t_arr[0]:
        raise ValueError("t_eval must be non-decreasing for forward integration (t_span[1] > t_span[0])")
    if tf < t0 and direction > 0 and t_arr.size >= 2 and t_arr[-1] > t_arr[0]:
        raise ValueError("t_eval must be non-increasing for backward integration (t_span[1] < t_span[0])")

    t_min, t_max = (t0, tf) if tf >= t0 else (tf, t0)
    if float(np.min(t_arr)) < t_min - _SPAN_BOUND_TOL or float(np.max(t_arr)) > t_max + _SPAN_BOUND_TOL:
        raise ValueError(
            f"t_eval values [{float(np.min(t_arr))}, {float(np.max(t_arr))}] lie outside "
            f"t_span [{t_min}, {t_max}]"
        )
    # Clamp tiny floating-point overshoot at boundaries so solve_ivp dense_output accepts them
    return np.clip(t_arr, t_min, t_max)


def _energy_diagnostics(
    states: np.ndarray,
    params: PendulumParameters,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute total energy array and conservation drift metadata."""
    e_dict = compute_energy(states, params)
    total = np.asarray(e_dict["total"], dtype=np.float64)
    e0 = float(total[0])
    max_drift = float(np.max(np.abs(total - e0)))
    c = get_inertial_constants(params)
    ref_scale = max(abs(e0), c.G1 + c.G2, 1e-12)
    return total, {
        "energy_initial": e0,
        "energy_max_drift": max_drift,
        "energy_relative_drift": max_drift / ref_scale,
    }


def solve_trajectory(
    state0: PhysicalState | np.ndarray,
    t_span: tuple[float, float],
    params: PendulumParameters,
    config: SolverConfig | None = None,
    t_eval: np.ndarray | None = None,
    *,
    label: str = "",
    is_synthetic: bool = False,
    compute_energies: bool = True,
    dense_output: bool = False,
    max_abs_state: float = DEFAULT_MAX_ABS_STATE,
) -> Trajectory:
    """Integrate the planar double pendulum over ``t_span`` and return a ``Trajectory``.

    Supports forward (``t_span[1] > t_span[0]``) and backward (``t_span[1] < t_span[0]``)
    integration across all :class:`~chaoscam.contracts.parameters.SolverMethod` backends:

    - ``SolverMethod.RK4``: classical fixed-step RK4 with ``max_step = config.dt``.
    - ``SolverMethod.IMPLICIT_MIDPOINT``: symplectic time-reversible implicit midpoint
      with Newton iteration using ``physics.lagrangian.state_jacobian_analytic``.
    - ``SolverMethod.RK45``: adaptive Dormand-Prince 5(4) with dense output.
    - ``SolverMethod.DOP853``: adaptive 8th-order Dormand-Prince reference solver
      with dense output.
    """
    params.validate()
    cfg = config if config is not None else SolverConfig()
    if not isinstance(cfg.method, SolverMethod):
        cfg = SolverConfig(
            method=SolverMethod(cfg.method),
            rtol=cfg.rtol,
            atol=cfg.atol,
            dt=cfg.dt,
            max_step=cfg.max_step,
        )

    if len(t_span) != 2:
        raise ValueError(f"t_span must be a 2-tuple (t0, tf), got {t_span!r}")
    t0, tf = float(t_span[0]), float(t_span[1])
    if not (math.isfinite(t0) and math.isfinite(tf)):
        raise ValueError(f"t_span endpoints must be finite, got ({t0}, {tf})")

    y0 = _coerce_state0(state0)
    if y0.shape != (4,):
        raise ValueError(f"state0 must have shape (4,), got {y0.shape}")
    _check_state_finite(y0, label="initial state", t=t0, max_abs_state=max_abs_state)

    eval_times = _prepare_t_eval(t0, tf, cfg, t_eval)
    backward = tf < t0

    meta: dict[str, Any] = {
        "method": cfg.method.value,
        "rtol": float(cfg.rtol),
        "atol": float(cfg.atol),
        "dt": float(cfg.dt),
        "max_step": float(cfg.max_step),
        "backward": backward,
        "t_span": (t0, tf),
    }

    # Degenerate zero-duration interval
    if t0 == tf:
        states = np.repeat(y0[np.newaxis, :], eval_times.size, axis=0)
        meta.update({"wall_time_s": 0.0, "nfev": 0, "njev": 0, "n_steps": 0, "status": "ok"})
    elif cfg.method == SolverMethod.RK4:
        states, info = rk4_integrate_with_info(
            lambda y: derivatives(y, params),
            y0,
            eval_times,
            max_step=cfg.dt,
            max_abs_state=max_abs_state,
        )
        # Ensure we cover the full span if t_eval doesn't start at t0 (rare custom t_eval case)
        if abs(float(eval_times[0]) - t0) > _SPAN_BOUND_TOL:
            t_with_start = np.concatenate(([t0], eval_times))
            states_all, info = rk4_integrate_with_info(
                lambda y: derivatives(y, params),
                y0,
                t_with_start,
                max_step=cfg.dt,
                max_abs_state=max_abs_state,
            )
            states = states_all[1:]
        meta.update(info)
        meta["status"] = "ok"
    elif cfg.method == SolverMethod.IMPLICIT_MIDPOINT:
        imp_tol = min(max(cfg.atol, 1e-13), 1e-10)
        jac_fn = lambda y: state_jacobian_analytic(y, params)
        if abs(float(eval_times[0]) - t0) > _SPAN_BOUND_TOL:
            t_with_start = np.concatenate(([t0], eval_times))
            states_all, info = implicit_midpoint_integrate_with_info(
                lambda y: derivatives(y, params),
                y0,
                t_with_start,
                jacobian=jac_fn,
                max_step=cfg.dt,
                tol=imp_tol,
                max_iter=30,
                method="newton",
                max_abs_state=max_abs_state,
            )
            states = states_all[1:]
        else:
            states, info = implicit_midpoint_integrate_with_info(
                lambda y: derivatives(y, params),
                y0,
                eval_times,
                jacobian=jac_fn,
                max_step=cfg.dt,
                tol=imp_tol,
                max_iter=30,
                method="newton",
                max_abs_state=max_abs_state,
            )
        meta.update(info)
        meta["status"] = "ok"
    elif cfg.method in (SolverMethod.RK45, SolverMethod.DOP853):
        if not math.isfinite(cfg.max_step) or cfg.max_step <= 0.0:
            raise ValueError(f"config.max_step must be finite and positive, got {cfg.max_step}")
        if not math.isfinite(cfg.rtol) or cfg.rtol <= 0.0:
            raise ValueError(f"config.rtol must be finite and positive, got {cfg.rtol}")
        if not math.isfinite(cfg.atol) or cfg.atol <= 0.0:
            raise ValueError(f"config.atol must be finite and positive, got {cfg.atol}")

        def _rhs(_t: float, y: np.ndarray) -> np.ndarray:
            return derivatives(y, params)

        t_start = time.perf_counter()
        sol = solve_ivp(
            _rhs,
            (t0, tf),
            y0,
            method=cfg.method.value,
            rtol=cfg.rtol,
            atol=cfg.atol,
            max_step=abs(cfg.max_step),
            dense_output=True,
        )
        wall_time_s = time.perf_counter() - t_start

        if not sol.success or sol.sol is None:
            raise NumericalInstabilityError(
                f"Adaptive solver {cfg.method.value} failed on ({t0}, {tf}): {sol.message}"
            )

        states = np.asarray(sol.sol(eval_times), dtype=np.float64).T
        if not np.all(np.isfinite(states)):
            raise NumericalInstabilityError(
                f"Adaptive solver {cfg.method.value} produced non-finite states on ({t0}, {tf})"
            )
        if max_abs_state > 0.0 and float(np.max(np.abs(states))) > max_abs_state:
            raise NumericalInstabilityError(
                f"Adaptive solver {cfg.method.value} exceeded state bound ({max_abs_state:.3e}): "
                f"max|y|={float(np.max(np.abs(states))):.3e}"
            )

        meta.update(
            {
                "wall_time_s": wall_time_s,
                "nfev": int(sol.nfev),
                "njev": int(sol.njev),
                "nlu": int(sol.nlu),
                "n_steps": int(max(0, sol.t.size - 1)),
                "status": "ok",
                "message": str(sol.message),
            }
        )
        if dense_output:
            meta["dense_output_sol"] = sol.sol
    else:
        raise ValueError(f"Unsupported SolverMethod: {cfg.method!r}")

    energies: np.ndarray | None = None
    if compute_energies:
        energies, e_meta = _energy_diagnostics(states, params)
        meta.update(e_meta)

    return Trajectory(
        timestamps=eval_times.copy(),
        states=states,
        params=params,
        solver=cfg.method.value,
        is_synthetic=is_synthetic,
        label=label,
        energies=energies,
        metadata=meta,
    )


def solve_reference_trajectory(
    state0: PhysicalState | np.ndarray,
    t_span: tuple[float, float],
    params: PendulumParameters,
    t_eval: np.ndarray | None = None,
    *,
    rtol: float = 1e-12,
    atol: float = 1e-14,
    max_step: float = 0.005,
    dt: float = 0.002,
    label: str = "reference_dop853",
    is_synthetic: bool = True,
) -> Trajectory:
    """Solve a high-accuracy DOP853 reference trajectory."""
    cfg = SolverConfig(
        method=SolverMethod.DOP853,
        rtol=rtol,
        atol=atol,
        dt=dt,
        max_step=max_step,
    )
    return solve_trajectory(
        state0,
        t_span,
        params,
        config=cfg,
        t_eval=t_eval,
        label=label,
        is_synthetic=is_synthetic,
        compute_energies=True,
    )

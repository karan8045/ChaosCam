"""Implicit midpoint geometric (symplectic, time-reversible) ODE integrator.

Solves the 1-stage Gauss-Legendre implicit midpoint rule:

    y_{n+1} = y_n + h * f((t_n + t_{n+1}) / 2, (y_n + y_{n+1}) / 2)

using Newton iteration with the exact analytic state Jacobian from
``chaoscam.physics.lagrangian.state_jacobian_analytic`` (or fixed-point
iteration when no Jacobian is supplied).
"""

from __future__ import annotations

import inspect
import math
import time
from collections.abc import Callable
from typing import Any, Literal

import numpy as np

from chaoscam.contracts.parameters import PendulumParameters
from chaoscam.contracts.physical_state import PhysicalState, Trajectory
from chaoscam.core.exceptions import NumericalInstabilityError
from chaoscam.physics.energy import compute_energy
from chaoscam.physics.lagrangian import derivatives, state_jacobian_analytic
from chaoscam.solvers.rk4 import (
    DEFAULT_MAX_ABS_STATE,
    _check_state_finite,
    _coerce_state0,
    _count_substeps,
    _normalize_rhs,
    _validate_t_eval,
)

IterationMethod = Literal["auto", "newton", "fixed_point"]


def _normalize_jac(
    jac: Callable[..., np.ndarray] | None,
) -> Callable[[float, np.ndarray], np.ndarray] | None:
    """Wrap either autonomous ``J(y)`` or time-dependent ``J(t, y)`` into ``J(t, y)``."""
    if jac is None:
        return None
    try:
        sig = inspect.signature(jac)
    except (TypeError, ValueError):
        return lambda t, y: np.asarray(jac(t, y), dtype=np.float64)

    pos_params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    if has_varargs:
        return lambda t, y: np.asarray(jac(t, y), dtype=np.float64)

    required_pos = [p for p in pos_params if p.default is inspect.Parameter.empty]
    if len(pos_params) == 1 or (len(required_pos) == 1 and pos_params[0].name != "t"):
        return lambda _t, y: np.asarray(jac(y), dtype=np.float64)
    return lambda t, y: np.asarray(jac(t, y), dtype=np.float64)


def _implicit_midpoint_step_normalized(
    rhs: Callable[[float, np.ndarray], np.ndarray],
    jac: Callable[[float, np.ndarray], np.ndarray] | None,
    t: float,
    y: np.ndarray,
    dt: float,
    *,
    tol: float,
    max_iter: int,
    method: IterationMethod,
    max_abs_state: float,
) -> tuple[np.ndarray, int, int, int, float]:
    """Perform one implicit midpoint step and return ``(y_next, iters, nfev, njev, res_norm)``."""
    use_newton = (method == "newton") or (method == "auto" and jac is not None)
    if use_newton and jac is None:
        raise ValueError("Newton iteration requires a Jacobian callable")

    dim = y.size
    eye = np.eye(dim, dtype=np.float64)
    t_mid = t + 0.5 * dt

    # Explicit Euler predictor provides an accurate initial guess for Newton/fixed-point
    f0 = rhs(t, y)
    _check_state_finite(f0, label="implicit midpoint predictor RHS", t=t, max_abs_state=0.0)
    nfev = 1
    njev = 0
    y_cur = y + dt * f0
    _check_state_finite(y_cur, label="implicit midpoint predictor", t=t + dt, max_abs_state=max_abs_state)

    last_res_norm = math.inf
    for iteration in range(1, max_iter + 1):
        y_mid = 0.5 * (y + y_cur)
        f_mid = rhs(t_mid, y_mid)
        nfev += 1
        _check_state_finite(f_mid, label="implicit midpoint RHS", t=t_mid, max_abs_state=0.0)

        residual = y_cur - y - dt * f_mid
        res_norm = float(np.max(np.abs(residual)))
        scale = 1.0 + float(np.max(np.abs(y_cur)))
        last_res_norm = res_norm

        if use_newton:
            assert jac is not None
            j_f = jac(t_mid, y_mid)
            njev += 1
            if not np.all(np.isfinite(j_f)):
                raise NumericalInstabilityError(
                    f"Non-finite Jacobian in implicit midpoint at t={t_mid:.6g}"
                )
            j_g = eye - 0.5 * dt * j_f
            try:
                delta = np.linalg.solve(j_g, -residual)
            except np.linalg.LinAlgError as exc:
                raise NumericalInstabilityError(
                    f"Singular Newton matrix in implicit midpoint at t={t:.6g}: {exc}"
                ) from exc
            if not np.all(np.isfinite(delta)):
                raise NumericalInstabilityError(
                    f"Non-finite Newton update in implicit midpoint at t={t:.6g}"
                )
            y_next = y_cur + delta
            step_norm = float(np.max(np.abs(delta)))
        else:
            y_next = y + dt * f_mid
            step_norm = float(np.max(np.abs(y_next - y_cur)))

        _check_state_finite(y_next, label="implicit midpoint iterate", t=t + dt, max_abs_state=max_abs_state)
        y_cur = y_next

        if step_norm <= tol * scale and res_norm <= max(10.0 * tol, tol) * scale:
            return y_cur, iteration, nfev, njev, res_norm

    raise NumericalInstabilityError(
        f"Implicit midpoint ({'newton' if use_newton else 'fixed_point'}) failed to converge "
        f"at t={t:.6g}, dt={dt:.6g} after {max_iter} iterations (residual={last_res_norm:.3e}, tol={tol:.3e})"
    )


def implicit_midpoint_step(
    f: Callable[..., np.ndarray],
    y: np.ndarray,
    dt: float,
    t: float = 0.0,
    *,
    jacobian: Callable[..., np.ndarray] | None = None,
    tol: float = 1e-12,
    max_iter: int = 30,
    method: IterationMethod = "auto",
    max_abs_state: float = DEFAULT_MAX_ABS_STATE,
) -> tuple[np.ndarray, dict[str, int | float | str]]:
    """Advance an ODE state by a single implicit midpoint step of size ``dt``."""
    if not math.isfinite(dt):
        raise ValueError(f"dt must be finite, got {dt}")
    if not math.isfinite(t):
        raise ValueError(f"t must be finite, got {t}")
    if not math.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"tol must be finite and positive, got {tol}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")
    if method not in ("auto", "newton", "fixed_point"):
        raise ValueError(f"method must be 'auto', 'newton', or 'fixed_point', got {method!r}")

    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim != 1:
        raise ValueError(f"State y must be 1D, got shape {y_arr.shape}")
    _check_state_finite(y_arr, label="input state", t=t, max_abs_state=max_abs_state)

    if dt == 0.0:
        return y_arr.copy(), {"iterations": 0, "nfev": 0, "njev": 0, "residual": 0.0, "method": method}

    rhs = _normalize_rhs(f)
    jac = _normalize_jac(jacobian)
    y_next, iters, nfev, njev, res_norm = _implicit_midpoint_step_normalized(
        rhs,
        jac,
        float(t),
        y_arr,
        float(dt),
        tol=tol,
        max_iter=max_iter,
        method=method,
        max_abs_state=max_abs_state,
    )
    resolved_method = "newton" if (method == "newton" or (method == "auto" and jac is not None)) else "fixed_point"
    return y_next, {
        "iterations": iters,
        "nfev": nfev,
        "njev": njev,
        "residual": res_norm,
        "method": resolved_method,
    }


def implicit_midpoint_integrate_with_info(
    f: Callable[..., np.ndarray],
    y0: np.ndarray | PhysicalState,
    t_eval: np.ndarray,
    *,
    jacobian: Callable[..., np.ndarray] | None = None,
    max_step: float | None = None,
    tol: float = 1e-12,
    max_iter: int = 30,
    method: IterationMethod = "auto",
    max_abs_state: float = DEFAULT_MAX_ABS_STATE,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Integrate an ODE across ``t_eval`` using implicit midpoint and return diagnostics."""
    if max_step is not None and (not math.isfinite(max_step) or max_step <= 0.0):
        raise ValueError(f"max_step must be finite and positive, got {max_step}")
    if not math.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"tol must be finite and positive, got {tol}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")
    if method not in ("auto", "newton", "fixed_point"):
        raise ValueError(f"method must be 'auto', 'newton', or 'fixed_point', got {method!r}")

    y_init = _coerce_state0(y0)
    _check_state_finite(y_init, label="initial state", max_abs_state=max_abs_state)
    t_arr, _direction = _validate_t_eval(t_eval)
    rhs = _normalize_rhs(f)
    jac = _normalize_jac(jacobian)
    resolved_method = "newton" if (method == "newton" or (method == "auto" and jac is not None)) else "fixed_point"

    t_start = time.perf_counter()
    n_out = t_arr.size
    out = np.empty((n_out, y_init.size), dtype=np.float64)
    out[0] = y_init

    y = y_init.copy()
    n_steps = 0
    total_iters = 0
    max_iters_seen = 0
    total_nfev = 0
    total_njev = 0
    max_residual = 0.0

    for i in range(n_out - 1):
        t_cur = float(t_arr[i])
        t_next = float(t_arr[i + 1])
        seg_dt = t_next - t_cur
        if seg_dt == 0.0:
            out[i + 1] = y
            continue

        n_sub = _count_substeps(seg_dt, max_step)

        h = seg_dt / n_sub
        t_sub = t_cur
        for j in range(n_sub):
            step_h = (t_next - t_sub) if j == n_sub - 1 else h
            y, iters, nfev, njev, res_norm = _implicit_midpoint_step_normalized(
                rhs,
                jac,
                t_sub,
                y,
                step_h,
                tol=tol,
                max_iter=max_iter,
                method=method,
                max_abs_state=max_abs_state,
            )
            t_sub = t_next if j == n_sub - 1 else (t_sub + step_h)
            n_steps += 1
            total_iters += iters
            if iters > max_iters_seen:
                max_iters_seen = iters
            total_nfev += nfev
            total_njev += njev
            if res_norm > max_residual:
                max_residual = res_norm

        out[i + 1] = y

    wall_time_s = time.perf_counter() - t_start
    info: dict[str, Any] = {
        "method": "IMPLICIT_MIDPOINT",
        "iteration_scheme": resolved_method,
        "n_steps": n_steps,
        "total_iterations": total_iters,
        "mean_iterations": (total_iters / n_steps) if n_steps > 0 else 0.0,
        "max_iterations": max_iters_seen,
        "max_residual": max_residual,
        "nfev": total_nfev,
        "njev": total_njev,
        "wall_time_s": wall_time_s,
        "max_step": max_step,
        "tol": tol,
        "backward": bool(n_out >= 2 and t_arr[-1] < t_arr[0]),
    }
    return out, info


def implicit_midpoint_integrate(
    f: Callable[..., np.ndarray],
    y0: np.ndarray | PhysicalState,
    t_eval: np.ndarray,
    *,
    jacobian: Callable[..., np.ndarray] | None = None,
    max_step: float | None = None,
    tol: float = 1e-12,
    max_iter: int = 30,
    method: IterationMethod = "auto",
    max_abs_state: float = DEFAULT_MAX_ABS_STATE,
) -> np.ndarray:
    """Integrate an ODE across ``t_eval`` using the implicit midpoint rule."""
    states, _info = implicit_midpoint_integrate_with_info(
        f,
        y0,
        t_eval,
        jacobian=jacobian,
        max_step=max_step,
        tol=tol,
        max_iter=max_iter,
        method=method,
        max_abs_state=max_abs_state,
    )
    return states


def implicit_midpoint_integrate_trajectory(
    state0: PhysicalState | np.ndarray,
    t_eval: np.ndarray,
    params: PendulumParameters,
    *,
    max_step: float | None = None,
    tol: float = 1e-12,
    max_iter: int = 30,
    method: IterationMethod = "newton",
    max_abs_state: float = DEFAULT_MAX_ABS_STATE,
    label: str = "",
    is_synthetic: bool = False,
    compute_energies: bool = True,
) -> Trajectory:
    """Integrate the double pendulum with implicit midpoint using analytic Jacobian."""
    params.validate()
    y0 = _coerce_state0(state0)
    if y0.shape != (4,):
        raise ValueError(f"Pendulum state0 must have shape (4,), got {y0.shape}")
    t_arr, _ = _validate_t_eval(t_eval)

    def _rhs(y: np.ndarray) -> np.ndarray:
        return derivatives(y, params)

    jac_fn = (lambda y: state_jacobian_analytic(y, params)) if method != "fixed_point" else None
    states, info = implicit_midpoint_integrate_with_info(
        _rhs,
        y0,
        t_arr,
        jacobian=jac_fn,
        max_step=max_step,
        tol=tol,
        max_iter=max_iter,
        method=method,
        max_abs_state=max_abs_state,
    )

    energies: np.ndarray | None = None
    if compute_energies:
        e_dict = compute_energy(states, params)
        energies = np.asarray(e_dict["total"], dtype=np.float64)
        e0 = float(energies[0])
        max_drift = float(np.max(np.abs(energies - e0)))
        ref_scale = max(
            abs(e0),
            (params.m1 * params.effective_r1 + params.m2 * (params.L1 + params.effective_r2)) * params.g,
            1e-12,
        )
        info["energy_initial"] = e0
        info["energy_max_drift"] = max_drift
        info["energy_relative_drift"] = max_drift / ref_scale

    info["status"] = "ok"
    return Trajectory(
        timestamps=t_arr.copy(),
        states=states,
        params=params,
        solver="IMPLICIT_MIDPOINT",
        is_synthetic=is_synthetic,
        label=label,
        energies=energies,
        metadata=info,
    )

"""Classical fixed-step 4th-order Runge-Kutta (RK4) integrator."""

from __future__ import annotations

import inspect
import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from chaoscam.contracts.parameters import PendulumParameters
from chaoscam.contracts.physical_state import PhysicalState, Trajectory
from chaoscam.core.exceptions import NumericalInstabilityError
from chaoscam.physics.energy import compute_energy
from chaoscam.physics.lagrangian import derivatives

DEFAULT_MAX_ABS_STATE = 1e9


def _coerce_state0(state0: PhysicalState | np.ndarray) -> np.ndarray:
    """Convert a PhysicalState or array-like to a finite float64 vector."""
    if isinstance(state0, PhysicalState):
        arr = state0.as_array()
    else:
        arr = np.asarray(state0, dtype=np.float64).copy()
    if arr.ndim != 1:
        raise ValueError(f"Initial state must be 1D, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise NumericalInstabilityError(f"Non-finite initial state: {arr}")
    return arr


def _normalize_rhs(f: Callable[..., np.ndarray]) -> Callable[[float, np.ndarray], np.ndarray]:
    """Wrap either autonomous ``f(y)`` or time-dependent ``f(t, y)`` into ``f(t, y)``."""
    try:
        sig = inspect.signature(f)
    except (TypeError, ValueError):
        return lambda t, y: np.asarray(f(t, y), dtype=np.float64)

    pos_params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    if has_varargs:
        return lambda t, y: np.asarray(f(t, y), dtype=np.float64)

    required_pos = [p for p in pos_params if p.default is inspect.Parameter.empty]
    if len(pos_params) == 1 or (len(required_pos) == 1 and pos_params[0].name != "t"):
        return lambda _t, y: np.asarray(f(y), dtype=np.float64)
    return lambda t, y: np.asarray(f(t, y), dtype=np.float64)


def _validate_t_eval(t_eval: np.ndarray) -> tuple[np.ndarray, int]:
    """Validate 1D finite monotonic timestamps and return ``(arr, direction)``.

    Direction is ``+1`` for ascending (or single-point), ``-1`` for descending.
    """
    t = np.asarray(t_eval, dtype=np.float64)
    if t.ndim != 1 or t.size == 0:
        raise ValueError(f"t_eval must be a non-empty 1D array, got shape {t.shape}")
    if not np.all(np.isfinite(t)):
        raise ValueError("t_eval must contain only finite timestamps")
    if t.size == 1:
        return t, 1

    diffs = np.diff(t)
    if np.all(diffs >= 0.0):
        return t, 1
    if np.all(diffs <= 0.0):
        return t, -1
    raise ValueError("t_eval must be monotonic (either non-decreasing or non-increasing)")


def _check_state_finite(
    y: np.ndarray,
    *,
    label: str = "state",
    t: float | None = None,
    max_abs_state: float = DEFAULT_MAX_ABS_STATE,
) -> None:
    if not np.all(np.isfinite(y)):
        where = f" at t={t:.6g}" if t is not None else ""
        raise NumericalInstabilityError(f"Non-finite {label}{where}: {y}")
    if max_abs_state > 0.0 and float(np.max(np.abs(y))) > max_abs_state:
        where = f" at t={t:.6g}" if t is not None else ""
        raise NumericalInstabilityError(
            f"State magnitude exceeded instability bound ({max_abs_state:.3e}){where}: "
            f"max|y|={float(np.max(np.abs(y))):.3e}"
        )


def _count_substeps(seg_dt: float, max_step: float | None) -> int:
    """Return uniform substep count avoiding floating-point ceil overshoot on exact multiples."""
    if max_step is None:
        return 1
    tol_step = max_step * (1.0 + 1e-12)
    abs_dt = abs(seg_dt)
    if abs_dt <= tol_step:
        return 1
    return int(math.ceil(abs_dt / tol_step))


def _rk4_step_normalized(
    rhs: Callable[[float, np.ndarray], np.ndarray],
    t: float,
    y: np.ndarray,
    dt: float,
    max_abs_state: float,
) -> np.ndarray:
    """Internal single RK4 step using an already-normalized ``rhs(t, y)``."""
    k1 = rhs(t, y)
    _check_state_finite(k1, label="RK4 stage k1", t=t, max_abs_state=0.0)

    k2 = rhs(t + 0.5 * dt, y + 0.5 * dt * k1)
    _check_state_finite(k2, label="RK4 stage k2", t=t + 0.5 * dt, max_abs_state=0.0)

    k3 = rhs(t + 0.5 * dt, y + 0.5 * dt * k2)
    _check_state_finite(k3, label="RK4 stage k3", t=t + 0.5 * dt, max_abs_state=0.0)

    k4 = rhs(t + dt, y + dt * k3)
    _check_state_finite(k4, label="RK4 stage k4", t=t + dt, max_abs_state=0.0)

    y_next = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    _check_state_finite(y_next, label="RK4 state", t=t + dt, max_abs_state=max_abs_state)
    return y_next


def rk4_step(
    f: Callable[..., np.ndarray],
    y: np.ndarray,
    dt: float,
    t: float = 0.0,
    *,
    max_abs_state: float = DEFAULT_MAX_ABS_STATE,
) -> np.ndarray:
    """Advance an ODE state by a single classical RK4 step of size ``dt``.

    Supports both autonomous ``f(y)`` and non-autonomous ``f(t, y)`` callables.
    Negative ``dt`` is permitted for backward-time integration.
    """
    if not math.isfinite(dt):
        raise ValueError(f"dt must be finite, got {dt}")
    if not math.isfinite(t):
        raise ValueError(f"t must be finite, got {t}")

    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim != 1:
        raise ValueError(f"State y must be 1D, got shape {y_arr.shape}")
    _check_state_finite(y_arr, label="input state", t=t, max_abs_state=max_abs_state)

    if dt == 0.0:
        return y_arr.copy()

    rhs = _normalize_rhs(f)
    return _rk4_step_normalized(rhs, float(t), y_arr, float(dt), max_abs_state)


def rk4_integrate_with_info(
    f: Callable[..., np.ndarray],
    y0: np.ndarray | PhysicalState,
    t_eval: np.ndarray,
    *,
    max_step: float | None = None,
    max_abs_state: float = DEFAULT_MAX_ABS_STATE,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Integrate ``y' = f(t, y)`` (or ``f(y)``) with classical RK4 and return diagnostics.

    Supports non-uniform and backward-monotonic ``t_eval`` grids. If ``max_step``
    is supplied, any interval ``|t[i+1] - t[i]| > max_step`` is uniformly
    subdivided so step size never exceeds ``max_step``.
    """
    if max_step is not None and (not math.isfinite(max_step) or max_step <= 0.0):
        raise ValueError(f"max_step must be finite and positive, got {max_step}")

    y_init = _coerce_state0(y0)
    _check_state_finite(y_init, label="initial state", max_abs_state=max_abs_state)
    t_arr, _direction = _validate_t_eval(t_eval)
    rhs = _normalize_rhs(f)

    t_start = time.perf_counter()
    n_out = t_arr.size
    dim = y_init.size
    out = np.empty((n_out, dim), dtype=np.float64)
    out[0] = y_init

    y = y_init.copy()
    n_steps = 0
    nfev = 0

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
            # Snap final substep directly to t_next to eliminate accumulation drift
            step_h = (t_next - t_sub) if j == n_sub - 1 else h
            y = _rk4_step_normalized(rhs, t_sub, y, step_h, max_abs_state)
            t_sub = t_next if j == n_sub - 1 else (t_sub + step_h)
            n_steps += 1
            nfev += 4

        out[i + 1] = y

    wall_time_s = time.perf_counter() - t_start
    info: dict[str, Any] = {
        "method": "RK4",
        "n_steps": n_steps,
        "nfev": nfev,
        "wall_time_s": wall_time_s,
        "max_step": max_step,
        "backward": bool(n_out >= 2 and t_arr[-1] < t_arr[0]),
    }
    return out, info


def rk4_integrate(
    f: Callable[..., np.ndarray],
    y0: np.ndarray | PhysicalState,
    t_eval: np.ndarray,
    *,
    max_step: float | None = None,
    max_abs_state: float = DEFAULT_MAX_ABS_STATE,
) -> np.ndarray:
    """Integrate ``y' = f(t, y)`` (or ``f(y)``) with classical RK4 across ``t_eval``.

    Returns an array of shape ``(len(t_eval), dim)``.
    """
    states, _info = rk4_integrate_with_info(
        f,
        y0,
        t_eval,
        max_step=max_step,
        max_abs_state=max_abs_state,
    )
    return states


def rk4_integrate_trajectory(
    state0: PhysicalState | np.ndarray,
    t_eval: np.ndarray,
    params: PendulumParameters,
    *,
    max_step: float | None = None,
    max_abs_state: float = DEFAULT_MAX_ABS_STATE,
    label: str = "",
    is_synthetic: bool = False,
    compute_energies: bool = True,
) -> Trajectory:
    """Integrate the double pendulum using classical RK4 and return a ``Trajectory``."""
    params.validate()
    y0 = _coerce_state0(state0)
    if y0.shape != (4,):
        raise ValueError(f"Pendulum state0 must have shape (4,), got {y0.shape}")
    t_arr, _ = _validate_t_eval(t_eval)

    def _rhs(y: np.ndarray) -> np.ndarray:
        return derivatives(y, params)

    states, info = rk4_integrate_with_info(
        _rhs,
        y0,
        t_arr,
        max_step=max_step,
        max_abs_state=max_abs_state,
    )

    energies: np.ndarray | None = None
    if compute_energies:
        e_dict = compute_energy(states, params)
        energies = np.asarray(e_dict["total"], dtype=np.float64)
        e0 = float(energies[0])
        max_drift = float(np.max(np.abs(energies - e0)))
        ref_scale = max(abs(e0), (params.m1 * params.effective_r1 + params.m2 * (params.L1 + params.effective_r2)) * params.g, 1e-12)
        info["energy_initial"] = e0
        info["energy_max_drift"] = max_drift
        info["energy_relative_drift"] = max_drift / ref_scale

    info["status"] = "ok"
    return Trajectory(
        timestamps=t_arr.copy(),
        states=states,
        params=params,
        solver="RK4",
        is_synthetic=is_synthetic,
        label=label,
        energies=energies,
        metadata=info,
    )

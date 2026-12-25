"""Exact event-interpolated Poincaré section crossings.

Never uses arbitrary frame sampling: crossings of a section surface
``g(state) = 0`` are detected by sign changes between adjacent samples (with
branch-cut protection for periodic angles) and refined via linear interpolation
or Hermite cubic root finding (``scipy.optimize.brentq``). Also supports exact
event-driven ODE integration via ``scipy.integrate.solve_ivp(..., events=...)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from chaoscam.contracts.parameters import PendulumParameters
from chaoscam.contracts.physical_state import Trajectory, wrap_angle
from chaoscam.physics.lagrangian import derivatives

CrossingDirection = Literal["positive", "negative", "both"]
InterpolationMode = Literal["linear", "cubic"]

_ANGLE_VARS = frozenset({"theta1", "theta2", "theta_rel"})
_STATE_INDEX: dict[str, int] = {"theta1": 0, "omega1": 1, "theta2": 2, "omega2": 3}


@dataclass
class PoincareSection:
    """Collection of interpolated crossings of a Poincaré surface of section."""

    crossing_times: np.ndarray  # (K,)
    crossing_states: np.ndarray  # (K, 4)
    section_var: str
    section_value: float
    direction: str
    x_var: str
    y_var: str
    points_x: np.ndarray  # (K,)
    points_y: np.ndarray  # (K,)
    interpolation: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.crossing_times.shape[0])


def _extract_var_series(states: np.ndarray, var: str, wrap_angles: bool) -> np.ndarray:
    if var == "theta1":
        return np.asarray(wrap_angle(states[:, 0]) if wrap_angles else states[:, 0], dtype=np.float64)
    if var == "omega1":
        return np.asarray(states[:, 1], dtype=np.float64)
    if var == "theta2":
        return np.asarray(wrap_angle(states[:, 2]) if wrap_angles else states[:, 2], dtype=np.float64)
    if var == "omega2":
        return np.asarray(states[:, 3], dtype=np.float64)
    if var == "theta_rel":
        rel = states[:, 2] - states[:, 0]
        return np.asarray(wrap_angle(rel) if wrap_angles else rel, dtype=np.float64)
    if var == "omega_rel":
        return np.asarray(states[:, 3] - states[:, 1], dtype=np.float64)
    raise ValueError(
        f"Unsupported Poincaré variable {var!r}. "
        "Choose from theta1, omega1, theta2, omega2, theta_rel, omega_rel."
    )


def _direction_matches(slope: float, direction: CrossingDirection) -> bool:
    if direction == "positive":
        return slope > 0.0
    if direction == "negative":
        return slope < 0.0
    if direction == "both":
        return slope != 0.0
    raise ValueError(f"direction must be 'positive', 'negative', or 'both', got {direction!r}")


def _hermite_eval(u: float, y0: float, y1: float, dy0: float, dy1: float, dt: float) -> float:
    """Evaluate cubic Hermite polynomial at normalized coordinate ``u in [0, 1]``."""
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2
    return h00 * y0 + h10 * dt * dy0 + h01 * y1 + h11 * dt * dy1


def _hermite_deriv(u: float, y0: float, y1: float, dy0: float, dy1: float, dt: float) -> float:
    """Evaluate time derivative ``dy/dt`` of cubic Hermite interpolant at ``u in [0, 1]``."""
    u2 = u * u
    dh00 = 6.0 * u2 - 6.0 * u
    dh10 = 3.0 * u2 - 4.0 * u + 1.0
    dh01 = -6.0 * u2 + 6.0 * u
    dh11 = 3.0 * u2 - 2.0 * u
    return (dh00 * y0 + dh10 * dt * dy0 + dh01 * y1 + dh11 * dt * dy1) / dt


def compute_poincare_section(
    trajectory_or_states: Trajectory | np.ndarray,
    timestamps: np.ndarray | None = None,
    *,
    section_var: str = "theta2",
    section_value: float = 0.0,
    direction: CrossingDirection = "positive",
    wrap_section: bool = True,
    wrap_output_angles: bool = True,
    x_var: str = "theta1",
    y_var: str = "omega1",
    interpolation: InterpolationMode = "cubic",
    dedup_tol_s: float = 1e-10,
) -> PoincareSection:
    """Compute exact interpolated Poincaré crossings from a sampled trajectory.

    For angular section variables with ``wrap_section=True``, the signed shortest
    distance ``g(t) = wrap_angle(theta(t) - section_value)`` is monitored and
    branch-cut jumps near ``+-pi`` are explicitly rejected so no spurious crossings
    occur.

    When ``interpolation="cubic"`` and ``section_var`` is an angle, cubic Hermite
    interpolation uses the exact kinematic derivative ``d(theta)/dt = omega`` and
    refines the root with ``scipy.optimize.brentq``.
    """
    if interpolation not in ("linear", "cubic"):
        raise ValueError(f"interpolation must be 'linear' or 'cubic', got {interpolation!r}")
    if direction not in ("positive", "negative", "both"):
        raise ValueError(f"direction must be 'positive', 'negative', or 'both', got {direction!r}")

    if isinstance(trajectory_or_states, Trajectory):
        states = np.asarray(trajectory_or_states.states, dtype=np.float64)
        t = (
            np.asarray(trajectory_or_states.timestamps, dtype=np.float64)
            if timestamps is None
            else np.asarray(timestamps, dtype=np.float64)
        )
    else:
        states = np.asarray(trajectory_or_states, dtype=np.float64)
        if timestamps is None:
            raise ValueError("timestamps must be provided when passing a raw state array.")
        t = np.asarray(timestamps, dtype=np.float64)

    if states.ndim != 2 or states.shape[1] != 4:
        raise ValueError(f"states must have shape (N, 4), got {states.shape}")
    if t.ndim != 1 or t.shape[0] != states.shape[0]:
        raise ValueError("timestamps and states length mismatch.")
    if t.size < 2:
        return PoincareSection(
            crossing_times=np.empty(0, dtype=np.float64),
            crossing_states=np.empty((0, 4), dtype=np.float64),
            section_var=section_var,
            section_value=float(section_value),
            direction=direction,
            x_var=x_var,
            y_var=y_var,
            points_x=np.empty(0, dtype=np.float64),
            points_y=np.empty(0, dtype=np.float64),
            interpolation=interpolation,
            metadata={"n_input_samples": int(t.size)},
        )
    if np.any(np.diff(t) <= 0.0):
        raise ValueError("timestamps must be strictly increasing.")

    is_angle_sec = section_var in _ANGLE_VARS and wrap_section

    # Unwrap angle columns locally/globally so interpolants are smooth across +-pi
    states_smooth = states.copy()
    states_smooth[:, 0] = np.unwrap(states_smooth[:, 0])
    states_smooth[:, 2] = np.unwrap(states_smooth[:, 2])

    raw_sec = _extract_var_series(states_smooth, section_var, wrap_angles=False)
    if is_angle_sec:
        g = np.asarray(wrap_angle(raw_sec - section_value), dtype=np.float64)
    else:
        g = raw_sec - section_value

    # Precompute cubic splines for smooth state interpolation when requested
    use_spline = interpolation == "cubic" and t.size >= 4
    state_splines = [CubicSpline(t, states_smooth[:, j]) for j in range(4)] if use_spline else None
    g_spline = CubicSpline(t, g) if (use_spline and not is_angle_sec) else None

    # Exact kinematic derivatives for angular section Hermite interpolation
    if section_var == "theta1":
        dg_dt = states_smooth[:, 1]
    elif section_var == "theta2":
        dg_dt = states_smooth[:, 3]
    elif section_var == "theta_rel":
        dg_dt = states_smooth[:, 3] - states_smooth[:, 1]
    else:
        dg_dt = None

    crossing_times: list[float] = []
    crossing_states: list[np.ndarray] = []

    for i in range(t.size - 1):
        g0 = float(g[i])
        g1 = float(g[i + 1])

        # Reject branch-cut jumps where wrapped angle jumps from +pi to -pi or vice versa
        if is_angle_sec:
            if abs(g1 - g0) >= np.pi or abs(raw_sec[i + 1] - raw_sec[i]) >= np.pi:
                continue

        # Check exact sample hit at left endpoint (avoid double counting right endpoint)
        if g0 == 0.0:
            slope = float(dg_dt[i]) if dg_dt is not None else float((g1 - g0) / (t[i + 1] - t[i]))
            if _direction_matches(slope, direction):
                tc = float(t[i])
                if not crossing_times or abs(tc - crossing_times[-1]) > dedup_tol_s:
                    crossing_times.append(tc)
                    crossing_states.append(states_smooth[i].copy())
            continue

        # Strict sign change across interval (t[i], t[i+1])
        if g0 * g1 >= 0.0:
            continue

        dt_seg = float(t[i + 1] - t[i])

        if interpolation == "cubic" and is_angle_sec and dg_dt is not None:
            # Local unwrapped offset guarantees continuity across any branch cut
            y0 = g0
            y1 = g1
            dy0 = float(dg_dt[i])
            dy1 = float(dg_dt[i + 1])
            f_u = lambda u: _hermite_eval(u, y0, y1, dy0, dy1, dt_seg)
            try:
                u_root = float(brentq(f_u, 0.0, 1.0, xtol=1e-13, rtol=1e-13))
            except ValueError:
                u_root = -g0 / (g1 - g0)
            slope = _hermite_deriv(u_root, y0, y1, dy0, dy1, dt_seg)
        elif interpolation == "cubic" and g_spline is not None:
            try:
                tc_root = float(brentq(g_spline, float(t[i]), float(t[i + 1]), xtol=1e-13, rtol=1e-13))
                u_root = (tc_root - float(t[i])) / dt_seg
                slope = float(g_spline(tc_root, 1))
            except ValueError:
                u_root = -g0 / (g1 - g0)
                slope = (g1 - g0) / dt_seg
        else:
            u_root = -g0 / (g1 - g0)
            slope = (g1 - g0) / dt_seg

        if not _direction_matches(slope, direction):
            continue

        tc = float(t[i] + u_root * dt_seg)
        if crossing_times and abs(tc - crossing_times[-1]) <= dedup_tol_s:
            continue

        if state_splines is not None and interpolation == "cubic":
            st_c = np.array([float(sp(tc)) for sp in state_splines], dtype=np.float64)
        else:
            st_c = (1.0 - u_root) * states_smooth[i] + u_root * states_smooth[i + 1]

        crossing_times.append(tc)
        crossing_states.append(st_c)

    if crossing_times:
        c_times = np.asarray(crossing_times, dtype=np.float64)
        c_states = np.vstack(crossing_states)
        if wrap_output_angles:
            c_states[:, 0] = wrap_angle(c_states[:, 0])
            c_states[:, 2] = wrap_angle(c_states[:, 2])
        pts_x = _extract_var_series(c_states, x_var, wrap_angles=wrap_output_angles)
        pts_y = _extract_var_series(c_states, y_var, wrap_angles=wrap_output_angles)
    else:
        c_times = np.empty(0, dtype=np.float64)
        c_states = np.empty((0, 4), dtype=np.float64)
        pts_x = np.empty(0, dtype=np.float64)
        pts_y = np.empty(0, dtype=np.float64)

    return PoincareSection(
        crossing_times=c_times,
        crossing_states=c_states,
        section_var=section_var,
        section_value=float(section_value),
        direction=direction,
        x_var=x_var,
        y_var=y_var,
        points_x=pts_x,
        points_y=pts_y,
        interpolation=interpolation,
        metadata={
            "n_input_samples": int(t.size),
            "n_crossings": int(c_times.size),
            "wrap_section": bool(wrap_section),
        },
    )


def integrate_poincare_section(
    state0: np.ndarray,
    params: PendulumParameters,
    t_span: tuple[float, float],
    *,
    section_var: str = "theta2",
    section_value: float = 0.0,
    direction: CrossingDirection = "positive",
    x_var: str = "theta1",
    y_var: str = "omega1",
    method: str = "DOP853",
    rtol: float = 1e-10,
    atol: float = 1e-12,
    max_step: float = 0.02,
    wrap_output_angles: bool = True,
) -> PoincareSection:
    """Compute exact Poincaré crossings directly via ``solve_ivp`` event detection."""
    if direction not in ("positive", "negative", "both"):
        raise ValueError(f"direction must be 'positive', 'negative', or 'both', got {direction!r}")
    y0 = np.asarray(state0, dtype=np.float64).reshape(4)
    is_angle = section_var in _ANGLE_VARS

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        return derivatives(y, params)

    def event_fn(_t: float, y: np.ndarray) -> float:
        if section_var == "theta_rel":
            val = y[2] - y[0]
        elif section_var == "omega_rel":
            val = y[3] - y[1]
        else:
            val = y[_STATE_INDEX[section_var]]
        if is_angle:
            # sin((val - section_value)/2) vanishes cleanly at 2*pi*k without a branch cut!
            return float(np.sin(0.5 * (val - section_value)))
        return float(val - section_value)

    if direction == "positive":
        # Note: sin(u/2) flips sign cleanly, so filter exact direction after solve
        event_fn.direction = 0.0  # type: ignore[attr-defined]
    elif direction == "negative":
        event_fn.direction = 0.0  # type: ignore[attr-defined]
    else:
        event_fn.direction = 0.0  # type: ignore[attr-defined]
    event_fn.terminal = False  # type: ignore[attr-defined]

    sol = solve_ivp(
        rhs,
        (float(t_span[0]), float(t_span[1])),
        y0,
        method=method,
        events=event_fn,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
    )
    if not sol.success:
        raise RuntimeError(f"Poincaré integration failed: {sol.message}")

    ev_t = sol.t_events[0] if sol.t_events else np.empty(0, dtype=np.float64)
    ev_y = sol.y_events[0] if sol.y_events else np.empty((0, 4), dtype=np.float64)

    keep_t: list[float] = []
    keep_y: list[np.ndarray] = []
    for tc, yc in zip(ev_t, ev_y):
        dy = derivatives(yc, params)
        if section_var == "theta_rel":
            vel = float(yc[3] - yc[1])
        elif section_var == "omega_rel":
            vel = float(dy[3] - dy[1])
        else:
            vel = float(dy[_STATE_INDEX[section_var]])
        if _direction_matches(vel, direction):
            keep_t.append(float(tc))
            keep_y.append(np.asarray(yc, dtype=np.float64))

    if keep_t:
        c_times = np.asarray(keep_t, dtype=np.float64)
        c_states = np.vstack(keep_y)
        if wrap_output_angles:
            c_states[:, 0] = wrap_angle(c_states[:, 0])
            c_states[:, 2] = wrap_angle(c_states[:, 2])
        pts_x = _extract_var_series(c_states, x_var, wrap_angles=wrap_output_angles)
        pts_y = _extract_var_series(c_states, y_var, wrap_angles=wrap_output_angles)
    else:
        c_times = np.empty(0, dtype=np.float64)
        c_states = np.empty((0, 4), dtype=np.float64)
        pts_x = np.empty(0, dtype=np.float64)
        pts_y = np.empty(0, dtype=np.float64)

    return PoincareSection(
        crossing_times=c_times,
        crossing_states=c_states,
        section_var=section_var,
        section_value=float(section_value),
        direction=direction,
        x_var=x_var,
        y_var=y_var,
        points_x=pts_x,
        points_y=pts_y,
        interpolation="solve_ivp_event",
        metadata={"nfev": int(sol.nfev), "solver": method},
    )

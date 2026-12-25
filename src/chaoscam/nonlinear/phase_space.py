"""Phase-space trajectory utilities, wrapped/unwrapped planes, and energy projections.

Uses ChaosCam's canonical state ordering ``[theta1, omega1, theta2, omega2]`` and
SI units (``rad``, ``rad/s``, ``m``, ``J``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from chaoscam.contracts.parameters import PendulumParameters
from chaoscam.contracts.physical_state import Trajectory, wrap_angle
from chaoscam.physics.energy import compute_energy

ANGLE_INDICES: tuple[int, int] = (0, 2)

_VAR_LABELS: dict[str, tuple[str, str]] = {
    "theta1": ("theta_1", "rad"),
    "omega1": ("omega_1", "rad/s"),
    "theta2": ("theta_2", "rad"),
    "omega2": ("omega_2", "rad/s"),
    "theta_rel": ("theta_2 - theta_1", "rad"),
    "omega_rel": ("omega_2 - omega_1", "rad/s"),
    "x1": ("x_1", "m"),
    "y1": ("y_1", "m"),
    "x2": ("x_2", "m"),
    "y2": ("y_2", "m"),
    "vx1": ("v_{x1}", "m/s"),
    "vy1": ("v_{y1}", "m/s"),
    "vx2": ("v_{x2}", "m/s"),
    "vy2": ("v_{y2}", "m/s"),
    "speed1": ("|v_1|", "m/s"),
    "speed2": ("|v_2|", "m/s"),
    "kinetic": ("T", "J"),
    "potential": ("V", "J"),
    "total_energy": ("E", "J"),
}

_ANGLE_VARS = frozenset({"theta1", "theta2", "theta_rel"})
_CARTESIAN_VARS = frozenset({"x1", "y1", "x2", "y2", "vx1", "vy1", "vx2", "vy2", "speed1", "speed2"})
_ENERGY_VARS = frozenset({"kinetic", "potential", "total_energy"})


@dataclass
class PhaseSpaceProjection:
    """2D projection of a dynamical trajectory onto a chosen plane."""

    x: np.ndarray
    y: np.ndarray
    x_var: str
    y_var: str
    x_label: str
    y_label: str
    x_unit: str
    y_unit: str
    wrapped: bool = False
    timestamps: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _as_states_and_params(
    trajectory_or_states: Trajectory | np.ndarray,
    params: PendulumParameters | None = None,
) -> tuple[np.ndarray, np.ndarray | None, PendulumParameters | None]:
    if isinstance(trajectory_or_states, Trajectory):
        states = np.asarray(trajectory_or_states.states, dtype=np.float64)
        timestamps = np.asarray(trajectory_or_states.timestamps, dtype=np.float64)
        eff_params = trajectory_or_states.params if params is None else params
        return states, timestamps, eff_params

    states = np.asarray(trajectory_or_states, dtype=np.float64)
    if states.ndim != 2 or states.shape[1] != 4:
        raise ValueError(f"Expected states shape (N, 4), got {states.shape}")
    return states, None, params


def wrapped_states(states: np.ndarray, angle_indices: tuple[int, ...] = ANGLE_INDICES) -> np.ndarray:
    """Return a copy of ``states`` with angular columns wrapped into ``(-pi, pi]``."""
    out = np.array(states, dtype=np.float64, copy=True)
    if out.ndim == 1:
        for idx in angle_indices:
            out[idx] = float(wrap_angle(out[idx]))
    elif out.ndim == 2:
        for idx in angle_indices:
            out[:, idx] = wrap_angle(out[:, idx])
    else:
        raise ValueError(f"Expected 1D or 2D array, got shape {out.shape}")
    return out


def unwrapped_states(states: np.ndarray, angle_indices: tuple[int, ...] = ANGLE_INDICES) -> np.ndarray:
    """Return a copy of ``states`` with angular columns unwrapped continuously."""
    out = np.array(states, dtype=np.float64, copy=True)
    if out.ndim == 1:
        return out
    if out.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {out.shape}")
    for idx in angle_indices:
        out[:, idx] = np.unwrap(out[:, idx])
    return out


def cartesian_velocity(
    trajectory_or_states: Trajectory | np.ndarray,
    params: PendulumParameters | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Cartesian velocities ``(vx1, vy1, vx2, vy2)`` in ``m/s`` (+Y upward)."""
    states, _, eff_params = _as_states_and_params(trajectory_or_states, params)
    if eff_params is None:
        raise ValueError("PendulumParameters required to compute Cartesian velocities.")

    th1, w1, th2, w2 = states[:, 0], states[:, 1], states[:, 2], states[:, 3]
    l1, l2 = eff_params.L1, eff_params.L2
    vx1 = l1 * w1 * np.cos(th1)
    vy1 = l1 * w1 * np.sin(th1)
    vx2 = vx1 + l2 * w2 * np.cos(th2)
    vy2 = vy1 + l2 * w2 * np.sin(th2)
    return vx1, vy1, vx2, vy2


def extract_variable(
    trajectory_or_states: Trajectory | np.ndarray,
    var_name: str,
    *,
    wrap_angles: bool = True,
    params: PendulumParameters | None = None,
) -> np.ndarray:
    """Extract a named 1D observable array from a trajectory or state matrix."""
    if var_name not in _VAR_LABELS:
        raise ValueError(
            f"Unknown variable {var_name!r}. Valid options: {sorted(_VAR_LABELS.keys())}"
        )

    states, _, eff_params = _as_states_and_params(trajectory_or_states, params)
    th1, w1, th2, w2 = states[:, 0], states[:, 1], states[:, 2], states[:, 3]

    if var_name == "theta1":
        return np.asarray(wrap_angle(th1) if wrap_angles else np.unwrap(th1), dtype=np.float64)
    if var_name == "omega1":
        return np.array(w1, dtype=np.float64, copy=True)
    if var_name == "theta2":
        return np.asarray(wrap_angle(th2) if wrap_angles else np.unwrap(th2), dtype=np.float64)
    if var_name == "omega2":
        return np.array(w2, dtype=np.float64, copy=True)
    if var_name == "theta_rel":
        rel = th2 - th1
        return np.asarray(wrap_angle(rel) if wrap_angles else np.unwrap(rel), dtype=np.float64)
    if var_name == "omega_rel":
        return np.asarray(w2 - w1, dtype=np.float64)

    if var_name in _CARTESIAN_VARS:
        if eff_params is None:
            raise ValueError(f"PendulumParameters required to extract {var_name!r}.")
        if var_name in ("x1", "y1", "x2", "y2"):
            x1 = eff_params.L1 * np.sin(th1)
            y1 = -eff_params.L1 * np.cos(th1)
            x2 = x1 + eff_params.L2 * np.sin(th2)
            y2 = y1 - eff_params.L2 * np.cos(th2)
            return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}[var_name]
        vx1, vy1, vx2, vy2 = cartesian_velocity(states, eff_params)
        if var_name == "vx1":
            return vx1
        if var_name == "vy1":
            return vy1
        if var_name == "vx2":
            return vx2
        if var_name == "vy2":
            return vy2
        if var_name == "speed1":
            return np.hypot(vx1, vy1)
        return np.hypot(vx2, vy2)

    if var_name in _ENERGY_VARS:
        if eff_params is None:
            raise ValueError(f"PendulumParameters required to extract {var_name!r}.")
        en = compute_energy(states, eff_params)
        if var_name == "kinetic":
            return np.asarray(en["kinetic_total"], dtype=np.float64)
        if var_name == "potential":
            return np.asarray(en["potential"], dtype=np.float64)
        return np.asarray(en["total"], dtype=np.float64)

    raise AssertionError(f"Unhandled variable: {var_name}")


def extract_phase_plane(
    trajectory_or_states: Trajectory | np.ndarray,
    x_var: str = "theta1",
    y_var: str = "omega1",
    *,
    wrap_angles: bool = True,
    params: PendulumParameters | None = None,
) -> PhaseSpaceProjection:
    """Build a 2D :class:`PhaseSpaceProjection` for plotting or diagnostics."""
    _, timestamps, eff_params = _as_states_and_params(trajectory_or_states, params)
    x = extract_variable(trajectory_or_states, x_var, wrap_angles=wrap_angles, params=eff_params)
    y = extract_variable(trajectory_or_states, y_var, wrap_angles=wrap_angles, params=eff_params)
    x_label, x_unit = _VAR_LABELS[x_var]
    y_label, y_unit = _VAR_LABELS[y_var]
    used_wrap = wrap_angles and (x_var in _ANGLE_VARS or y_var in _ANGLE_VARS)
    return PhaseSpaceProjection(
        x=x,
        y=y,
        x_var=x_var,
        y_var=y_var,
        x_label=x_label,
        y_label=y_label,
        x_unit=x_unit,
        y_unit=y_unit,
        wrapped=used_wrap,
        timestamps=timestamps,
    )


def energy_surface_projection(
    trajectory_or_states: Trajectory | np.ndarray,
    params: PendulumParameters | None = None,
) -> dict[str, np.ndarray]:
    """Compute kinetic, potential, total, and drift energy series along a trajectory."""
    states, timestamps, eff_params = _as_states_and_params(trajectory_or_states, params)
    if eff_params is None:
        raise ValueError("PendulumParameters required for energy_surface_projection.")
    en = compute_energy(states, eff_params)
    total = np.asarray(en["total"], dtype=np.float64)
    kinetic = np.asarray(en["kinetic_total"], dtype=np.float64)
    potential = np.asarray(en["potential"], dtype=np.float64)
    out = {
        "kinetic": kinetic,
        "potential": potential,
        "total": total,
        "delta_energy": total - total[0] if total.size > 0 else total.copy(),
    }
    if timestamps is not None:
        out["timestamps"] = timestamps
    return out


def count_flips(angles: np.ndarray) -> int:
    """Count how many times an angle series crosses an odd multiple of ``pi`` (inverted position)."""
    arr = np.unwrap(np.asarray(angles, dtype=np.float64))
    if arr.size < 2:
        return 0
    # Each integer k = floor((theta + pi) / (2*pi)) labels a revolution sector centered at 2*pi*k.
    sector = np.floor((arr + np.pi) / (2.0 * np.pi)).astype(np.int64)
    return int(np.sum(np.abs(np.diff(sector))))


def phase_space_summary(
    trajectory_or_states: Trajectory | np.ndarray,
    params: PendulumParameters | None = None,
) -> dict[str, Any]:
    """Compute summary statistics for state variables, flips, and energy bounds."""
    states, timestamps, eff_params = _as_states_and_params(trajectory_or_states, params)
    if states.shape[0] == 0:
        raise ValueError("Cannot summarize an empty trajectory.")

    th1_u = np.unwrap(states[:, 0])
    th2_u = np.unwrap(states[:, 2])
    w1 = states[:, 1]
    w2 = states[:, 3]

    summary: dict[str, Any] = {
        "n_samples": int(states.shape[0]),
        "duration_s": float(timestamps[-1] - timestamps[0])
        if timestamps is not None and timestamps.size >= 2
        else 0.0,
        "theta1_range_rad": (float(np.min(th1_u)), float(np.max(th1_u))),
        "theta2_range_rad": (float(np.min(th2_u)), float(np.max(th2_u))),
        "omega1_rms_rad_s": float(np.sqrt(np.mean(w1 * w1))),
        "omega2_rms_rad_s": float(np.sqrt(np.mean(w2 * w2))),
        "omega1_max_abs_rad_s": float(np.max(np.abs(w1))),
        "omega2_max_abs_rad_s": float(np.max(np.abs(w2))),
        "flip_count_link1": count_flips(th1_u),
        "flip_count_link2": count_flips(th2_u),
    }

    if eff_params is not None:
        en = compute_energy(states, eff_params)
        tot = np.asarray(en["total"], dtype=np.float64)
        kin = np.asarray(en["kinetic_total"], dtype=np.float64)
        summary["energy_initial_j"] = float(tot[0])
        summary["energy_final_j"] = float(tot[-1])
        summary["energy_max_drift_j"] = float(np.max(np.abs(tot - tot[0])))
        summary["max_kinetic_j"] = float(np.max(kin))

    return summary

"""Bounded robust nonlinear least-squares parameter identification.

Fits a selected subset of :class:`PendulumParameters` fields while holding all
other parameters constant, using ``scipy.optimize.least_squares`` with
``loss="soft_l1"`` and Trust Region Reflective (``method="trf"``) bounds.
Wrapped angular residuals are used for angle observations and ``NaN`` / missing
entries are explicitly excluded from the objective.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from scipy.optimize import least_squares

from chaoscam.contracts.parameters import PendulumParameters, SolverConfig
from chaoscam.contracts.physical_state import wrap_angle
from chaoscam.identification.identifiability import IdentifiabilityReport, analyze_identifiability
from chaoscam.prediction.forecaster import integrate_open_loop, states_to_cartesian

ObservationMode = Literal["angles", "cartesian", "both"]

DEFAULT_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "m1": (1e-4, 50.0),
    "m2": (1e-4, 50.0),
    "L1": (1e-2, 5.0),
    "L2": (1e-2, 5.0),
    "g": (0.1, 30.0),
    "c1": (0.0, 2.0),
    "c2": (0.0, 2.0),
    "coulomb1": (0.0, 1.0),
    "coulomb2": (0.0, 1.0),
    "drag_coeff": (0.0, 2.0),
    "r1": (1e-3, 5.0),
    "r2": (1e-3, 5.0),
    "I1": (1e-8, 10.0),
    "I2": (1e-8, 10.0),
}


@dataclass
class ParameterFitResult:
    """Complete result of bounded robust nonlinear least-squares parameter fitting."""

    fitted_params: PendulumParameters
    param_names: tuple[str, ...]
    fitted_values: dict[str, float]
    initial_values: dict[str, float]
    bounds: dict[str, tuple[float, float]]
    std_errors: dict[str, float]
    correlation_matrix: np.ndarray
    residuals: np.ndarray
    rmse: float
    cost: float
    converged: bool
    status: int
    message: str
    nfev: int
    identifiability: IdentifiabilityReport
    metadata: dict[str, Any] = field(default_factory=dict)


def _replace_params(
    base: PendulumParameters, names: Sequence[str], values: np.ndarray
) -> PendulumParameters:
    updates = {name: float(val) for name, val in zip(names, values)}
    return dataclasses.replace(base, **updates)


def _build_bounds(
    names: Sequence[str],
    user_bounds: Mapping[str, tuple[float, float]] | None,
) -> tuple[np.ndarray, np.ndarray, dict[str, tuple[float, float]]]:
    lower = np.empty(len(names), dtype=np.float64)
    upper = np.empty(len(names), dtype=np.float64)
    resolved: dict[str, tuple[float, float]] = {}
    for i, name in enumerate(names):
        if user_bounds is not None and name in user_bounds:
            lo, hi = user_bounds[name]
        elif name in DEFAULT_PARAM_BOUNDS:
            lo, hi = DEFAULT_PARAM_BOUNDS[name]
        else:
            raise ValueError(f"Unknown or non-fittable parameter: {name!r}")
        if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
            raise ValueError(f"Invalid bounds for {name!r}: ({lo}, {hi})")
        lower[i] = float(lo)
        upper[i] = float(hi)
        resolved[name] = (float(lo), float(hi))
    return lower, upper, resolved


def _extract_initial_vector(
    base_params: PendulumParameters,
    names: Sequence[str],
    initial_values: Mapping[str, float] | None,
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    x0 = np.empty(len(names), dtype=np.float64)
    for i, name in enumerate(names):
        if initial_values is not None and name in initial_values:
            val = float(initial_values[name])
        else:
            raw = getattr(base_params, name)
            if raw is None:
                if name == "r1":
                    val = base_params.effective_r1
                elif name == "r2":
                    val = base_params.effective_r2
                elif name == "I1":
                    val = base_params.effective_I1
                elif name == "I2":
                    val = base_params.effective_I2
                else:
                    raise ValueError(f"Parameter {name!r} has no numeric value")
            else:
                val = float(raw)
        # Keep strictly inside [lower, upper]
        x0[i] = float(np.clip(val, lower[i], upper[i]))
    return x0


def fit_parameters(
    timestamps: np.ndarray,
    initial_state: np.ndarray,
    base_params: PendulumParameters,
    fit_params: Sequence[str],
    *,
    obs_angles: np.ndarray | None = None,
    obs_xy2: np.ndarray | None = None,
    obs_xy1: np.ndarray | None = None,
    mode: ObservationMode = "angles",
    bounds: Mapping[str, tuple[float, float]] | None = None,
    initial_values: Mapping[str, float] | None = None,
    solver_config: SolverConfig | None = None,
    loss: str = "soft_l1",
    f_scale: float = 0.05,
    max_nfev: int = 200,
    ftol: float = 1e-8,
    xtol: float = 1e-8,
    gtol: float = 1e-8,
    weights: np.ndarray | None = None,
) -> ParameterFitResult:
    """Estimate selected parameters of :class:`PendulumParameters` via bounded robust NLS.

    Args:
        timestamps: Strictly increasing timestamps ``(N,)`` in seconds.
        initial_state: Known/estimated origin state ``[theta1, omega1, theta2, omega2]``.
        base_params: Baseline parameters; fields NOT listed in ``fit_params`` stay fixed.
        fit_params: Names of parameters to estimate (e.g., ``["L1", "L2"]`` or ``["c1", "c2"]``).
        obs_angles: Optional observed angles ``(N, 2)`` as ``[theta1, theta2]`` (``NaN`` for missing).
        obs_xy2: Optional observed distal endpoint ``(N, 2)`` in meters (``NaN`` for missing).
        obs_xy1: Optional observed joint ``(N, 2)`` in meters (``NaN`` for missing).
        mode: Residual mode (``"angles"``, ``"cartesian"``, or ``"both"``).
        bounds: Optional per-parameter ``(low, high)`` bounds overriding defaults.
        initial_values: Optional initial guesses overriding ``base_params``.
        solver_config: Optional ODE integrator settings.
        loss: Robust loss passed to ``scipy.optimize.least_squares`` (default ``"soft_l1"``).
        f_scale: Soft margin between inlier and outlier residuals.
        weights: Optional non-negative scalar weights per sample ``(N,)``.
    """
    names = tuple(str(n) for n in fit_params)
    if not names:
        raise ValueError("fit_params must contain at least one parameter name")
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate parameter names in fit_params: {names}")

    t_arr = np.asarray(timestamps, dtype=np.float64)
    y0 = np.asarray(initial_state, dtype=np.float64).reshape(4)
    if t_arr.ndim != 1 or t_arr.size < 2:
        raise ValueError("timestamps must be a 1D array with at least 2 samples")
    if np.any(np.diff(t_arr) <= 0.0):
        raise ValueError("timestamps must be strictly increasing")

    if mode in ("angles", "both") and obs_angles is None:
        raise ValueError(f"obs_angles is required for mode={mode!r}")
    if mode in ("cartesian", "both") and (obs_xy2 is None and obs_xy1 is None):
        raise ValueError(f"obs_xy1 and/or obs_xy2 is required for mode={mode!r}")

    angles_arr = None if obs_angles is None else np.asarray(obs_angles, dtype=np.float64)
    xy1_arr = None if obs_xy1 is None else np.asarray(obs_xy1, dtype=np.float64)
    xy2_arr = None if obs_xy2 is None else np.asarray(obs_xy2, dtype=np.float64)

    if angles_arr is not None and angles_arr.shape != (t_arr.size, 2):
        raise ValueError(f"obs_angles must have shape ({t_arr.size}, 2), got {angles_arr.shape}")
    if xy1_arr is not None and xy1_arr.shape != (t_arr.size, 2):
        raise ValueError(f"obs_xy1 must have shape ({t_arr.size}, 2), got {xy1_arr.shape}")
    if xy2_arr is not None and xy2_arr.shape != (t_arr.size, 2):
        raise ValueError(f"obs_xy2 must have shape ({t_arr.size}, 2), got {xy2_arr.shape}")

    if weights is not None:
        w_arr = np.asarray(weights, dtype=np.float64)
        if w_arr.shape != (t_arr.size,) or np.any(w_arr < 0.0):
            raise ValueError("weights must be a non-negative 1D array matching timestamps")
        sqrt_w = np.sqrt(w_arr)
    else:
        sqrt_w = np.ones(t_arr.size, dtype=np.float64)

    # Pre-compute fixed finite masks so NaN / missing observations never enter the residual
    ang_mask = (
        np.isfinite(angles_arr) if (angles_arr is not None and mode in ("angles", "both")) else None
    )
    xy1_mask = (
        np.isfinite(xy1_arr) if (xy1_arr is not None and mode in ("cartesian", "both")) else None
    )
    xy2_mask = (
        np.isfinite(xy2_arr) if (xy2_arr is not None and mode in ("cartesian", "both")) else None
    )

    n_res_total = (
        (int(np.sum(ang_mask)) if ang_mask is not None else 0)
        + (int(np.sum(xy1_mask)) if xy1_mask is not None else 0)
        + (int(np.sum(xy2_mask)) if xy2_mask is not None else 0)
    )
    if n_res_total < len(names):
        raise ValueError(
            f"Not enough finite residuals ({n_res_total}) to fit {len(names)} parameter(s)"
        )

    lower, upper, resolved_bounds = _build_bounds(names, bounds)
    x0 = _extract_initial_vector(base_params, names, initial_values, lower, upper)
    use_cfg = SolverConfig() if solver_config is None else solver_config

    # Penalty scale returned if trial parameters cause solver divergence
    penalty_size = n_res_total

    def residual_fn(theta_vec: np.ndarray) -> np.ndarray:
        trial_params = _replace_params(base_params, names, theta_vec)
        try:
            pred_states = integrate_open_loop(y0, t_arr, trial_params, use_cfg)
        except Exception:
            return np.full(penalty_size, 1e3, dtype=np.float64)

        parts: list[np.ndarray] = []
        if ang_mask is not None and angles_arr is not None:
            pred_ang = np.column_stack([pred_states[:, 0], pred_states[:, 2]])
            diff = wrap_angle(pred_ang - angles_arr)
            diff_w = diff * sqrt_w[:, np.newaxis]
            parts.append(diff_w[ang_mask])

        if (xy1_mask is not None) or (xy2_mask is not None):
            pred_xy1, pred_xy2 = states_to_cartesian(pred_states, trial_params)
            if xy1_mask is not None and xy1_arr is not None:
                diff1 = (pred_xy1 - xy1_arr) * sqrt_w[:, np.newaxis]
                parts.append(diff1[xy1_mask])
            if xy2_mask is not None and xy2_arr is not None:
                diff2 = (pred_xy2 - xy2_arr) * sqrt_w[:, np.newaxis]
                parts.append(diff2[xy2_mask])

        res = np.concatenate(parts)
        if not np.all(np.isfinite(res)):
            return np.full(penalty_size, 1e3, dtype=np.float64)
        return res

    opt = least_squares(
        residual_fn,
        x0=x0,
        bounds=(lower, upper),
        method="trf",
        loss=loss,
        f_scale=float(f_scale),
        x_scale="jac",
        ftol=ftol,
        xtol=xtol,
        gtol=gtol,
        max_nfev=max_nfev,
    )

    fitted_vec = opt.x.astype(np.float64)
    fitted_params = _replace_params(base_params, names, fitted_vec)
    residuals = opt.fun.astype(np.float64)
    dof = max(1, residuals.size - len(names))
    residual_var = float(np.sum(residuals * residuals) / dof)
    rmse = float(np.sqrt(np.mean(residuals * residuals)))

    ident = analyze_identifiability(
        jacobian=opt.jac,
        param_names=names,
        residual_variance=residual_var,
        param_values=fitted_vec,
    )

    return ParameterFitResult(
        fitted_params=fitted_params,
        param_names=names,
        fitted_values={n: float(v) for n, v in zip(names, fitted_vec)},
        initial_values={n: float(v) for n, v in zip(names, x0)},
        bounds=resolved_bounds,
        std_errors=ident.std_errors,
        correlation_matrix=ident.correlation_matrix,
        residuals=residuals,
        rmse=rmse,
        cost=float(opt.cost),
        converged=bool(opt.success),
        status=int(opt.status),
        message=str(opt.message),
        nfev=int(opt.nfev),
        identifiability=ident,
        metadata={
            "mode": mode,
            "loss": loss,
            "f_scale": float(f_scale),
            "n_residuals": int(residuals.size),
            "degrees_of_freedom": int(dof),
            "residual_variance": residual_var,
        },
    )

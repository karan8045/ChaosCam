"""Dimensionless state-space norms, wrapped angular differences, and divergence fitting.

Never forces a positive Lyapunov slope: linear regression on ``ln(d(t))`` reports
negative, near-zero, flat, decaying, or saturated regimes honestly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from chaoscam.contracts.parameters import PendulumParameters, SolverConfig
from chaoscam.contracts.physical_state import wrap_angle
from chaoscam.physics.lagrangian import derivatives


@dataclass(frozen=True)
class StateNormConfig:
    """Scaling and angle-wrapping configuration for dimensionless state-space norms.

    For state vector ``v``, the dimensionless norm is::

        ||v||_S = sqrt(sum_i (diff_i / scales_i)^2)

    where angular indices are wrapped into ``(-pi, pi]`` prior to scaling.
    """

    scales: tuple[float, ...]
    wrap_indices: tuple[int, ...] = ()

    @classmethod
    def for_pendulum(cls, params: PendulumParameters) -> StateNormConfig:
        omega_scale = float(np.sqrt(params.g / params.L1)) if params.g > 0.0 else 1.0
        return cls(
            scales=(1.0, omega_scale, 1.0, omega_scale),
            wrap_indices=(0, 2),
        )

    @classmethod
    def euclidean(cls, dim: int) -> StateNormConfig:
        return cls(scales=tuple(1.0 for _ in range(dim)), wrap_indices=())

    def as_array(self) -> np.ndarray:
        arr = np.asarray(self.scales, dtype=np.float64)
        if np.any(arr <= 0.0) or not np.all(np.isfinite(arr)):
            raise ValueError(f"Norm scales must be finite and positive, got {self.scales}")
        return arr


@dataclass
class DivergenceCurve:
    """Separation curve between two trajectories in dimensionless state space."""

    timestamps: np.ndarray  # (N,)
    separation: np.ndarray  # (N,)
    log_separation: np.ndarray  # (N,) ln(max(sep, tiny))
    initial_separation: float
    max_separation: float
    saturation_index: int | None
    saturation_time: float | None
    norm_config: StateNormConfig
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExponentialFitResult:
    """Ordinary least-squares linear fit to ``ln(d(t))`` over an unsaturated window."""

    slope: float | None  # s^-1
    intercept: float | None
    r_squared: float | None
    std_err: float | None
    t_start: float | None
    t_end: float | None
    n_points: int
    residuals: np.ndarray | None
    is_valid: bool
    status: str  # "ok", "flat", "decaying", "saturated", "insufficient_data"
    notes: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


def state_difference(
    a: np.ndarray,
    b: np.ndarray,
    wrap_indices: tuple[int, ...] = (0, 2),
) -> np.ndarray:
    """Compute ``a - b`` with specified angular coordinates wrapped into ``(-pi, pi]``."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Shape mismatch: {arr_a.shape} vs {arr_b.shape}")
    diff = arr_a - arr_b
    if diff.ndim == 1:
        for idx in wrap_indices:
            diff[idx] = float(wrap_angle(diff[idx]))
    elif diff.ndim == 2:
        for idx in wrap_indices:
            diff[:, idx] = wrap_angle(diff[:, idx])
    else:
        raise ValueError(f"Expected 1D or 2D arrays, got shape {diff.shape}")
    return diff


def dimensionless_norm(
    diff: np.ndarray,
    scales: np.ndarray | tuple[float, ...] | None = None,
    *,
    params: PendulumParameters | None = None,
) -> float | np.ndarray:
    """Compute dimensionless Euclidean norm ``||diff / scales||_2``."""
    d = np.asarray(diff, dtype=np.float64)
    if scales is None:
        if params is not None and d.shape[-1] == 4:
            s = StateNormConfig.for_pendulum(params).as_array()
        else:
            s = np.ones(d.shape[-1], dtype=np.float64)
    else:
        s = np.asarray(scales, dtype=np.float64)
        if np.any(s <= 0.0) or not np.all(np.isfinite(s)):
            raise ValueError("scales must be finite and positive.")

    if d.ndim == 1:
        scaled = d / s
        return float(np.sqrt(np.dot(scaled, scaled)))
    if d.ndim == 2:
        scaled = d / s[np.newaxis, :]
        return np.sqrt(np.sum(scaled * scaled, axis=1))
    raise ValueError(f"Expected 1D or 2D diff array, got shape {d.shape}")


def compute_divergence_curve(
    states_a: np.ndarray,
    states_b: np.ndarray,
    timestamps: np.ndarray,
    *,
    scales: np.ndarray | tuple[float, ...] | None = None,
    wrap_indices: tuple[int, ...] | None = None,
    params: PendulumParameters | None = None,
    saturation_fraction: float = 0.9,
) -> DivergenceCurve:
    """Compute dimensionless separation and log-separation between two state histories."""
    a = np.asarray(states_a, dtype=np.float64)
    b = np.asarray(states_b, dtype=np.float64)
    t = np.asarray(timestamps, dtype=np.float64).ravel()
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError(f"states_a and states_b must have matching (N, D) shapes, got {a.shape}, {b.shape}")
    if t.shape[0] != a.shape[0]:
        raise ValueError(f"timestamps length ({t.shape[0]}) != states length ({a.shape[0]})")

    dim = a.shape[1]
    if wrap_indices is None:
        eff_wrap: tuple[int, ...] = (0, 2) if (params is not None and dim == 4) else ()
    else:
        eff_wrap = wrap_indices

    if scales is None:
        if params is not None and dim == 4:
            norm_cfg = StateNormConfig.for_pendulum(params)
            if wrap_indices is not None:
                norm_cfg = StateNormConfig(scales=norm_cfg.scales, wrap_indices=eff_wrap)
        else:
            norm_cfg = StateNormConfig(scales=tuple(1.0 for _ in range(dim)), wrap_indices=eff_wrap)
    else:
        norm_cfg = StateNormConfig(scales=tuple(float(v) for v in scales), wrap_indices=eff_wrap)

    diff = state_difference(a, b, wrap_indices=norm_cfg.wrap_indices)
    sep = np.asarray(dimensionless_norm(diff, norm_cfg.as_array()), dtype=np.float64)
    log_sep = np.log(np.maximum(sep, np.finfo(np.float64).tiny))

    max_sep = float(np.max(sep)) if sep.size > 0 else 0.0
    sat_idx: int | None = None
    sat_time: float | None = None
    if sep.size > 0 and max_sep > 0.0:
        hits = np.flatnonzero(sep >= saturation_fraction * max_sep)
        if hits.size > 0:
            sat_idx = int(hits[0])
            sat_time = float(t[sat_idx])

    return DivergenceCurve(
        timestamps=t.copy(),
        separation=sep,
        log_separation=log_sep,
        initial_separation=float(sep[0]) if sep.size > 0 else 0.0,
        max_separation=max_sep,
        saturation_index=sat_idx,
        saturation_time=sat_time,
        norm_config=norm_cfg,
    )


def fit_exponential_region(
    t: np.ndarray,
    log_sep: np.ndarray,
    *,
    t_start: float | None = None,
    t_end: float | None = None,
    min_points: int = 10,
    floor_log: float | None = None,
    saturation_fraction: float = 0.85,
    flat_slope_tol: float = 1e-3,
    min_r_squared: float = 0.0,
) -> ExponentialFitResult:
    """Fit ``ln(d(t)) = slope * t + intercept`` via OLS without forcing positive slope.

    When ``t_start`` and ``t_end`` are omitted, automatically selects the
    unsaturated segment between the initial value and ``saturation_fraction`` of
    the observed log-separation ceiling (and above ``floor_log`` when given).
    """
    ts = np.asarray(t, dtype=np.float64).ravel()
    ys = np.asarray(log_sep, dtype=np.float64).ravel()
    if ts.size != ys.size:
        raise ValueError("t and log_sep must have the same length.")

    finite_mask = np.isfinite(ts) & np.isfinite(ys)
    ts = ts[finite_mask]
    ys = ys[finite_mask]
    if ts.size < min_points:
        return ExponentialFitResult(
            slope=None,
            intercept=None,
            r_squared=None,
            std_err=None,
            t_start=None,
            t_end=None,
            n_points=int(ts.size),
            residuals=None,
            is_valid=False,
            status="insufficient_data",
            notes=f"Need at least {min_points} finite points for exponential fit, got {ts.size}.",
        )

    if t_start is not None or t_end is not None:
        lo = float(ts[0]) if t_start is None else float(t_start)
        hi = float(ts[-1]) if t_end is None else float(t_end)
        mask = (ts >= lo) & (ts <= hi)
        if floor_log is not None:
            mask &= ys >= floor_log
        t_fit = ts[mask]
        y_fit = ys[mask]
    else:
        y_min = float(np.min(ys))
        y_max = float(np.max(ys))
        span = y_max - y_min
        if span <= 1e-12:
            # Completely flat curve
            return ExponentialFitResult(
                slope=0.0,
                intercept=float(np.mean(ys)),
                r_squared=0.0,
                std_err=0.0,
                t_start=float(ts[0]),
                t_end=float(ts[-1]),
                n_points=int(ts.size),
                residuals=ys - np.mean(ys),
                is_valid=True,
                status="flat",
                notes="Log-separation curve is constant (zero dynamic range).",
            )
        y0 = float(ys[0])
        if y_max > y0 + 0.25:
            # Stop before hitting saturation plateau
            sat_level = y0 + saturation_fraction * (y_max - y0)
            sat_hits = np.flatnonzero(ys >= sat_level)
            end_idx = int(sat_hits[0]) + 1 if sat_hits.size > 0 else ys.size
        else:
            end_idx = ys.size

        start_idx = 0
        if floor_log is not None:
            above = np.flatnonzero(ys[:end_idx] >= floor_log)
            if above.size > 0:
                start_idx = int(above[0])

        t_fit = ts[start_idx:end_idx]
        y_fit = ys[start_idx:end_idx]

    if t_fit.size < min_points:
        return ExponentialFitResult(
            slope=None,
            intercept=None,
            r_squared=None,
            std_err=None,
            t_start=float(t_fit[0]) if t_fit.size > 0 else None,
            t_end=float(t_fit[-1]) if t_fit.size > 0 else None,
            n_points=int(t_fit.size),
            residuals=None,
            is_valid=False,
            status="saturated" if (t_start is None and t_end is None) else "insufficient_data",
            notes=f"Selected fit window has only {t_fit.size} points (< min_points={min_points}).",
        )

    t_mean = float(np.mean(t_fit))
    y_mean = float(np.mean(y_fit))
    dt_c = t_fit - t_mean
    dy_c = y_fit - y_mean
    s_tt = float(np.dot(dt_c, dt_c))
    if s_tt <= 0.0:
        return ExponentialFitResult(
            slope=None,
            intercept=None,
            r_squared=None,
            std_err=None,
            t_start=float(t_fit[0]),
            t_end=float(t_fit[-1]),
            n_points=int(t_fit.size),
            residuals=None,
            is_valid=False,
            status="insufficient_data",
            notes="Zero variance in timestamps inside fit window.",
        )

    slope = float(np.dot(dt_c, dy_c) / s_tt)
    intercept = y_mean - slope * t_mean
    y_hat = slope * t_fit + intercept
    residuals = y_fit - y_hat
    ss_res = float(np.dot(residuals, residuals))
    ss_tot = float(np.dot(dy_c, dy_c))
    r_sq = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else 0.0
    dof = max(1, t_fit.size - 2)
    std_err = float(np.sqrt(ss_res / dof / s_tt))

    if abs(slope) <= flat_slope_tol:
        status = "flat"
    elif slope < 0.0:
        status = "decaying"
    else:
        status = "ok"

    is_valid = r_sq >= min_r_squared
    notes = f"OLS fit over [{t_fit[0]:.3f}, {t_fit[-1]:.3f}] s ({t_fit.size} pts): slope={slope:.4f} 1/s, R^2={r_sq:.3f}."
    return ExponentialFitResult(
        slope=slope,
        intercept=intercept,
        r_squared=r_sq,
        std_err=std_err,
        t_start=float(t_fit[0]),
        t_end=float(t_fit[-1]),
        n_points=int(t_fit.size),
        residuals=residuals,
        is_valid=is_valid,
        status=status,
        notes=notes,
        metadata={"dynamic_range_log": float(np.max(y_fit) - np.min(y_fit))},
    )


def compute_two_trajectory_divergence(
    state0: np.ndarray,
    perturbation: np.ndarray,
    params: PendulumParameters,
    t_span: tuple[float, float],
    *,
    solver_config: SolverConfig | None = None,
    t_eval: np.ndarray | None = None,
) -> DivergenceCurve:
    """Integrate reference and perturbed double-pendulum trajectories and measure divergence."""
    y0 = np.asarray(state0, dtype=np.float64).reshape(4)
    dy0 = np.asarray(perturbation, dtype=np.float64).reshape(4)
    cfg = SolverConfig() if solver_config is None else solver_config

    if t_eval is None:
        n_pts = max(2, int(round((t_span[1] - t_span[0]) / cfg.dt)) + 1)
        eval_t = np.linspace(float(t_span[0]), float(t_span[1]), n_pts)
    else:
        eval_t = np.asarray(t_eval, dtype=np.float64)

    method = cfg.method.value if cfg.method.value in ("RK45", "DOP853") else "DOP853"

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        return derivatives(y, params)

    sol_a = solve_ivp(
        rhs,
        (float(t_span[0]), float(t_span[1])),
        y0,
        method=method,
        t_eval=eval_t,
        rtol=cfg.rtol,
        atol=cfg.atol,
        max_step=cfg.max_step,
    )
    sol_b = solve_ivp(
        rhs,
        (float(t_span[0]), float(t_span[1])),
        y0 + dy0,
        method=method,
        t_eval=eval_t,
        rtol=cfg.rtol,
        atol=cfg.atol,
        max_step=cfg.max_step,
    )
    if not (sol_a.success and sol_b.success):
        raise RuntimeError(
            f"Two-trajectory integration failed: ref={sol_a.message!r}, pert={sol_b.message!r}"
        )

    return compute_divergence_curve(sol_a.y.T, sol_b.y.T, eval_t, params=params)

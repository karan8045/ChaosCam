"""Butterfly Effect multi-scale perturbation divergence analyzer.

Integrates a reference trajectory alongside perturbed copies spanning scales
such as ``1e-2`` down to ``1e-8`` (or finer), computing state-space divergence,
physical distal-bob Cartesian separation (m), threshold divergence time, and
honest numerical precision-floor warnings when perturbation scales approach
solver tolerances or IEEE-754 float64 limits.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy.integrate import solve_ivp

from chaoscam.chaos.divergence import (
    DivergenceCurve,
    StateNormConfig,
    compute_divergence_curve,
    dimensionless_norm,
)
from chaoscam.contracts.parameters import PendulumParameters
from chaoscam.physics.lagrangian import derivatives

DEFAULT_PERTURBATION_SCALES: tuple[float, ...] = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)


@dataclass
class ButterflyRun:
    """Single perturbation-scale divergence experiment."""

    perturbation_scale: float
    perturbation_vector: np.ndarray  # (4,)
    states_perturbed: np.ndarray  # (N, 4)
    divergence_curve: DivergenceCurve
    xy2_separation_m: np.ndarray  # (N,) distal bob Cartesian separation in meters
    divergence_time_s: float | None
    endpoint_separation: float
    endpoint_xy2_sep_m: float
    precision_floor_warning: bool
    warning_message: str = ""


@dataclass
class ButterflyAnalysisResult:
    """Collection of multi-scale butterfly-effect divergence runs."""

    reference_timestamps: np.ndarray  # (N,)
    reference_states: np.ndarray  # (N, 4)
    params: PendulumParameters
    divergence_threshold: float
    runs: list[ButterflyRun]
    precision_floor_value: float
    cancelled: bool = False
    notes: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


def _xy2_from_states(states: np.ndarray, params: PendulumParameters) -> tuple[np.ndarray, np.ndarray]:
    x2 = params.L1 * np.sin(states[:, 0]) + params.L2 * np.sin(states[:, 2])
    y2 = -params.L1 * np.cos(states[:, 0]) - params.L2 * np.cos(states[:, 2])
    return x2, y2


def _first_crossing_time(t: np.ndarray, values: np.ndarray, threshold: float) -> float | None:
    hits = np.flatnonzero(values >= threshold)
    if hits.size == 0:
        return None
    idx = int(hits[0])
    if idx == 0:
        return float(t[0])
    v0 = float(values[idx - 1])
    v1 = float(values[idx])
    if v1 == v0:
        return float(t[idx])
    frac = (threshold - v0) / (v1 - v0)
    return float(t[idx - 1] + frac * (t[idx] - t[idx - 1]))


def analyze_butterfly_effect(
    state0: np.ndarray,
    params: PendulumParameters,
    *,
    perturbation_scales: tuple[float, ...] = DEFAULT_PERTURBATION_SCALES,
    total_time: float = 15.0,
    dt: float = 0.01,
    divergence_threshold: float = 1.0,
    perturbation_direction: np.ndarray | None = None,
    method: str = "DOP853",
    rtol: float = 1e-10,
    atol: float = 1e-12,
    max_step: float = 0.02,
    cancel_event: threading.Event | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> ButterflyAnalysisResult:
    """Run multi-scale initial-condition perturbations from ``state0``."""
    y0 = np.asarray(state0, dtype=np.float64).reshape(4)
    if not np.all(np.isfinite(y0)):
        raise ValueError("Initial state contains non-finite values.")
    if total_time <= 0.0 or dt <= 0.0:
        raise ValueError("total_time and dt must be positive.")

    n_pts = max(2, int(round(total_time / dt)) + 1)
    t_eval = np.linspace(0.0, float(total_time), n_pts)

    norm_cfg = StateNormConfig.for_pendulum(params)
    s_vec = norm_cfg.as_array()
    eps_mach = float(np.finfo(np.float64).eps)
    ref_norm = max(1.0, float(dimensionless_norm(y0, s_vec)))
    precision_floor = max(atol, rtol * ref_norm, 10.0 * eps_mach * ref_norm)

    if perturbation_direction is None:
        raw_dir = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    else:
        raw_dir = np.asarray(perturbation_direction, dtype=np.float64).reshape(4)
    dir_norm = float(dimensionless_norm(raw_dir, s_vec))
    if dir_norm <= 0.0 or not np.isfinite(dir_norm):
        raise ValueError("perturbation_direction must be finite and nonzero.")
    unit_dir = raw_dir / dir_norm

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        return derivatives(y, params)

    sol_ref = solve_ivp(
        rhs,
        (0.0, float(total_time)),
        y0,
        method=method,
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
    )
    if not sol_ref.success:
        raise RuntimeError(f"Reference butterfly trajectory failed: {sol_ref.message}")
    states_ref = sol_ref.y.T
    x2_ref, y2_ref = _xy2_from_states(states_ref, params)

    runs: list[ButterflyRun] = []
    cancelled = False
    total_runs = len(perturbation_scales)

    for idx, scale in enumerate(perturbation_scales):
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break

        sc = float(scale)
        if sc <= 0.0 or not np.isfinite(sc):
            raise ValueError(f"Perturbation scale must be finite and positive, got {scale}")

        warn_flag = sc < 100.0 * precision_floor
        warn_msg = (
            f"Scale {sc:.1e} is within 100x of numerical precision floor ({precision_floor:.1e}); "
            "early divergence may reflect ODE solver truncation/rounding rather than true dynamics."
            if warn_flag
            else ""
        )

        delta = unit_dir * sc
        sol_p = solve_ivp(
            rhs,
            (0.0, float(total_time)),
            y0 + delta,
            method=method,
            t_eval=t_eval,
            rtol=rtol,
            atol=atol,
            max_step=max_step,
        )
        if not sol_p.success:
            raise RuntimeError(f"Perturbed trajectory (scale={sc:.1e}) failed: {sol_p.message}")
        states_p = sol_p.y.T

        div_curve = compute_divergence_curve(states_ref, states_p, t_eval, params=params)
        x2_p, y2_p = _xy2_from_states(states_p, params)
        xy2_sep = np.hypot(x2_p - x2_ref, y2_p - y2_ref)
        div_t = _first_crossing_time(t_eval, div_curve.separation, divergence_threshold)

        runs.append(
            ButterflyRun(
                perturbation_scale=sc,
                perturbation_vector=delta,
                states_perturbed=states_p,
                divergence_curve=div_curve,
                xy2_separation_m=xy2_sep,
                divergence_time_s=div_t,
                endpoint_separation=float(div_curve.separation[-1]),
                endpoint_xy2_sep_m=float(xy2_sep[-1]),
                precision_floor_warning=warn_flag,
                warning_message=warn_msg,
            )
        )
        if progress_callback is not None:
            progress_callback(idx + 1, total_runs)

    n_warn = sum(1 for r in runs if r.precision_floor_warning)
    notes = (
        f"Completed {len(runs)}/{total_runs} perturbation runs over [0, {total_time:.2f}] s. "
        f"Estimated numerical floor: {precision_floor:.2e}."
    )
    if n_warn:
        notes += f" ({n_warn} run(s) flagged near precision floor.)"

    return ButterflyAnalysisResult(
        reference_timestamps=t_eval,
        reference_states=states_ref,
        params=params,
        divergence_threshold=float(divergence_threshold),
        runs=runs,
        precision_floor_value=precision_floor,
        cancelled=cancelled,
        notes=notes,
        metadata={"rtol": rtol, "atol": atol, "method": method},
    )

"""Method A: Benettin two-trajectory largest Lyapunov exponent estimator.

Integrates a reference trajectory and a closely shadowed perturbed trajectory in
dimensionless (and angle-wrapped) phase space, periodically rescaling the
separation back to ``d0`` along the current separation vector.

Honesty guarantees:
- Never forces a positive exponent. Negative or near-zero converged values are
  reported verbatim.
- Short, non-converged, or numerically compromised runs return
  ``status="inconclusive"`` (or ``"failed"`` / ``"unstable"``) with
  ``exponent=None`` while preserving the diagnostic curve in
  ``time_series_t`` / ``time_series_lambda`` and ``metadata["raw_exponent"]``.
"""

from __future__ import annotations

import threading
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp

from chaoscam.chaos.divergence import StateNormConfig, dimensionless_norm, state_difference
from chaoscam.contracts.diagnostics import LyapunovResult
from chaoscam.contracts.parameters import PendulumParameters
from chaoscam.physics.lagrangian import derivatives


def benettin_largest_lyapunov(
    state0: np.ndarray,
    params: PendulumParameters | None = None,
    *,
    rhs: Callable[[np.ndarray], np.ndarray] | None = None,
    d0: float = 1e-7,
    renorm_dt: float = 0.05,
    total_time: float = 50.0,
    transient_time: float = 2.0,
    wrap_indices: tuple[int, ...] | None = None,
    scales: np.ndarray | tuple[float, ...] | None = None,
    method: str = "DOP853",
    rtol: float = 1e-10,
    atol: float = 1e-12,
    max_step: float | None = None,
    perturbation_dir: np.ndarray | None = None,
    seed: int = 0,
    convergence_window_fraction: float = 0.3,
    convergence_std_tol: float = 0.15,
    convergence_drift_tol: float = 0.25,
    cancel_event: threading.Event | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> LyapunovResult:
    """Estimate the largest Lyapunov exponent ``lambda_1`` (``1/s``) using Benettin's algorithm.

    Provide either ``params`` (for the ChaosCam double pendulum) or a generic
    autonomous vector field ``rhs(state) -> dstate/dt``.
    """
    if params is None and rhs is None:
        raise ValueError("Provide either 'params' (double pendulum) or 'rhs' (generic ODE).")
    if d0 <= 0.0 or not np.isfinite(d0):
        raise ValueError(f"d0 must be finite and positive, got {d0}")
    if renorm_dt <= 0.0 or not np.isfinite(renorm_dt):
        raise ValueError(f"renorm_dt must be finite and positive, got {renorm_dt}")
    if total_time <= 0.0 or not np.isfinite(total_time):
        raise ValueError(f"total_time must be finite and positive, got {total_time}")
    if transient_time < 0.0 or not np.isfinite(transient_time):
        raise ValueError(f"transient_time must be finite and non-negative, got {transient_time}")

    y_ref = np.asarray(state0, dtype=np.float64).ravel().copy()
    dim = y_ref.size
    if not np.all(np.isfinite(y_ref)):
        return LyapunovResult(
            method="benettin",
            exponent=None,
            status="failed",
            notes="Initial state contains non-finite values.",
        )

    if rhs is None:
        assert params is not None
        if dim != 4:
            raise ValueError(f"Double pendulum state must have length 4, got {dim}")
        ode_fn = lambda _t, y: derivatives(y, params)
        norm_cfg = StateNormConfig.for_pendulum(params)
        if wrap_indices is not None or scales is not None:
            eff_wrap = norm_cfg.wrap_indices if wrap_indices is None else wrap_indices
            eff_scales = norm_cfg.scales if scales is None else tuple(float(v) for v in scales)
            norm_cfg = StateNormConfig(scales=eff_scales, wrap_indices=eff_wrap)
    else:
        ode_fn = lambda _t, y: np.asarray(rhs(y), dtype=np.float64)
        eff_wrap = () if wrap_indices is None else wrap_indices
        eff_scales = tuple(1.0 for _ in range(dim)) if scales is None else tuple(float(v) for v in scales)
        norm_cfg = StateNormConfig(scales=eff_scales, wrap_indices=eff_wrap)

    s_vec = norm_cfg.as_array()
    eff_max_step = renorm_dt if max_step is None else min(float(max_step), renorm_dt)

    # Warn if d0 is uncomfortably close to numerical tolerances
    warnings_list: list[str] = []
    tol_floor = max(atol, rtol * max(1.0, float(np.linalg.norm(y_ref / s_vec))))
    if d0 < 50.0 * tol_floor:
        warnings_list.append(
            f"d0={d0:.2e} is close to solver tolerance floor ({tol_floor:.2e}); consider larger d0 or tighter rtol/atol."
        )

    # Optional transient burn-in onto attractor
    t_curr = 0.0
    if transient_time > 0.0:
        sol_tr = solve_ivp(
            ode_fn,
            (0.0, float(transient_time)),
            y_ref,
            method=method,
            rtol=rtol,
            atol=atol,
            max_step=max(eff_max_step, transient_time / 20.0),
        )
        if not sol_tr.success or not np.all(np.isfinite(sol_tr.y[:, -1])):
            return LyapunovResult(
                method="benettin",
                exponent=None,
                status="unstable",
                notes=f"Transient integration failed: {sol_tr.message}",
            )
        y_ref = sol_tr.y[:, -1].copy()
        t_curr = float(transient_time)

    # Initial unit perturbation in dimensionless space
    if perturbation_dir is None:
        rng = np.random.default_rng(seed)
        raw_dir = rng.standard_normal(dim)
    else:
        raw_dir = np.asarray(perturbation_dir, dtype=np.float64).ravel()
        if raw_dir.size != dim:
            raise ValueError(f"perturbation_dir length ({raw_dir.size}) != state dim ({dim})")
    raw_norm = float(dimensionless_norm(raw_dir, s_vec))
    if raw_norm <= 0.0 or not np.isfinite(raw_norm):
        raw_dir = np.zeros(dim, dtype=np.float64)
        raw_dir[0] = 1.0
        raw_norm = float(dimensionless_norm(raw_dir, s_vec))

    u = raw_dir * (d0 / raw_norm)
    y_pert = y_ref + u

    n_steps = max(1, int(round(total_time / renorm_dt)))
    times = np.empty(n_steps, dtype=np.float64)
    running_lambda = np.empty(n_steps, dtype=np.float64)
    local_rates = np.empty(n_steps, dtype=np.float64)

    log_sum = 0.0
    t_measure_start = t_curr
    completed = 0
    cancelled = False

    def coupled_rhs(_t: float, z: np.ndarray) -> np.ndarray:
        return np.concatenate([ode_fn(_t, z[:dim]), ode_fn(_t, z[dim:])])

    for k in range(n_steps):
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break

        t_next = t_curr + renorm_dt
        z0 = np.concatenate([y_ref, y_pert])
        sol = solve_ivp(
            coupled_rhs,
            (t_curr, t_next),
            z0,
            method=method,
            rtol=rtol,
            atol=atol,
            max_step=eff_max_step,
        )
        if not sol.success or not np.all(np.isfinite(sol.y[:, -1])):
            return LyapunovResult(
                method="benettin",
                exponent=None,
                time_series_t=times[:completed].copy() if completed > 0 else None,
                time_series_lambda=running_lambda[:completed].copy() if completed > 0 else None,
                status="unstable",
                notes=f"Integration failed at t={t_curr:.3f} s: {sol.message}",
                metadata={"completed_steps": completed, "warnings": warnings_list},
            )

        y_ref_new = sol.y[:dim, -1]
        y_pert_new = sol.y[dim:, -1]

        diff = state_difference(y_pert_new, y_ref_new, wrap_indices=norm_cfg.wrap_indices)
        d1 = float(dimensionless_norm(diff, s_vec))
        if not np.isfinite(d1) or d1 <= 0.0:
            return LyapunovResult(
                method="benettin",
                exponent=None,
                time_series_t=times[:completed].copy() if completed > 0 else None,
                time_series_lambda=running_lambda[:completed].copy() if completed > 0 else None,
                status="failed",
                notes=f"Degenerate perturbation norm d1={d1!r} at step {k}; check d0 and tolerances.",
                metadata={"completed_steps": completed, "warnings": warnings_list},
            )

        # Track stretching rate and rescale separation back to d0
        growth = float(np.log(d1 / d0))
        local_rates[k] = growth / renorm_dt
        log_sum += growth
        elapsed = t_next - t_measure_start
        running_lambda[k] = log_sum / elapsed
        times[k] = elapsed

        y_ref = y_ref_new
        y_pert = y_ref_new + diff * (d0 / d1)
        t_curr = t_next
        completed += 1

        if progress_callback is not None:
            progress_callback(completed, n_steps)

    times = times[:completed]
    running_lambda = running_lambda[:completed]
    local_rates = local_rates[:completed]

    if completed < 5:
        return LyapunovResult(
            method="benettin",
            exponent=None,
            time_series_t=times,
            time_series_lambda=running_lambda,
            status="inconclusive",
            notes="Too few completed Benettin steps to assess convergence.",
            metadata={"completed_steps": completed, "cancelled": cancelled, "warnings": warnings_list},
        )

    raw_exponent = float(running_lambda[-1])

    # Assess convergence on the tail window without biasing toward any sign
    win_n = max(5, int(round(convergence_window_fraction * completed)))
    tail = running_lambda[-win_n:]
    tail_std = float(np.std(tail))
    half = max(1, win_n // 2)
    tail_drift = abs(float(np.mean(tail[-half:]) - np.mean(tail[:half])))

    # Block-averaged standard error on local stretching rates (reduces autocorrelation bias)
    n_blocks = min(20, max(4, completed // 10))
    blocks = np.array_split(local_rates, n_blocks)
    block_means = np.array([float(np.mean(b)) for b in blocks if b.size > 0], dtype=np.float64)
    if block_means.size >= 2:
        se = float(np.std(block_means, ddof=1) / np.sqrt(block_means.size))
    else:
        se = tail_std
    ci = (raw_exponent - 1.96 * se, raw_exponent + 1.96 * se)

    # Adaptive tolerance allows small absolute fluctuation on large |lambda|
    scale_ref = max(1.0, abs(raw_exponent))
    converged = (
        not cancelled
        and completed >= 20
        and tail_std <= convergence_std_tol * scale_ref
        and tail_drift <= convergence_drift_tol * scale_ref
    )

    if converged:
        status = "converged"
        exponent: float | None = raw_exponent
        notes = (
            f"Converged Benettin estimate lambda_1 = {raw_exponent:.4f} 1/s "
            f"(95% CI [{ci[0]:.4f}, {ci[1]:.4f}], tail_std={tail_std:.4f})."
        )
    else:
        status = "inconclusive"
        exponent = None
        reason = "cancelled early" if cancelled else (
            f"insufficient steps ({completed})" if completed < 20
            else f"tail not yet settled (std={tail_std:.4f}, drift={tail_drift:.4f})"
        )
        notes = f"Benettin estimate inconclusive ({reason}); raw final value = {raw_exponent:.4f} 1/s."

    if warnings_list:
        notes += " " + " ".join(warnings_list)

    return LyapunovResult(
        method="benettin",
        exponent=exponent,
        spectrum=None,
        time_series_t=times,
        time_series_lambda=running_lambda,
        status=status,
        confidence_interval=ci,
        units="1/s",
        notes=notes,
        metadata={
            "raw_exponent": raw_exponent,
            "d0": float(d0),
            "renorm_dt": float(renorm_dt),
            "total_time_measured": float(times[-1]),
            "transient_time": float(transient_time),
            "completed_steps": completed,
            "cancelled": cancelled,
            "tail_std": tail_std,
            "tail_drift": tail_drift,
            "std_err": se,
            "local_rates": local_rates,
            "wrap_indices": list(norm_cfg.wrap_indices),
            "scales": list(s_vec),
            "warnings": warnings_list,
        },
    )

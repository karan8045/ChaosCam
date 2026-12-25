"""Method B: Tangent-space variational equations + periodic QR Lyapunov spectrum.

Implements Shimada–Nagashima / Benettin–Galgani–Giorgilli–Strelcyn periodic QR
reorthonormalization of the fundamental tangent matrix ``Phi(t)`` satisfying::

    d(y)/dt   = f(y)
    d(Phi)/dt = J(y) @ Phi,    Phi(0) = I_n

Supports:
1. Generic autonomous ODE systems ``rhs(y)`` with analytic ``jacobian(y)`` or
   central finite-difference Jacobian fallback (so stable linear systems,
   harmonic oscillators, and the Lorenz attractor work out of the box).
2. Double pendulum systems via ``params: PendulumParameters``, using
   ``chaoscam.physics.lagrangian.state_jacobian_analytic`` by default (or
   ``state_jacobian_fd`` when ``use_analytic_jacobian=False``).
"""

from __future__ import annotations

import threading
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp

from chaoscam.contracts.diagnostics import LyapunovResult
from chaoscam.contracts.parameters import PendulumParameters
from chaoscam.physics.lagrangian import derivatives, state_jacobian_analytic, state_jacobian_fd


def finite_difference_jacobian(
    rhs: Callable[[np.ndarray], np.ndarray],
    y: np.ndarray,
    eps: float = 1e-7,
) -> np.ndarray:
    """Compute central finite-difference Jacobian ``df/dy`` for a generic vector field."""
    arr = np.asarray(y, dtype=np.float64).ravel()
    n = arr.size
    jac = np.empty((n, n), dtype=np.float64)
    for j in range(n):
        step = max(eps, eps * abs(float(arr[j])))
        dy = np.zeros(n, dtype=np.float64)
        dy[j] = step
        fp = np.asarray(rhs(arr + dy), dtype=np.float64)
        fm = np.asarray(rhs(arr - dy), dtype=np.float64)
        jac[:, j] = (fp - fm) / (2.0 * step)
    return jac


def lorenz_rhs(
    state: np.ndarray,
    sigma: float = 10.0,
    rho: float = 28.0,
    beta: float = 8.0 / 3.0,
) -> np.ndarray:
    """Classic Lorenz-63 vector field ``dx/dt = f(x)``."""
    x, y, z = float(state[0]), float(state[1]), float(state[2])
    return np.array(
        [
            sigma * (y - x),
            x * (rho - z) - y,
            x * y - beta * z,
        ],
        dtype=np.float64,
    )


def lorenz_jacobian(
    state: np.ndarray,
    sigma: float = 10.0,
    rho: float = 28.0,
    beta: float = 8.0 / 3.0,
) -> np.ndarray:
    """Exact analytic Jacobian of the Lorenz-63 system."""
    x, y, z = float(state[0]), float(state[1]), float(state[2])
    return np.array(
        [
            [-sigma, sigma, 0.0],
            [rho - z, -1.0, -x],
            [y, x, -beta],
        ],
        dtype=np.float64,
    )


def kaplan_yorke_dimension(spectrum: np.ndarray | list[float]) -> float:
    """Compute Kaplan–Yorke (Lyapunov) dimension from a sorted descending spectrum."""
    lam = np.sort(np.asarray(spectrum, dtype=np.float64))[::-1]
    if lam.size == 0 or not np.all(np.isfinite(lam)):
        return float("nan")
    if lam[0] <= 0.0:
        return 0.0
    cumsum = np.cumsum(lam)
    pos_idx = np.flatnonzero(cumsum >= 0.0)
    if pos_idx.size == 0:
        return 0.0
    j = int(pos_idx[-1])
    if j == lam.size - 1:
        return float(lam.size)
    denom = abs(float(lam[j + 1]))
    if denom <= 0.0:
        return float(j + 1)
    return float((j + 1) + cumsum[j] / denom)


def variational_lyapunov_spectrum(
    state0: np.ndarray,
    *,
    rhs: Callable[[np.ndarray], np.ndarray] | None = None,
    jacobian: Callable[[np.ndarray], np.ndarray] | None = None,
    params: PendulumParameters | None = None,
    use_analytic_jacobian: bool = True,
    total_time: float = 100.0,
    transient_time: float = 5.0,
    qr_dt: float = 0.1,
    fd_eps: float = 1e-7,
    method: str = "DOP853",
    rtol: float = 1e-9,
    atol: float = 1e-11,
    max_step: float | None = None,
    convergence_window_fraction: float = 0.3,
    convergence_std_tol: float = 0.12,
    convergence_drift_tol: float = 0.2,
    cancel_event: threading.Event | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> LyapunovResult:
    """Compute the full Lyapunov spectrum via variational equations and periodic QR.

    Returns a :class:`~chaoscam.contracts.diagnostics.LyapunovResult` where:
    - ``spectrum`` is sorted in descending order ``[lambda_1 >= ... >= lambda_n]``.
    - ``exponent`` is ``lambda_1`` (or ``None`` if inconclusive/failed).
    - ``time_series_lambda`` has shape ``(M, n)`` storing the running spectrum history.
    """
    if params is None and rhs is None:
        raise ValueError("Provide either 'params' (double pendulum) or 'rhs' (generic ODE).")
    if total_time <= 0.0 or not np.isfinite(total_time):
        raise ValueError(f"total_time must be finite and positive, got {total_time}")
    if transient_time < 0.0 or not np.isfinite(transient_time):
        raise ValueError(f"transient_time must be finite and non-negative, got {transient_time}")
    if qr_dt <= 0.0 or not np.isfinite(qr_dt):
        raise ValueError(f"qr_dt must be finite and positive, got {qr_dt}")

    y = np.asarray(state0, dtype=np.float64).ravel().copy()
    n = y.size
    if n < 1 or not np.all(np.isfinite(y)):
        return LyapunovResult(
            method="variational_qr",
            exponent=None,
            spectrum=None,
            status="failed",
            notes="Invalid or non-finite initial state.",
        )

    jac_source = "custom_analytic"
    if rhs is None:
        assert params is not None
        if n != 4:
            raise ValueError(f"Double pendulum state must have length 4, got {n}")
        f_fn = lambda state: derivatives(state, params)
        if jacobian is not None:
            j_fn = lambda state: np.asarray(jacobian(state), dtype=np.float64)
            jac_source = "custom_analytic"
        elif use_analytic_jacobian:
            j_fn = lambda state: state_jacobian_analytic(state, params)
            jac_source = "lagrangian_analytic"
        else:
            j_fn = lambda state: state_jacobian_fd(state, params, eps=fd_eps)
            jac_source = "lagrangian_fd"
    else:
        f_fn = lambda state: np.asarray(rhs(state), dtype=np.float64)
        if jacobian is not None:
            j_fn = lambda state: np.asarray(jacobian(state), dtype=np.float64)
            jac_source = "custom_analytic"
        else:
            j_fn = lambda state: finite_difference_jacobian(f_fn, state, eps=fd_eps)
            jac_source = "finite_difference"

    eff_max_step = qr_dt if max_step is None else min(float(max_step), qr_dt)

    # Optional transient burn-in onto attractor (state only)
    t_curr = 0.0
    if transient_time > 0.0:
        sol_tr = solve_ivp(
            lambda _t, s: f_fn(s),
            (0.0, float(transient_time)),
            y,
            method=method,
            rtol=rtol,
            atol=atol,
            max_step=max(eff_max_step, transient_time / 20.0),
        )
        if not sol_tr.success or not np.all(np.isfinite(sol_tr.y[:, -1])):
            return LyapunovResult(
                method="variational_qr",
                exponent=None,
                spectrum=None,
                status="unstable",
                notes=f"Transient integration failed: {sol_tr.message}",
            )
        y = sol_tr.y[:, -1].copy()
        t_curr = float(transient_time)

    # Orthonormal basis for tangent space
    q = np.eye(n, dtype=np.float64)
    n_steps = max(1, int(round(total_time / qr_dt)))
    times = np.empty(n_steps, dtype=np.float64)
    running_spectrum = np.empty((n_steps, n), dtype=np.float64)
    local_rates = np.empty((n_steps, n), dtype=np.float64)
    log_sums = np.zeros(n, dtype=np.float64)
    trace_sum = 0.0

    def var_rhs(_t: float, z: np.ndarray) -> np.ndarray:
        state = z[:n]
        phi = z[n:].reshape(n, n)
        d_state = f_fn(state)
        jac = j_fn(state)
        d_phi = jac @ phi
        return np.concatenate([d_state, d_phi.ravel()])

    t_measure_start = t_curr
    completed = 0
    cancelled = False

    for k in range(n_steps):
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break

        t_next = t_curr + qr_dt
        z0 = np.concatenate([y, q.ravel()])
        sol = solve_ivp(
            var_rhs,
            (t_curr, t_next),
            z0,
            method=method,
            rtol=rtol,
            atol=atol,
            max_step=eff_max_step,
        )
        if not sol.success or not np.all(np.isfinite(sol.y[:, -1])):
            return LyapunovResult(
                method="variational_qr",
                exponent=None,
                spectrum=None,
                time_series_t=times[:completed].copy() if completed > 0 else None,
                time_series_lambda=running_spectrum[:completed].copy() if completed > 0 else None,
                status="unstable",
                notes=f"Variational integration failed at t={t_curr:.3f} s: {sol.message}",
                metadata={"completed_steps": completed, "jacobian_source": jac_source},
            )

        y = sol.y[:n, -1].copy()
        phi_end = sol.y[n:, -1].reshape(n, n)
        q_new, r_mat = np.linalg.qr(phi_end)

        # Keep positive diagonal convention on R so Q preserves orientation
        r_diag = np.diag(r_mat)
        signs = np.where(r_diag >= 0.0, 1.0, -1.0)
        q = q_new * signs[np.newaxis, :]
        r_abs = np.abs(r_diag)

        if np.any(r_abs <= 0.0) or not np.all(np.isfinite(r_abs)):
            return LyapunovResult(
                method="variational_qr",
                exponent=None,
                spectrum=None,
                time_series_t=times[:completed].copy() if completed > 0 else None,
                time_series_lambda=running_spectrum[:completed].copy() if completed > 0 else None,
                status="failed",
                notes=f"Degenerate R diagonal encountered during QR at step {k}: {r_abs}",
                metadata={"completed_steps": completed, "jacobian_source": jac_source},
            )

        step_logs = np.log(r_abs)
        log_sums += step_logs
        local_rates[k, :] = step_logs / qr_dt
        elapsed = t_next - t_measure_start
        times[k] = elapsed
        running_spectrum[k, :] = log_sums / elapsed
        trace_sum += float(np.trace(j_fn(y)))
        t_curr = t_next
        completed += 1

        if progress_callback is not None:
            progress_callback(completed, n_steps)

    times = times[:completed]
    running_spectrum = running_spectrum[:completed, :]
    local_rates = local_rates[:completed, :]

    if completed < 5:
        return LyapunovResult(
            method="variational_qr",
            exponent=None,
            spectrum=None,
            time_series_t=times,
            time_series_lambda=running_spectrum,
            status="inconclusive",
            notes="Too few QR steps completed to estimate Lyapunov spectrum.",
            metadata={"completed_steps": completed, "cancelled": cancelled, "jacobian_source": jac_source},
        )

    # Sort final spectrum descending (and reorder running_spectrum consistently for plots)
    order = np.argsort(running_spectrum[-1])[::-1]
    sorted_running = running_spectrum[:, order]
    final_spectrum = sorted_running[-1].copy()
    raw_lambda1 = float(final_spectrum[0])
    spec_sum = float(np.sum(final_spectrum))
    mean_trace = trace_sum / completed
    ky_dim = kaplan_yorke_dimension(final_spectrum)

    # Convergence check on the leading exponent (and max across exponents)
    win_n = max(5, int(round(convergence_window_fraction * completed)))
    tail = sorted_running[-win_n:, 0]
    tail_std = float(np.std(tail))
    half = max(1, win_n // 2)
    tail_drift = abs(float(np.mean(tail[-half:]) - np.mean(tail[:half])))

    n_blocks = min(20, max(4, completed // 10))
    blocks = np.array_split(local_rates[:, order[0]], n_blocks)
    block_means = np.array([float(np.mean(b)) for b in blocks if b.size > 0], dtype=np.float64)
    if block_means.size >= 2:
        se = float(np.std(block_means, ddof=1) / np.sqrt(block_means.size))
    else:
        se = tail_std
    ci = (raw_lambda1 - 1.96 * se, raw_lambda1 + 1.96 * se)

    scale_ref = max(1.0, abs(raw_lambda1))
    converged = (
        not cancelled
        and completed >= 10
        and tail_std <= convergence_std_tol * scale_ref
        and tail_drift <= convergence_drift_tol * scale_ref
    )

    if converged:
        status = "converged"
        exponent: float | None = raw_lambda1
        spectrum_out: list[float] | None = [float(v) for v in final_spectrum]
        notes = (
            f"Converged variational QR spectrum: {[round(float(v), 4) for v in final_spectrum]} 1/s "
            f"(sum={spec_sum:.4f}, mean_tr(J)={mean_trace:.4f}, D_KY={ky_dim:.3f})."
        )
    else:
        status = "inconclusive"
        exponent = None
        spectrum_out = [float(v) for v in final_spectrum]
        reason = "cancelled early" if cancelled else (
            f"insufficient steps ({completed})" if completed < 10
            else f"leading exponent tail not settled (std={tail_std:.4f}, drift={tail_drift:.4f})"
        )
        notes = (
            f"Variational QR spectrum inconclusive ({reason}); "
            f"raw spectrum={[round(float(v), 4) for v in final_spectrum]} 1/s."
        )

    return LyapunovResult(
        method="variational_qr",
        exponent=exponent,
        spectrum=spectrum_out,
        time_series_t=times,
        time_series_lambda=sorted_running,
        status=status,
        confidence_interval=ci,
        units="1/s",
        notes=notes,
        metadata={
            "raw_exponent": raw_lambda1,
            "raw_spectrum": [float(v) for v in final_spectrum],
            "spectrum_sum": spec_sum,
            "mean_jacobian_trace": mean_trace,
            "kaplan_yorke_dimension": ky_dim,
            "jacobian_source": jac_source,
            "qr_dt": float(qr_dt),
            "transient_time": float(transient_time),
            "total_time_measured": float(times[-1]),
            "completed_steps": completed,
            "cancelled": cancelled,
            "tail_std": tail_std,
            "tail_drift": tail_drift,
            "std_err": se,
            "time_series_shape": "spectrum",
        },
    )

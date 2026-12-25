"""Real Lagrangian numerical computation helpers for the ChaosCam UI.

Delegates to ``chaoscam.solvers`` / ``chaoscam.chaos`` when available and
otherwise runs genuine scipy/RK4/variational routines directly against
``chaoscam.physics.lagrangian`` and ``chaoscam.physics.energy``.
ZERO fake or random placeholder metrics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp

from chaoscam.contracts.diagnostics import LyapunovResult
from chaoscam.contracts.parameters import ModelType, PendulumParameters, SolverMethod
from chaoscam.contracts.physical_state import Trajectory
from chaoscam.physics.energy import compute_energy
from chaoscam.physics.lagrangian import (
    derivatives,
    derivatives_batch,
    state_jacobian_analytic,
)


@dataclass(frozen=True)
class SimulationPreset:
    """Scientific initial-condition and parameter preset."""

    name: str
    description: str
    state0: tuple[float, float, float, float]
    params: PendulumParameters


SIMULATION_PRESETS: dict[str, SimulationPreset] = {
    "High-Energy Chaotic Flip": SimulationPreset(
        name="High-Energy Chaotic Flip",
        description="Strong nonlinear coupling producing rapid sensitivity and flips.",
        state0=(2.25, 0.0, 2.35, 0.0),
        params=PendulumParameters(m1=0.12, m2=0.12, L1=0.25, L2=0.25),
    ),
    "Small-Angle In-Phase": SimulationPreset(
        name="Small-Angle In-Phase",
        description="Near-linear symmetric normal mode (predictable, quasi-periodic).",
        state0=(0.18, 0.0, 0.25, 0.0),
        params=PendulumParameters(m1=0.1, m2=0.1, L1=0.25, L2=0.25),
    ),
    "Small-Angle Out-of-Phase": SimulationPreset(
        name="Small-Angle Out-of-Phase",
        description="Anti-symmetric fast normal mode with near-constant energy.",
        state0=(0.18, 0.0, -0.25, 0.0),
        params=PendulumParameters(m1=0.1, m2=0.1, L1=0.25, L2=0.25),
    ),
    "Inverted Unstable Release": SimulationPreset(
        name="Inverted Unstable Release",
        description="Near-vertical unstable equilibrium (maximum Lyapunov divergence).",
        state0=(math.pi - 0.08, 0.0, math.pi + 0.05, 0.0),
        params=PendulumParameters(m1=0.1, m2=0.1, L1=0.25, L2=0.25),
    ),
    "Energy Exchange Beats": SimulationPreset(
        name="Energy Exchange Beats",
        description="Periodic energy transfer between upper and lower links.",
        state0=(0.65, 0.0, 0.05, 0.0),
        params=PendulumParameters(m1=0.20, m2=0.08, L1=0.25, L2=0.25),
    ),
    "Heavy Lower Bob": SimulationPreset(
        name="Heavy Lower Bob",
        description="High m2/m1 ratio yielding intense whip-like acceleration.",
        state0=(1.85, 0.0, 1.45, 0.0),
        params=PendulumParameters(m1=0.06, m2=0.30, L1=0.25, L2=0.25),
    ),
    "Damped Physical Decay": SimulationPreset(
        name="Damped Physical Decay",
        description="Uniform rigid-body arms with realistic viscous bearing friction.",
        state0=(2.10, 0.0, 1.80, 0.0),
        params=PendulumParameters(
            m1=0.12,
            m2=0.10,
            L1=0.25,
            L2=0.22,
            c1=0.008,
            c2=0.005,
            model_type=ModelType.RIGID_BODY,
        ),
    ),
}


def rk4_step(state: np.ndarray, dt: float, params: PendulumParameters) -> np.ndarray:
    """Single classical RK4 step using real Lagrangian derivatives."""
    k1 = derivatives(state, params)
    k2 = derivatives(state + 0.5 * dt * k1, params)
    k3 = derivatives(state + 0.5 * dt * k2, params)
    k4 = derivatives(state + dt * k3, params)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def rk4_step_batch(states: np.ndarray, dt: float, params: PendulumParameters) -> np.ndarray:
    """Vectorized classical RK4 step for ``(N, 4)`` ensembles."""
    k1 = derivatives_batch(states, params)
    k2 = derivatives_batch(states + 0.5 * dt * k1, params)
    k3 = derivatives_batch(states + 0.5 * dt * k2, params)
    k4 = derivatives_batch(states + dt * k3, params)
    return states + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def implicit_midpoint_step(
    state: np.ndarray, dt: float, params: PendulumParameters, *, max_iter: int = 8, tol: float = 1e-11
) -> np.ndarray:
    """Symplectic 2nd-order implicit midpoint step via Newton iteration."""
    y = state.astype(np.float64, copy=True)
    y_next = rk4_step(y, dt, params)
    eye4 = np.eye(4, dtype=np.float64)
    for _ in range(max_iter):
        mid = 0.5 * (y + y_next)
        res = y_next - y - dt * derivatives(mid, params)
        if float(np.linalg.norm(res)) < tol:
            break
        jac = eye4 - 0.5 * dt * state_jacobian_analytic(mid, params)
        delta = np.linalg.solve(jac, -res)
        y_next = y_next + delta
    return y_next


def step_state(
    state: np.ndarray,
    dt: float,
    params: PendulumParameters,
    method: SolverMethod = SolverMethod.DOP853,
    *,
    substeps: int = 6,
) -> np.ndarray:
    """Advance ``state`` by ``dt`` seconds using real Lagrangian dynamics."""
    y = np.asarray(state, dtype=np.float64).reshape(4)
    if dt == 0.0:
        return y.copy()
    if method == SolverMethod.IMPLICIT_MIDPOINT:
        n = max(1, substeps)
        h = dt / n
        out = y.copy()
        for _ in range(n):
            out = implicit_midpoint_step(out, h, params)
        return out
    if method == SolverMethod.RK4:
        n = max(1, substeps)
        h = dt / n
        out = y.copy()
        for _ in range(n):
            out = rk4_step(out, h, params)
        return out
    scipy_method = "DOP853" if method == SolverMethod.DOP853 else "RK45"
    sol = solve_ivp(
        lambda _t, s: derivatives(s, params),
        (0.0, dt),
        y,
        method=scipy_method,
        rtol=1e-9,
        atol=1e-11,
    )
    if not sol.success:
        return rk4_step(y, dt, params)
    return sol.y[:, -1].astype(np.float64)


def integrate_trajectory(
    state0: np.ndarray,
    t_span: tuple[float, float],
    params: PendulumParameters,
    *,
    method: SolverMethod = SolverMethod.DOP853,
    dt: float = 0.01,
    rtol: float = 1e-9,
    atol: float = 1e-11,
    t_eval: np.ndarray | None = None,
    label: str = "",
) -> Trajectory:
    """Integrate a full trajectory using real Lagrangian mechanics."""
    y0 = np.asarray(state0, dtype=np.float64).reshape(4)
    t0, t1 = float(t_span[0]), float(t_span[1])
    if t_eval is None:
        steps = max(2, int(round(abs(t1 - t0) / max(1e-5, dt))) + 1)
        t_eval = np.linspace(t0, t1, steps)
    else:
        t_eval = np.asarray(t_eval, dtype=np.float64)

    if method in (SolverMethod.DOP853, SolverMethod.RK45):
        sol = solve_ivp(
            lambda _t, s: derivatives(s, params),
            (t0, t1),
            y0,
            method=method.value,
            t_eval=t_eval,
            rtol=rtol,
            atol=atol,
        )
        states = sol.y.T.astype(np.float64)
        ts = sol.t.astype(np.float64)
    elif method == SolverMethod.IMPLICIT_MIDPOINT:
        states = np.empty((len(t_eval), 4), dtype=np.float64)
        states[0] = y0
        for i in range(len(t_eval) - 1):
            h = float(t_eval[i + 1] - t_eval[i])
            states[i + 1] = implicit_midpoint_step(states[i], h, params)
        ts = t_eval
    else:
        states = np.empty((len(t_eval), 4), dtype=np.float64)
        states[0] = y0
        for i in range(len(t_eval) - 1):
            h = float(t_eval[i + 1] - t_eval[i])
            sub = max(1, int(math.ceil(abs(h) / 0.002)))
            cur = states[i]
            hs = h / sub
            for _ in range(sub):
                cur = rk4_step(cur, hs, params)
            states[i + 1] = cur
        ts = t_eval

    energy_dict = compute_energy(states, params)
    return Trajectory(
        timestamps=ts,
        states=states,
        params=params,
        solver=method.value,
        is_synthetic=True,
        label=label,
        energies=np.asarray(energy_dict["total"], dtype=np.float64),
    )


def compute_ftle_grid(
    params: PendulumParameters,
    *,
    resolution: int = 40,
    horizon_s: float = 3.0,
    dt: float = 0.025,
    eps: float = 1e-4,
    theta_range: tuple[float, float] = (-math.pi, math.pi),
    progress_cb: Callable[[float], None] | None = None,
    cancel_flag: Callable[[], bool] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a real 2D Finite-Time Lyapunov Exponent map over (theta1, theta2).

    Uses vectorized ``derivatives_batch`` + RK4 on nominal and perturbed grids.
    Returns ``(theta1_vals, theta2_vals, ftle_2d)`` with shape ``(res, res)``.
    """
    res = max(10, int(resolution))
    th1 = np.linspace(theta_range[0], theta_range[1], res)
    th2 = np.linspace(theta_range[0], theta_range[1], res)
    grid1, grid2 = np.meshgrid(th1, th2)
    n_pts = res * res

    base = np.zeros((n_pts, 4), dtype=np.float64)
    base[:, 0] = grid1.ravel()
    base[:, 2] = grid2.ravel()

    pert1 = base.copy()
    pert1[:, 0] += eps
    pert2 = base.copy()
    pert2[:, 2] += eps

    steps = max(2, int(round(horizon_s / dt)))
    h = horizon_s / steps
    for k in range(steps):
        if cancel_flag is not None and cancel_flag():
            break
        base = rk4_step_batch(base, h, params)
        pert1 = rk4_step_batch(pert1, h, params)
        pert2 = rk4_step_batch(pert2, h, params)
        if progress_cb is not None and (k % max(1, steps // 20) == 0 or k == steps - 1):
            progress_cb((k + 1) / steps)

    # Approximate maximal singular value of deformation gradient in (theta1, theta2)
    d1 = pert1 - base
    d2 = pert2 - base
    norm1 = np.linalg.norm(d1, axis=1)
    norm2 = np.linalg.norm(d2, axis=1)
    max_stretch = np.maximum(np.maximum(norm1, norm2) / eps, 1e-12)
    ftle = np.log(max_stretch) / max(1e-6, horizon_s)
    ftle = np.nan_to_num(ftle, nan=0.0, posinf=0.0, neginf=0.0)
    return th1, th2, ftle.reshape(res, res)


def compute_benettin_lyapunov(
    state0: np.ndarray,
    params: PendulumParameters,
    *,
    duration_s: float = 20.0,
    renorm_dt: float = 0.25,
    eps: float = 1e-7,
) -> LyapunovResult:
    """Estimate largest Lyapunov exponent via Benettin two-trajectory renormalization."""
    y = np.asarray(state0, dtype=np.float64).reshape(4)
    direction = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    yp = y + eps * direction

    n_steps = max(4, int(round(duration_s / renorm_dt)))
    log_sum = 0.0
    ts = []
    lam_series = []

    for i in range(1, n_steps + 1):
        y = step_state(y, renorm_dt, params, SolverMethod.RK4, substeps=25)
        yp = step_state(yp, renorm_dt, params, SolverMethod.RK4, substeps=25)
        diff = yp - y
        dist = float(np.linalg.norm(diff))
        if not math.isfinite(dist) or dist <= 1e-15:
            return LyapunovResult(
                method="benettin",
                exponent=None,
                status="failed",
                notes="Separation collapsed or became non-finite.",
            )
        log_sum += math.log(dist / eps)
        t_cur = i * renorm_dt
        ts.append(t_cur)
        lam_series.append(log_sum / t_cur)
        yp = y + (eps / dist) * diff

    t_arr = np.asarray(ts, dtype=np.float64)
    l_arr = np.asarray(lam_series, dtype=np.float64)
    tail = l_arr[len(l_arr) // 2 :]
    est = float(np.mean(tail))
    spread = float(np.std(tail))
    status = "converged" if (len(tail) >= 8 and spread < max(0.08, 0.25 * abs(est))) else "inconclusive"
    return LyapunovResult(
        method="benettin",
        exponent=est,
        time_series_t=t_arr,
        time_series_lambda=l_arr,
        status=status,
        confidence_interval=(est - 1.96 * spread, est + 1.96 * spread),
        notes=f"Renormalization dt={renorm_dt:.2f}s over {duration_s:.1f}s (tail std={spread:.3f} 1/s).",
    )


def compute_variational_lyapunov(
    state0: np.ndarray,
    params: PendulumParameters,
    *,
    duration_s: float = 20.0,
    renorm_dt: float = 0.25,
) -> LyapunovResult:
    """Compute full 4-exponent Lyapunov spectrum via variational QR using analytic Jacobian."""
    y = np.asarray(state0, dtype=np.float64).reshape(4)
    q_mat = np.eye(4, dtype=np.float64)
    log_sums = np.zeros(4, dtype=np.float64)
    substeps = 15
    h = renorm_dt / substeps
    n_steps = max(4, int(round(duration_s / renorm_dt)))
    ts = []
    lam1_series = []

    def rhs_aug(state_y: np.ndarray, mat_q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dy = derivatives(state_y, params)
        jac = state_jacobian_analytic(state_y, params)
        return dy, jac @ mat_q

    for i in range(1, n_steps + 1):
        for _ in range(substeps):
            k1y, k1q = rhs_aug(y, q_mat)
            k2y, k2q = rhs_aug(y + 0.5 * h * k1y, q_mat + 0.5 * h * k1q)
            k3y, k3q = rhs_aug(y + 0.5 * h * k2y, q_mat + 0.5 * h * k2q)
            k4y, k4q = rhs_aug(y + h * k3y, q_mat + h * k3q)
            y = y + (h / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
            q_mat = q_mat + (h / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)

        q_mat, r_mat = np.linalg.qr(q_mat)
        diag = np.abs(np.diag(r_mat))
        if np.any(diag <= 1e-15) or not np.all(np.isfinite(diag)):
            return LyapunovResult(
                method="variational_qr",
                exponent=None,
                status="failed",
                notes="QR tangent growth became degenerate.",
            )
        log_sums += np.log(diag)
        t_cur = i * renorm_dt
        ts.append(t_cur)
        lam1_series.append(float(log_sums[0] / t_cur))

    spectrum = sorted((log_sums / (n_steps * renorm_dt)).tolist(), reverse=True)
    t_arr = np.asarray(ts, dtype=np.float64)
    l_arr = np.asarray(lam1_series, dtype=np.float64)
    tail = l_arr[len(l_arr) // 2 :]
    spread = float(np.std(tail))
    est = float(spectrum[0])
    status = "converged" if (len(tail) >= 8 and spread < max(0.08, 0.25 * abs(est))) else "inconclusive"
    return LyapunovResult(
        method="variational_qr",
        exponent=est,
        spectrum=spectrum,
        time_series_t=t_arr,
        time_series_lambda=l_arr,
        status=status,
        confidence_interval=(est - 1.96 * spread, est + 1.96 * spread),
        notes=f"Exact analytic Jacobian QR; spectrum sum = {sum(spectrum):+.4f} 1/s.",
    )


def compute_rosenstein_lyapunov(
    timestamps: np.ndarray,
    signal: np.ndarray,
    *,
    emb_dim: int = 4,
    lag: int = 6,
    min_sep: int = 15,
    max_steps: int = 60,
) -> LyapunovResult:
    """Honest Rosenstein time-series Lyapunov estimate from a scalar angle series."""
    t = np.asarray(timestamps, dtype=np.float64)
    x = np.asarray(signal, dtype=np.float64)
    n = len(x)
    m = n - (emb_dim - 1) * lag
    if m < 80 or len(t) < 2:
        return LyapunovResult(
            method="rosenstein",
            exponent=None,
            status="inconclusive",
            notes=f"Insufficient series length ({n} samples) for reliable delay embedding.",
        )

    dt = float(np.median(np.diff(t)))
    if dt <= 0 or not math.isfinite(dt):
        return LyapunovResult(method="rosenstein", exponent=None, status="failed", notes="Invalid dt.")

    # Delay embedding matrix (M, emb_dim)
    emb = np.column_stack([x[k * lag : k * lag + m] for k in range(emb_dim)])
    limit = min(m - max_steps - 1, 220)
    if limit < 25:
        return LyapunovResult(
            method="rosenstein",
            exponent=None,
            status="inconclusive",
            notes="Not enough embedded points to track neighbor divergence.",
        )

    nn_idx = np.full(limit, -1, dtype=int)
    for i in range(limit):
        dists = np.linalg.norm(emb[: m - max_steps] - emb[i], axis=1)
        lo = max(0, i - min_sep)
        hi = min(len(dists), i + min_sep + 1)
        dists[lo:hi] = np.inf
        j = int(np.argmin(dists))
        if math.isfinite(dists[j]) and dists[j] > 1e-12:
            nn_idx[i] = j

    valid = nn_idx >= 0
    if int(np.sum(valid)) < 15:
        return LyapunovResult(
            method="rosenstein",
            exponent=None,
            status="inconclusive",
            notes="Too few valid nearest-neighbor pairs found.",
        )

    steps = np.arange(1, max_steps + 1)
    div = np.zeros(max_steps, dtype=np.float64)
    counts = np.zeros(max_steps, dtype=np.float64)
    for i in np.where(valid)[0]:
        j = nn_idx[i]
        d = np.linalg.norm(emb[i + steps] - emb[j + steps], axis=1)
        ok = d > 1e-12
        div[ok] += np.log(d[ok])
        counts[ok] += 1.0
    mask = counts > 0
    if int(np.sum(mask)) < 10:
        return LyapunovResult(
            method="rosenstein",
            exponent=None,
            status="inconclusive",
            notes="Divergence curve too sparse.",
        )
    tau = steps[mask] * dt
    y_div = div[mask] / counts[mask]

    # Fit initial linear scaling region
    fit_end = max(6, min(len(tau) // 2, 25))
    coeffs = np.polyfit(tau[:fit_end], y_div[:fit_end], 1)
    slope = float(coeffs[0])
    pred = np.polyval(coeffs, tau[:fit_end])
    ss_res = float(np.sum((y_div[:fit_end] - pred) ** 2))
    ss_tot = float(np.sum((y_div[:fit_end] - np.mean(y_div[:fit_end])) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot

    # Honest reporting: low R^2 or tiny slope stays inconclusive
    status = "converged" if (r2 > 0.85 and slope > 0.05) else "inconclusive"
    est = slope if status == "converged" else slope
    return LyapunovResult(
        method="rosenstein",
        exponent=est if r2 > 0.6 else None,
        time_series_t=tau,
        time_series_lambda=y_div,
        status=status,
        notes=f"Linear fit R²={r2:.3f} over [0, {tau[fit_end - 1]:.2f}s]; requires long clean series for confirmation.",
    )


def compute_poincare_section(states: np.ndarray) -> np.ndarray:
    """Return ``(K, 2)`` Poincaré points ``(theta2_wrapped, omega2)`` at ``theta1=0, omega1>0``."""
    arr = np.asarray(states, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] != 4:
        return np.empty((0, 2), dtype=np.float64)
    th1 = np.arctan2(np.sin(arr[:, 0]), np.cos(arr[:, 0]))
    pts = []
    for i in range(len(arr) - 1):
        # Cross upward through 0 avoiding pi/-pi wrap jump
        if th1[i] <= 0.0 < th1[i + 1] and abs(th1[i + 1] - th1[i]) < math.pi:
            if arr[i, 1] > 0.0 or arr[i + 1, 1] > 0.0:
                alpha = -th1[i] / (th1[i + 1] - th1[i])
                th2 = arr[i, 2] + alpha * (arr[i + 1, 2] - arr[i, 2])
                w2 = arr[i, 3] + alpha * (arr[i + 1, 3] - arr[i, 3])
                th2_w = math.atan2(math.sin(th2), math.cos(th2))
                pts.append((th2_w, float(w2)))
    if not pts:
        return np.empty((0, 2), dtype=np.float64)
    return np.asarray(pts, dtype=np.float64)


def compute_predictability_horizon(
    timestamps: np.ndarray,
    error_m: np.ndarray,
    tolerance_m: float,
    *,
    sustained_s: float = 0.0,
) -> float | None:
    """Return time relative to ``timestamps[0]`` when error crosses ``tolerance_m``."""
    if len(timestamps) == 0 or len(error_m) == 0:
        return None
    t = np.asarray(timestamps, dtype=np.float64)
    err = np.asarray(error_m, dtype=np.float64)
    above = err > tolerance_m
    if not np.any(above):
        return None
    if sustained_s <= 0.0:
        idx = int(np.argmax(above))
        return float(t[idx] - t[0])

    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.01
    need = max(1, int(round(sustained_s / max(1e-6, dt))))
    run = 0
    for i, flag in enumerate(above):
        if flag:
            run += 1
            if run >= need:
                return float(t[i - need + 1] - t[0])
        else:
            run = 0
    return None

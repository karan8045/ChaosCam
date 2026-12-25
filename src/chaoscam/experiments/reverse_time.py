"""Experiment J: 'The Arrow of Time' (time-reversal and irreversibility tests).

Integrates forward for duration ``T``, reverses angular velocities
``[theta1, -omega1, theta2, -omega2]`` (with an optional perturbation), integrates
forward for the same duration ``T``, re-flips the returned velocities, and computes
exact position, wrapped-angle, velocity, full 4D state, and energy return errors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from chaoscam.contracts.parameters import PendulumParameters, SolverConfig, SolverMethod
from chaoscam.contracts.physical_state import Trajectory, wrap_angle

IntegrateFn = Callable[
    [np.ndarray, tuple[float, float], PendulumParameters, SolverConfig, np.ndarray | None],
    Trajectory,
]


@dataclass
class ReverseTimeCaseResult:
    """Result metrics and trajectories for one Arrow-of-Time reversal trial."""

    name: str
    params: PendulumParameters
    duration_s: float
    initial_state: np.ndarray
    midpoint_state: np.ndarray
    reversed_start_state: np.ndarray
    returned_state: np.ndarray
    returned_reflip_state: np.ndarray
    forward_trajectory: Trajectory
    return_trajectory: Trajectory
    angle_return_error_rad: float
    velocity_return_error_rads: float
    full_state_return_error: float
    position_return_error_m: float
    energy_initial_j: float | None
    energy_midpoint_j: float | None
    energy_returned_j: float | None
    energy_drift_j: float | None
    is_reversible: bool
    perturbation_applied: np.ndarray
    notes: str = ""


@dataclass
class ReverseTimeComparison:
    """Side-by-side comparison of conservative, damped, and perturbed reversals."""

    conservative: ReverseTimeCaseResult
    damped: ReverseTimeCaseResult
    perturbed: ReverseTimeCaseResult
    summary: str


def _default_integrate_fn() -> IntegrateFn:
    """Lazily import ``chaoscam.solvers.adaptive.solve_trajectory``."""
    from chaoscam.solvers.adaptive import solve_trajectory

    def _wrapper(
        state0: np.ndarray,
        t_span: tuple[float, float],
        params: PendulumParameters,
        config: SolverConfig,
        t_eval: np.ndarray | None,
    ) -> Trajectory:
        return solve_trajectory(state0, t_span, params, config=config, t_eval=t_eval)

    return _wrapper


def _try_compute_total_energy(state: np.ndarray, params: PendulumParameters) -> float | None:
    """Compute total energy if ``chaoscam.physics.energy`` is available."""
    try:
        from chaoscam.physics.energy import compute_energy
    except ImportError:
        return None
    res = compute_energy(state, params)
    if isinstance(res, dict) and "total" in res:
        return float(np.asarray(res["total"]).reshape(-1)[0])
    return None


def _tip_xy(state: np.ndarray, params: PendulumParameters) -> tuple[float, float]:
    th1, _, th2, _ = (float(v) for v in state)
    x2 = params.L1 * math.sin(th1) + params.L2 * math.sin(th2)
    y2 = -params.L1 * math.cos(th1) - params.L2 * math.cos(th2)
    return x2, y2


def run_reverse_time_experiment(
    state0: np.ndarray | tuple[float, float, float, float],
    duration_s: float,
    params: PendulumParameters,
    *,
    solver_config: SolverConfig | None = None,
    perturbation: np.ndarray | tuple[float, float, float, float] | None = None,
    num_eval_points: int | None = None,
    reversibility_tol: float = 1e-3,
    integrate_fn: IntegrateFn | None = None,
    label: str = "reverse_time",
) -> ReverseTimeCaseResult:
    """Run a single forward -> velocity-reversal -> return integration experiment.

    Parameters
    ----------
    state0:
        Initial state ``[theta1, omega1, theta2, omega2]``.
    duration_s:
        Duration ``T > 0`` (seconds) of each integration leg.
    params:
        Physical pendulum parameters (conservative or dissipative).
    solver_config:
        Optional solver config; defaults to high-precision ``DOP853`` (``rtol=1e-10, atol=1e-12``).
    perturbation:
        Optional 4-vector perturbation added to the velocity-reversed midpoint state.
    reversibility_tol:
        Full-state return error threshold below which ``is_reversible`` is True.
    integrate_fn:
        Optional custom integrator callable ``(state0, t_span, params, config, t_eval) -> Trajectory``.
        When omitted, lazily imports ``chaoscam.solvers.adaptive.solve_trajectory``.
    """
    if not math.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError(f"duration_s must be finite and positive, got {duration_s}")

    s0 = np.asarray(state0, dtype=np.float64).reshape(4)
    if not np.all(np.isfinite(s0)):
        raise ValueError("state0 must contain finite values.")

    if perturbation is None:
        delta = np.zeros(4, dtype=np.float64)
    else:
        delta = np.asarray(perturbation, dtype=np.float64).reshape(4)
        if not np.all(np.isfinite(delta)):
            raise ValueError("perturbation must contain finite values.")

    cfg = solver_config or SolverConfig(
        method=SolverMethod.DOP853,
        rtol=1e-10,
        atol=1e-12,
        dt=0.002,
        max_step=0.01,
    )
    solver = integrate_fn if integrate_fn is not None else _default_integrate_fn()

    n_pts = num_eval_points if num_eval_points is not None else max(50, int(round(duration_s * 120)) + 1)
    t_eval_fwd = np.linspace(0.0, float(duration_s), n_pts)
    t_eval_ret = np.linspace(0.0, float(duration_s), n_pts)

    # Leg 1: Forward integration from t=0 to t=T
    fwd_traj = solver(s0.copy(), (0.0, float(duration_s)), params, cfg, t_eval_fwd)
    midpoint = np.asarray(fwd_traj.states[-1], dtype=np.float64).copy()

    # Involution R(theta, omega) = (theta, -omega), plus optional perturbation.
    rev_start = np.array([midpoint[0], -midpoint[1], midpoint[2], -midpoint[3]], dtype=np.float64) + delta

    # Leg 2: Forward integration for the exact same duration T.
    ret_traj = solver(rev_start.copy(), (0.0, float(duration_s)), params, cfg, t_eval_ret)
    returned = np.asarray(ret_traj.states[-1], dtype=np.float64).copy()

    # Re-flip returned velocities so returned_reflip can be compared directly with s0.
    returned_reflip = np.array([returned[0], -returned[1], returned[2], -returned[3]], dtype=np.float64)

    d_th1 = float(wrap_angle(returned_reflip[0] - s0[0]))
    d_th2 = float(wrap_angle(returned_reflip[2] - s0[2]))
    d_w1 = float(returned_reflip[1] - s0[1])
    d_w2 = float(returned_reflip[3] - s0[3])

    angle_err = math.hypot(d_th1, d_th2)
    vel_err = math.hypot(d_w1, d_w2)
    full_err = math.sqrt(d_th1**2 + d_w1**2 + d_th2**2 + d_w2**2)

    x0, y0 = _tip_xy(s0, params)
    xr, yr = _tip_xy(returned_reflip, params)
    pos_err = math.hypot(xr - x0, yr - y0)

    e_init = _try_compute_total_energy(s0, params)
    e_mid = _try_compute_total_energy(midpoint, params)
    e_ret = _try_compute_total_energy(returned_reflip, params)
    e_drift = None if (e_init is None or e_ret is None) else (e_ret - e_init)

    is_rev = bool(full_err <= reversibility_tol)
    if not params.is_conservative:
        note = "Non-conservative damping breaks time-reversal symmetry (energy monotonically lost)."
    elif float(np.linalg.norm(delta)) > 0.0:
        note = "Perturbation at turnaround amplified during return leg (dynamical irreversibility)."
    elif is_rev:
        note = "Conservative deterministic system returned within tolerance under velocity reversal."
    else:
        note = (
            "Conservative unperturbed run exceeded tolerance; consider tighter solver tolerances "
            "or a shorter reversal horizon T."
        )

    return ReverseTimeCaseResult(
        name=label,
        params=params,
        duration_s=float(duration_s),
        initial_state=s0,
        midpoint_state=midpoint,
        reversed_start_state=rev_start,
        returned_state=returned,
        returned_reflip_state=returned_reflip,
        forward_trajectory=fwd_traj,
        return_trajectory=ret_traj,
        angle_return_error_rad=angle_err,
        velocity_return_error_rads=vel_err,
        full_state_return_error=full_err,
        position_return_error_m=pos_err,
        energy_initial_j=e_init,
        energy_midpoint_j=e_mid,
        energy_returned_j=e_ret,
        energy_drift_j=e_drift,
        is_reversible=is_rev,
        perturbation_applied=delta,
        notes=note,
    )


def compare_arrow_of_time(
    state0: np.ndarray | tuple[float, float, float, float] = (2.1, 0.0, 1.6, 0.0),
    duration_s: float = 4.0,
    base_params: PendulumParameters | None = None,
    *,
    damping_c1: float = 0.02,
    damping_c2: float = 0.01,
    perturbation_rad: float = 1e-4,
    solver_config: SolverConfig | None = None,
    reversibility_tol: float = 1e-3,
    integrate_fn: IntegrateFn | None = None,
) -> ReverseTimeComparison:
    """Compare conservative, damped, and perturbed Arrow-of-Time reversal experiments."""
    base = base_params or PendulumParameters(m1=0.1, m2=0.1, L1=0.25, L2=0.25, g=9.80665)

    conservative_params = PendulumParameters(
        m1=base.m1,
        m2=base.m2,
        L1=base.L1,
        L2=base.L2,
        g=base.g,
        c1=0.0,
        c2=0.0,
        coulomb1=0.0,
        coulomb2=0.0,
        coulomb_eps=base.coulomb_eps,
        drag_coeff=0.0,
        model_type=base.model_type,
        r1=base.r1,
        r2=base.r2,
        I1=base.I1,
        I2=base.I2,
    )
    damped_params = PendulumParameters(
        m1=base.m1,
        m2=base.m2,
        L1=base.L1,
        L2=base.L2,
        g=base.g,
        c1=float(damping_c1),
        c2=float(damping_c2),
        coulomb1=base.coulomb1,
        coulomb2=base.coulomb2,
        coulomb_eps=base.coulomb_eps,
        drag_coeff=base.drag_coeff,
        model_type=base.model_type,
        r1=base.r1,
        r2=base.r2,
        I1=base.I1,
        I2=base.I2,
    )

    res_cons = run_reverse_time_experiment(
        state0,
        duration_s,
        conservative_params,
        solver_config=solver_config,
        perturbation=None,
        reversibility_tol=reversibility_tol,
        integrate_fn=integrate_fn,
        label="conservative",
    )
    res_damp = run_reverse_time_experiment(
        state0,
        duration_s,
        damped_params,
        solver_config=solver_config,
        perturbation=None,
        reversibility_tol=reversibility_tol,
        integrate_fn=integrate_fn,
        label="damped",
    )
    res_pert = run_reverse_time_experiment(
        state0,
        duration_s,
        conservative_params,
        solver_config=solver_config,
        perturbation=(float(perturbation_rad), 0.0, 0.0, 0.0),
        reversibility_tol=reversibility_tol,
        integrate_fn=integrate_fn,
        label="perturbed",
    )

    summary = (
        f"Arrow of Time (T={duration_s:.2f} s): "
        f"conservative state err={res_cons.full_state_return_error:.3e} "
        f"(pos={res_cons.position_return_error_m:.3e} m), "
        f"damped state err={res_damp.full_state_return_error:.3e} "
        f"(pos={res_damp.position_return_error_m:.3e} m), "
        f"perturbed (δθ={perturbation_rad:.1e} rad) state err={res_pert.full_state_return_error:.3e} "
        f"(pos={res_pert.position_return_error_m:.3e} m)."
    )

    return ReverseTimeComparison(
        conservative=res_cons,
        damped=res_damp,
        perturbed=res_pert,
        summary=summary,
    )

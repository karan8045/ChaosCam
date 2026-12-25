"""Step-size convergence analysis and cross-solver agreement verification."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from chaoscam.contracts.parameters import PendulumParameters, SolverConfig, SolverMethod
from chaoscam.contracts.physical_state import PhysicalState
from chaoscam.physics.energy import compute_energy
from chaoscam.physics.inertia import get_inertial_constants
from chaoscam.solvers.adaptive import solve_reference_trajectory, solve_trajectory

ErrorMetric = Literal["final_l2", "final_inf", "trajectory_rmse"]

EXPECTED_ORDERS: dict[SolverMethod, float] = {
    SolverMethod.RK4: 4.0,
    SolverMethod.IMPLICIT_MIDPOINT: 2.0,
    SolverMethod.RK45: 4.0,
    SolverMethod.DOP853: 8.0,
}


@dataclass
class ConvergenceStudyResult:
    """Results from a fixed-step convergence order study."""

    method: str
    step_sizes: np.ndarray
    errors: np.ndarray
    error_metric: str
    observed_orders: np.ndarray
    estimated_order: float
    expected_order: float
    energy_drifts: np.ndarray
    reference_method: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SolverComparisonEntry:
    """Agreement and cost metrics for one solver compared against a reference."""

    method: str
    max_state_diff: float
    rmse_state_diff: float
    final_state_diff: float
    max_angle_diff: float
    max_energy_drift: float
    relative_energy_drift: float
    wall_time_s: float
    nfev: int


@dataclass
class CrossSolverReport:
    """Summary comparing multiple ODE solvers over an identical problem."""

    reference_method: str
    t_span: tuple[float, float]
    entries: list[SolverComparisonEntry]
    max_pairwise_diff: float
    all_within_tolerance: bool
    tolerance: float
    metadata: dict[str, Any] = field(default_factory=dict)


def _compute_error(states: np.ndarray, ref_states: np.ndarray, metric: ErrorMetric) -> float:
    diff = states - ref_states
    if metric == "final_l2":
        return float(np.linalg.norm(diff[-1]))
    if metric == "final_inf":
        return float(np.max(np.abs(diff[-1])))
    if metric == "trajectory_rmse":
        return float(np.sqrt(np.mean(diff * diff)))
    raise ValueError(f"Unknown error_metric: {metric!r}")


def analyze_step_convergence(
    state0: PhysicalState | np.ndarray,
    t_span: tuple[float, float],
    params: PendulumParameters,
    method: SolverMethod = SolverMethod.RK4,
    step_sizes: Sequence[float] | None = None,
    *,
    reference_config: SolverConfig | None = None,
    error_metric: ErrorMetric = "final_l2",
) -> ConvergenceStudyResult:
    """Measure empirical convergence order by refining fixed step size ``dt``.

    Compares fixed-step solutions (typically ``RK4`` for expected 4th order or
    ``IMPLICIT_MIDPOINT`` for expected 2nd order) against a tight ``DOP853``
    reference trajectory evaluated at ``t_span`` endpoints.
    """
    params.validate()
    if error_metric not in ("final_l2", "final_inf", "trajectory_rmse"):
        raise ValueError(
            f"error_metric must be 'final_l2', 'final_inf', or 'trajectory_rmse', got {error_metric!r}"
        )

    if step_sizes is None:
        if method == SolverMethod.RK4:
            dt_list = [0.04, 0.02, 0.01, 0.005]
        elif method == SolverMethod.IMPLICIT_MIDPOINT:
            dt_list = [0.02, 0.01, 0.005, 0.0025]
        else:
            dt_list = [0.02, 0.01, 0.005]
    else:
        dt_list = [float(h) for h in step_sizes]

    if len(dt_list) < 2:
        raise ValueError("At least two step sizes are required to estimate convergence order")
    if any(not math.isfinite(h) or h <= 0.0 for h in dt_list):
        raise ValueError(f"All step sizes must be finite and positive, got {dt_list}")

    # Sort descending (coarse -> fine) for clean pairwise order calculation
    dt_arr = np.array(sorted(dt_list, reverse=True), dtype=np.float64)
    t0, tf = float(t_span[0]), float(t_span[1])

    # Common evaluation grid for trajectory_rmse; endpoints suffice for final-state metrics
    if error_metric == "trajectory_rmse":
        n_eval = max(21, int(round(abs(tf - t0) / float(dt_arr[0]))) + 1)
        t_eval = np.linspace(t0, tf, n_eval, dtype=np.float64)
    else:
        t_eval = np.array([t0, tf], dtype=np.float64)

    if reference_config is None:
        ref_traj = solve_reference_trajectory(
            state0,
            (t0, tf),
            params,
            t_eval=t_eval,
            rtol=1e-13,
            atol=1e-15,
            max_step=min(0.002, float(np.min(dt_arr)) * 0.5),
        )
    else:
        ref_traj = solve_trajectory(state0, (t0, tf), params, config=reference_config, t_eval=t_eval)

    errors = np.empty(dt_arr.size, dtype=np.float64)
    drifts = np.empty(dt_arr.size, dtype=np.float64)

    for idx, h in enumerate(dt_arr):
        cfg = SolverConfig(
            method=method,
            rtol=1e-12,
            atol=1e-14,
            dt=float(h),
            max_step=float(h),
        )
        traj = solve_trajectory(
            state0,
            (t0, tf),
            params,
            config=cfg,
            t_eval=t_eval,
            compute_energies=True,
        )
        errors[idx] = _compute_error(traj.states, ref_traj.states, error_metric)
        drifts[idx] = float(traj.metadata.get("energy_max_drift", 0.0))

    # Avoid log(0) if numerical error hits exact floating-point zero
    safe_err = np.maximum(errors, 1e-16)
    log_h = np.log(dt_arr)
    log_e = np.log(safe_err)
    observed_orders = np.diff(log_e) / np.diff(log_h)

    # Linear fit slope over points well above roundoff floor when available
    mask = errors > 1e-13
    if int(np.sum(mask)) >= 2:
        estimated_order = float(np.polyfit(log_h[mask], log_e[mask], 1)[0])
    else:
        estimated_order = float(np.polyfit(log_h, log_e, 1)[0])

    return ConvergenceStudyResult(
        method=method.value,
        step_sizes=dt_arr,
        errors=errors,
        error_metric=error_metric,
        observed_orders=observed_orders,
        estimated_order=estimated_order,
        expected_order=EXPECTED_ORDERS.get(method, 0.0),
        energy_drifts=drifts,
        reference_method=ref_traj.solver,
        metadata={
            "t_span": (t0, tf),
            "n_eval": int(t_eval.size),
        },
    )


def compare_solvers(
    state0: PhysicalState | np.ndarray,
    t_span: tuple[float, float],
    params: PendulumParameters,
    *,
    methods: Sequence[SolverMethod] | None = None,
    configs: dict[SolverMethod, SolverConfig] | None = None,
    reference_config: SolverConfig | None = None,
    t_eval: np.ndarray | None = None,
    tolerance: float = 1e-4,
) -> CrossSolverReport:
    """Compare RK4, RK45, DOP853, and IMPLICIT_MIDPOINT against a reference trajectory."""
    params.validate()
    t0, tf = float(t_span[0]), float(t_span[1])
    solver_list = (
        list(methods)
        if methods is not None
        else [
            SolverMethod.RK4,
            SolverMethod.RK45,
            SolverMethod.DOP853,
            SolverMethod.IMPLICIT_MIDPOINT,
        ]
    )
    if not solver_list:
        raise ValueError("methods must be non-empty")

    if t_eval is None:
        n_eval = max(21, int(round(abs(tf - t0) / 0.01)) + 1)
        eval_grid = np.linspace(t0, tf, n_eval, dtype=np.float64)
    else:
        eval_grid = np.asarray(t_eval, dtype=np.float64)

    if reference_config is None:
        ref_traj = solve_reference_trajectory(
            state0,
            (t0, tf),
            params,
            t_eval=eval_grid,
            rtol=1e-12,
            atol=1e-14,
            max_step=0.005,
        )
    else:
        ref_traj = solve_trajectory(state0, (t0, tf), params, config=reference_config, t_eval=eval_grid)

    c = get_inertial_constants(params)
    default_configs: dict[SolverMethod, SolverConfig] = {
        SolverMethod.RK4: SolverConfig(method=SolverMethod.RK4, dt=0.001, max_step=0.001),
        SolverMethod.RK45: SolverConfig(method=SolverMethod.RK45, rtol=1e-9, atol=1e-11, max_step=0.01),
        SolverMethod.DOP853: SolverConfig(method=SolverMethod.DOP853, rtol=1e-10, atol=1e-12, max_step=0.01),
        SolverMethod.IMPLICIT_MIDPOINT: SolverConfig(
            method=SolverMethod.IMPLICIT_MIDPOINT, dt=0.002, max_step=0.002, atol=1e-12
        ),
    }
    if configs:
        default_configs.update(configs)

    trajectories: list[np.ndarray] = []
    entries: list[SolverComparisonEntry] = []

    for method in solver_list:
        cfg = default_configs[method]
        traj = solve_trajectory(
            state0,
            (t0, tf),
            params,
            config=cfg,
            t_eval=eval_grid,
            compute_energies=True,
        )
        trajectories.append(traj.states)

        diff = traj.states - ref_traj.states
        angle_diff = diff[:, [0, 2]]
        e_total = np.asarray(compute_energy(traj.states, params)["total"], dtype=np.float64)
        e0 = float(e_total[0])
        max_e_drift = float(np.max(np.abs(e_total - e0)))
        ref_scale = max(abs(e0), c.G1 + c.G2, 1e-12)

        entries.append(
            SolverComparisonEntry(
                method=method.value,
                max_state_diff=float(np.max(np.abs(diff))),
                rmse_state_diff=float(np.sqrt(np.mean(diff * diff))),
                final_state_diff=float(np.linalg.norm(diff[-1])),
                max_angle_diff=float(np.max(np.abs(angle_diff))),
                max_energy_drift=max_e_drift,
                relative_energy_drift=max_e_drift / ref_scale,
                wall_time_s=float(traj.metadata.get("wall_time_s", 0.0)),
                nfev=int(traj.metadata.get("nfev", 0)),
            )
        )

    max_pairwise_diff = 0.0
    for i in range(len(trajectories)):
        for j in range(i + 1, len(trajectories)):
            d = float(np.max(np.abs(trajectories[i] - trajectories[j])))
            if d > max_pairwise_diff:
                max_pairwise_diff = d

    all_within_tol = all(entry.max_state_diff <= tolerance for entry in entries)
    return CrossSolverReport(
        reference_method=ref_traj.solver,
        t_span=(t0, tf),
        entries=entries,
        max_pairwise_diff=max_pairwise_diff,
        all_within_tolerance=all_within_tol,
        tolerance=tolerance,
        metadata={"n_eval": int(eval_grid.size)},
    )

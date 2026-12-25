"""Viscous damping coefficient estimation from decaying calibration trajectories."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from chaoscam.contracts.parameters import PendulumParameters, SolverConfig
from chaoscam.identification.parameter_fitting import (
    ObservationMode,
    ParameterFitResult,
    fit_parameters,
)
from chaoscam.physics.energy import compute_energy


@dataclass
class DampingEstimateResult:
    """Viscous damping identification result with energy-decay diagnostics."""

    c1: float
    c2: float
    fitted_params: PendulumParameters
    fit_result: ParameterFitResult
    energy_initial_j: float | None
    energy_final_j: float | None
    energy_fractional_loss: float | None
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def estimate_viscous_damping(
    timestamps: np.ndarray,
    initial_state: np.ndarray,
    base_params: PendulumParameters,
    *,
    obs_angles: np.ndarray | None = None,
    obs_xy2: np.ndarray | None = None,
    obs_xy1: np.ndarray | None = None,
    obs_states: np.ndarray | None = None,
    mode: ObservationMode = "angles",
    fit_params: Sequence[str] = ("c1", "c2"),
    bounds: Mapping[str, tuple[float, float]] | None = None,
    initial_values: Mapping[str, float] | None = None,
    solver_config: SolverConfig | None = None,
    loss: str = "soft_l1",
    f_scale: float = 0.05,
    max_nfev: int = 200,
) -> DampingEstimateResult:
    """Estimate viscous damping coefficients ``(c1, c2)`` via bounded robust NLS.

    If ``obs_states`` is provided and ``obs_angles`` is omitted, extracts
    ``[theta1, theta2]`` from ``obs_states`` and also computes mechanical energy
    decay diagnostics over the calibration trajectory.
    """
    t_arr = np.asarray(timestamps, dtype=np.float64)
    warnings: list[str] = []

    use_angles = obs_angles
    if obs_states is not None:
        st_arr = np.asarray(obs_states, dtype=np.float64)
        if st_arr.shape != (t_arr.size, 4):
            raise ValueError(f"obs_states must have shape ({t_arr.size}, 4), got {st_arr.shape}")
        if use_angles is None and mode in ("angles", "both"):
            use_angles = np.column_stack([st_arr[:, 0], st_arr[:, 2]])
    else:
        st_arr = None

    # Compute energy decay diagnostic when full states are available
    e_init: float | None = None
    e_final: float | None = None
    e_loss_frac: float | None = None
    if st_arr is not None:
        finite_rows = np.all(np.isfinite(st_arr), axis=1)
        if int(np.sum(finite_rows)) >= 2:
            e_dict = compute_energy(
                st_arr[finite_rows], base_params, potential_reference="lowest"
            )
            e_tot = np.asarray(e_dict["total"], dtype=np.float64)
            e_init = float(e_tot[0])
            e_final = float(e_tot[-1])
            if e_init > 1e-12:
                e_loss_frac = float((e_init - e_final) / e_init)
                if e_loss_frac <= 0.02:
                    warnings.append(
                        f"Low mechanical energy decay ({e_loss_frac * 100:.2f}%); "
                        "damping parameters may be weakly identifiable."
                    )

    duration = float(t_arr[-1] - t_arr[0]) if t_arr.size >= 2 else 0.0
    if duration < 1.0:
        warnings.append(
            f"Short calibration trajectory ({duration:.2f} s); "
            "longer decaying trajectories improve damping identifiability."
        )

    # Seed non-zero initial guess when base_params has 0 damping so TRF scales cleanly
    resolved_init: dict[str, float] = {} if initial_values is None else dict(initial_values)
    for name in fit_params:
        if name not in resolved_init:
            cur = float(getattr(base_params, name))
            resolved_init[name] = 1e-3 if cur == 0.0 else cur

    resolved_bounds: dict[str, tuple[float, float]] = (
        {} if bounds is None else dict(bounds)
    )
    for name in fit_params:
        if name not in resolved_bounds:
            resolved_bounds[name] = (0.0, 0.5)

    fit = fit_parameters(
        timestamps=t_arr,
        initial_state=initial_state,
        base_params=base_params,
        fit_params=fit_params,
        obs_angles=use_angles,
        obs_xy2=obs_xy2,
        obs_xy1=obs_xy1,
        mode=mode,
        bounds=resolved_bounds,
        initial_values=resolved_init,
        solver_config=solver_config,
        loss=loss,
        f_scale=f_scale,
        max_nfev=max_nfev,
    )

    if fit.identifiability.status != "identifiable":
        warnings.append(
            f"Damping identifiability status is '{fit.identifiability.status}': "
            f"{fit.identifiability.notes}".strip()
        )
    if not fit.converged:
        warnings.append(f"Optimizer did not fully converge: {fit.message}")

    return DampingEstimateResult(
        c1=float(fit.fitted_params.c1),
        c2=float(fit.fitted_params.c2),
        fitted_params=fit.fitted_params,
        fit_result=fit,
        energy_initial_j=e_init,
        energy_final_j=e_final,
        energy_fractional_loss=e_loss_frac,
        warnings=warnings,
        metadata={
            "duration_s": duration,
            "identifiability_status": fit.identifiability.status,
            "rmse": float(fit.rmse) if math.isfinite(fit.rmse) else None,
        },
    )

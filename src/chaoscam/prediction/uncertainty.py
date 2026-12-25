"""Ensemble uncertainty envelope propagation for open-loop forecasts.

Propagates origin state covariance ``P0 (4, 4)`` (and optional parameter
uncertainty) forward through the nonlinear double-pendulum dynamics using a
seeded ensemble of open-loop trajectories.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from chaoscam.contracts.parameters import PendulumParameters, SolverConfig
from chaoscam.contracts.physical_state import wrap_angle
from chaoscam.estimation.covariance import propagate_endpoint_covariance
from chaoscam.prediction.forecaster import integrate_open_loop, states_to_cartesian


@dataclass(frozen=True)
class UncertaintyEnvelope:
    """Time-resolved open-loop state and Cartesian endpoint uncertainty."""

    timestamps: np.ndarray  # (N,)
    xy2_mean: np.ndarray  # (N, 2) m
    xy2_cov: np.ndarray  # (N, 2, 2) m^2
    radial_std_m: np.ndarray  # (N,) 1-sigma radial std sqrt(trace(cov_xy2)) m
    radial_p50_m: np.ndarray  # (N,) median radial deviation from ensemble mean
    radial_p95_m: np.ndarray  # (N,) 95th percentile radial deviation
    state_mean: np.ndarray  # (N, 4)
    state_cov: np.ndarray  # (N, 4, 4)
    n_ensemble: int
    method: str
    ensemble_xy2: np.ndarray | None = None  # (K, N, 2) optional


def _sample_psd_normal(
    mean: np.ndarray,
    cov: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    sym = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, 0.0)
    transform = eigvecs * np.sqrt(eigvals)[np.newaxis, :]
    z = rng.standard_normal((n_samples, mean.size))
    return mean[np.newaxis, :] + z @ transform.T


def propagate_uncertainty_envelope(
    origin_state: np.ndarray,
    origin_covariance: np.ndarray,
    timestamps: np.ndarray,
    params: PendulumParameters,
    solver_config: SolverConfig | None = None,
    *,
    n_ensemble: int = 32,
    rng: np.random.Generator | int | None = 0,
    return_members: bool = False,
) -> UncertaintyEnvelope:
    """Propagate ``origin_covariance`` forward over ``timestamps``.

    If ``n_ensemble == 0``, uses a fast linearized Jacobian projection along the
    nominal trajectory instead of ensemble integration.
    """
    y0 = np.asarray(origin_state, dtype=np.float64).reshape(4)
    p0 = np.asarray(origin_covariance, dtype=np.float64)
    if p0.shape != (4, 4):
        raise ValueError(f"Expected origin_covariance shape (4, 4), got {p0.shape}")
    t_arr = np.asarray(timestamps, dtype=np.float64)
    if t_arr.ndim != 1 or t_arr.size == 0:
        raise ValueError("timestamps must be a non-empty 1D array")

    if n_ensemble < 0:
        raise ValueError(f"n_ensemble must be >= 0, got {n_ensemble}")

    if n_ensemble == 0:
        nominal = integrate_open_loop(y0, t_arr, params, solver_config)
        _, xy2_nom = states_to_cartesian(nominal, params)
        n = t_arr.size
        xy2_cov = np.empty((n, 2, 2), dtype=np.float64)
        radial_std = np.empty(n, dtype=np.float64)
        state_cov = np.repeat(p0[np.newaxis, :, :], n, axis=0)
        for i in range(n):
            ec = propagate_endpoint_covariance(nominal[i], p0, params)
            xy2_cov[i] = ec.cov_xy2
            radial_std[i] = ec.radial_std2
        return UncertaintyEnvelope(
            timestamps=t_arr.copy(),
            xy2_mean=xy2_nom,
            xy2_cov=xy2_cov,
            radial_std_m=radial_std,
            radial_p50_m=radial_std * 0.8326,
            radial_p95_m=radial_std * 1.7308,
            state_mean=nominal,
            state_cov=state_cov,
            n_ensemble=0,
            method="static_jacobian_approx",
        )

    if n_ensemble < 2:
        raise ValueError("n_ensemble must be 0 or >= 2")

    gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    # Include antithetic perturbations centered on y0 for low variance
    half = n_ensemble // 2
    sym = 0.5 * (p0 + p0.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, 0.0)
    transform = eigvecs * np.sqrt(eigvals)[np.newaxis, :]
    z_half = gen.standard_normal((half, 4))
    z_all = np.vstack([z_half, -z_half])
    if n_ensemble % 2 == 1:
        z_all = np.vstack([np.zeros((1, 4), dtype=np.float64), z_all])
    members0 = y0[np.newaxis, :] + z_all @ transform.T

    k = members0.shape[0]
    n = t_arr.size
    ens_states = np.empty((k, n, 4), dtype=np.float64)
    ens_xy2 = np.empty((k, n, 2), dtype=np.float64)

    for m in range(k):
        traj = integrate_open_loop(members0[m], t_arr, params, solver_config)
        ens_states[m] = traj
        _, xy2 = states_to_cartesian(traj, params)
        ens_xy2[m] = xy2

    # Circular mean for angle components (0, 2), arithmetic mean for omegas (1, 3)
    state_mean = np.empty((n, 4), dtype=np.float64)
    for col in range(4):
        if col in (0, 2):
            state_mean[:, col] = np.arctan2(
                np.mean(np.sin(ens_states[:, :, col]), axis=0),
                np.mean(np.cos(ens_states[:, :, col]), axis=0),
            )
        else:
            state_mean[:, col] = np.mean(ens_states[:, :, col], axis=0)

    state_cov = np.empty((n, 4, 4), dtype=np.float64)
    xy2_mean = np.mean(ens_xy2, axis=0)
    xy2_cov = np.empty((n, 2, 2), dtype=np.float64)
    radial_std = np.empty(n, dtype=np.float64)
    radial_p50 = np.empty(n, dtype=np.float64)
    radial_p95 = np.empty(n, dtype=np.float64)

    denom = max(1, k - 1)
    for i in range(n):
        ds = ens_states[:, i, :] - state_mean[i][np.newaxis, :]
        ds[:, 0] = wrap_angle(ds[:, 0])
        ds[:, 2] = wrap_angle(ds[:, 2])
        sc = (ds.T @ ds) / denom
        state_cov[i] = 0.5 * (sc + sc.T)

        dp = ens_xy2[:, i, :] - xy2_mean[i][np.newaxis, :]
        pc = (dp.T @ dp) / denom
        pc = 0.5 * (pc + pc.T)
        xy2_cov[i] = pc
        radial_std[i] = float(math.sqrt(max(float(np.trace(pc)), 0.0)))
        dists = np.linalg.norm(dp, axis=1)
        radial_p50[i] = float(np.percentile(dists, 50))
        radial_p95[i] = float(np.percentile(dists, 95))

    return UncertaintyEnvelope(
        timestamps=t_arr.copy(),
        xy2_mean=xy2_mean,
        xy2_cov=xy2_cov,
        radial_std_m=radial_std,
        radial_p50_m=radial_p50,
        radial_p95_m=radial_p95,
        state_mean=state_mean,
        state_cov=state_cov,
        n_ensemble=k,
        method="ensemble_antithetic",
        ensemble_xy2=ens_xy2 if return_members else None,
    )

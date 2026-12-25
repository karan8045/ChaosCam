"""Cartesian endpoint covariance propagation from state-space uncertainty.

Propagates covariance of state ``[theta1, omega1, theta2, omega2]`` into
Cartesian endpoint uncertainty for ``(x1, y1)`` and ``(x2, y2)`` using either:
- First-order analytic Jacobian propagation (fast, exact to 1st order).
- Monte Carlo sampling from the state Gaussian (captures nonlinear banana-shaped
  uncertainty for large angular spread).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from chaoscam.contracts.parameters import PendulumParameters


@dataclass(frozen=True)
class EndpointCovariance:
    """Propagated Cartesian endpoint mean, covariance, and ellipse summary."""

    xy1: np.ndarray  # (2,)
    xy2: np.ndarray  # (2,)
    cov_xy1: np.ndarray  # (2, 2) m^2
    cov_xy2: np.ndarray  # (2, 2) m^2
    radial_std1: float  # sqrt(trace(cov_xy1)) meters
    radial_std2: float  # sqrt(trace(cov_xy2)) meters
    ellipse_axes_xy1: tuple[float, float]  # (major_1sigma, minor_1sigma) m
    ellipse_angle_xy1: float  # rad from +X
    ellipse_axes_xy2: tuple[float, float]  # (major_1sigma, minor_1sigma) m
    ellipse_angle_xy2: float  # rad from +X
    method: str
    samples_xy1: np.ndarray | None = None
    samples_xy2: np.ndarray | None = None


def endpoint_positions(
    state: np.ndarray, params: PendulumParameters
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(xy1, xy2)`` in meters (+Y up) for state ``[th1, w1, th2, w2]``."""
    arr = np.asarray(state, dtype=np.float64).reshape(4)
    th1, th2 = float(arr[0]), float(arr[2])
    x1 = params.L1 * math.sin(th1)
    y1 = -params.L1 * math.cos(th1)
    x2 = x1 + params.L2 * math.sin(th2)
    y2 = y1 - params.L2 * math.cos(th2)
    return np.array([x1, y1], dtype=np.float64), np.array([x2, y2], dtype=np.float64)


def endpoint_jacobian(
    state: np.ndarray, params: PendulumParameters
) -> tuple[np.ndarray, np.ndarray]:
    """Return analytic Jacobians ``(J1, J2)`` of shape ``(2, 4)``.

    Maps infinitesimal state perturbations ``[dth1, dw1, dth2, dw2]`` to
    Cartesian displacements ``[dx1, dy1]`` and ``[dx2, dy2]`` in meters (+Y up).
    """
    arr = np.asarray(state, dtype=np.float64).reshape(4)
    th1, th2 = float(arr[0]), float(arr[2])
    c1, s1 = math.cos(th1), math.sin(th1)
    c2, s2 = math.cos(th2), math.sin(th2)

    j1 = np.array(
        [
            [params.L1 * c1, 0.0, 0.0, 0.0],
            [params.L1 * s1, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    j2 = np.array(
        [
            [params.L1 * c1, 0.0, params.L2 * c2, 0.0],
            [params.L1 * s1, 0.0, params.L2 * s2, 0.0],
        ],
        dtype=np.float64,
    )
    return j1, j2


def _ellipse_from_cov(cov2: np.ndarray) -> tuple[tuple[float, float], float]:
    sym = 0.5 * (cov2 + cov2.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]
    major = float(math.sqrt(eigvals[0]))
    minor = float(math.sqrt(eigvals[1]))
    angle = float(math.atan2(eigvecs[1, 0], eigvecs[0, 0]))
    return (major, minor), angle


def propagate_endpoint_covariance(
    state: np.ndarray,
    cov: np.ndarray,
    params: PendulumParameters,
) -> EndpointCovariance:
    """Propagate state covariance ``(4, 4)`` to endpoint covariances via Jacobian."""
    s = np.asarray(state, dtype=np.float64).reshape(4)
    p = np.asarray(cov, dtype=np.float64)
    if p.shape != (4, 4):
        raise ValueError(f"Expected covariance shape (4, 4), got {p.shape}")
    p = 0.5 * (p + p.T)

    xy1, xy2 = endpoint_positions(s, params)
    j1, j2 = endpoint_jacobian(s, params)
    cov_xy1 = j1 @ p @ j1.T
    cov_xy2 = j2 @ p @ j2.T
    cov_xy1 = 0.5 * (cov_xy1 + cov_xy1.T)
    cov_xy2 = 0.5 * (cov_xy2 + cov_xy2.T)

    radial_std1 = float(math.sqrt(max(float(np.trace(cov_xy1)), 0.0)))
    radial_std2 = float(math.sqrt(max(float(np.trace(cov_xy2)), 0.0)))
    axes1, ang1 = _ellipse_from_cov(cov_xy1)
    axes2, ang2 = _ellipse_from_cov(cov_xy2)

    return EndpointCovariance(
        xy1=xy1,
        xy2=xy2,
        cov_xy1=cov_xy1,
        cov_xy2=cov_xy2,
        radial_std1=radial_std1,
        radial_std2=radial_std2,
        ellipse_axes_xy1=axes1,
        ellipse_angle_xy1=ang1,
        ellipse_axes_xy2=axes2,
        ellipse_angle_xy2=ang2,
        method="jacobian",
    )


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


def propagate_endpoint_covariance_mc(
    state: np.ndarray,
    cov: np.ndarray,
    params: PendulumParameters,
    *,
    n_samples: int = 2000,
    rng: np.random.Generator | int | None = None,
    return_samples: bool = False,
) -> EndpointCovariance:
    """Propagate state covariance ``(4, 4)`` to endpoint covariances via Monte Carlo."""
    if n_samples < 2:
        raise ValueError(f"n_samples must be >= 2, got {n_samples}")
    s = np.asarray(state, dtype=np.float64).reshape(4)
    p = np.asarray(cov, dtype=np.float64)
    if p.shape != (4, 4):
        raise ValueError(f"Expected covariance shape (4, 4), got {p.shape}")

    gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    draws = _sample_psd_normal(s, p, n_samples, gen)

    th1 = draws[:, 0]
    th2 = draws[:, 2]
    x1 = params.L1 * np.sin(th1)
    y1 = -params.L1 * np.cos(th1)
    x2 = x1 + params.L2 * np.sin(th2)
    y2 = y1 - params.L2 * np.cos(th2)

    xy1_samples = np.column_stack([x1, y1])
    xy2_samples = np.column_stack([x2, y2])

    mean_xy1 = np.mean(xy1_samples, axis=0)
    mean_xy2 = np.mean(xy2_samples, axis=0)
    cov_xy1 = np.cov(xy1_samples, rowvar=False)
    cov_xy2 = np.cov(xy2_samples, rowvar=False)
    cov_xy1 = 0.5 * (cov_xy1 + cov_xy1.T)
    cov_xy2 = 0.5 * (cov_xy2 + cov_xy2.T)

    radial_std1 = float(math.sqrt(max(float(np.trace(cov_xy1)), 0.0)))
    radial_std2 = float(math.sqrt(max(float(np.trace(cov_xy2)), 0.0)))
    axes1, ang1 = _ellipse_from_cov(cov_xy1)
    axes2, ang2 = _ellipse_from_cov(cov_xy2)

    return EndpointCovariance(
        xy1=mean_xy1,
        xy2=mean_xy2,
        cov_xy1=cov_xy1,
        cov_xy2=cov_xy2,
        radial_std1=radial_std1,
        radial_std2=radial_std2,
        ellipse_axes_xy1=axes1,
        ellipse_angle_xy1=ang1,
        ellipse_axes_xy2=axes2,
        ellipse_angle_xy2=ang2,
        method="monte_carlo",
        samples_xy1=xy1_samples if return_samples else None,
        samples_xy2=xy2_samples if return_samples else None,
    )


def propagate_trajectory_endpoint_covariance(
    states: np.ndarray,
    covariances: np.ndarray,
    params: PendulumParameters,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Propagate ``(N, 4)`` states and ``(N, 4, 4)`` covariances via Jacobian.

    Returns:
        ``(cov_xy1, cov_xy2, radial_std1, radial_std2)`` with shapes
        ``(N, 2, 2), (N, 2, 2), (N,), (N,)``.
    """
    st = np.asarray(states, dtype=np.float64)
    cv = np.asarray(covariances, dtype=np.float64)
    if st.ndim != 2 or st.shape[1] != 4:
        raise ValueError(f"Expected states shape (N, 4), got {st.shape}")
    if cv.shape != (st.shape[0], 4, 4):
        raise ValueError(f"Expected covariances shape ({st.shape[0]}, 4, 4), got {cv.shape}")

    n = st.shape[0]
    cov_xy1 = np.empty((n, 2, 2), dtype=np.float64)
    cov_xy2 = np.empty((n, 2, 2), dtype=np.float64)
    rstd1 = np.empty(n, dtype=np.float64)
    rstd2 = np.empty(n, dtype=np.float64)

    for i in range(n):
        ec = propagate_endpoint_covariance(st[i], cv[i], params)
        cov_xy1[i] = ec.cov_xy1
        cov_xy2[i] = ec.cov_xy2
        rstd1[i] = ec.radial_std1
        rstd2[i] = ec.radial_std2
    return cov_xy1, cov_xy2, rstd1, rstd2

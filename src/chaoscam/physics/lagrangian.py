"""Unified Lagrangian mechanics interface for ChaosCam.

Dispatches to Model A (:mod:`chaoscam.physics.point_mass`) or Model B
(:mod:`chaoscam.physics.rigid_body`) based on ``params.model_type`` and
provides exact analytic state Jacobians and small-angle normal-mode analysis.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chaoscam.contracts.parameters import ModelType, PendulumParameters
from chaoscam.core.exceptions import NumericalInstabilityError
from chaoscam.physics import point_mass, rigid_body
from chaoscam.physics.friction import friction_jacobian
from chaoscam.physics.inertia import get_inertial_constants

CONDITION_NUMBER_LIMIT = 1e12


@dataclass(frozen=True)
class NormalModeResult:
    """Small-angle normal modes linearized about the downward equilibrium ``q = 0``."""

    angular_frequencies: np.ndarray  # (2,) rad/s, ascending
    frequencies_hz: np.ndarray  # (2,) Hz, ascending
    periods_s: np.ndarray  # (2,) s, descending (inf if g == 0)
    mode_shapes: np.ndarray  # (2, 2) columns are M0-normalized eigenvectors [theta1, theta2]^T
    mass_matrix: np.ndarray  # (2, 2) M(0, 0)
    stiffness_matrix: np.ndarray  # (2, 2) K(0, 0)
    state_matrix: np.ndarray  # (4, 4) linearized A matrix for [theta1, omega1, theta2, omega2]


def _select_model(params: PendulumParameters):
    if params.model_type == ModelType.POINT_MASS:
        return point_mass
    if params.model_type == ModelType.RIGID_BODY:
        return rigid_body
    raise ValueError(f"Unsupported model_type: {params.model_type!r}")


def mass_matrix(theta1: float, theta2: float, params: PendulumParameters) -> np.ndarray:
    """Return the symmetric 2x2 mass matrix ``M(q)`` for the configured model."""
    return _select_model(params).mass_matrix(theta1, theta2, params)


def rhs_vector(state: np.ndarray, params: PendulumParameters) -> np.ndarray:
    """Return the RHS force vector ``b(q, omega)`` of shape ``(2,)`` for the configured model."""
    return _select_model(params).rhs_vector(state, params)


def derivatives(state: np.ndarray, params: PendulumParameters) -> np.ndarray:
    """Compute state derivative ``[omega1, alpha1, omega2, alpha2]`` for shape ``(4,)``."""
    return _select_model(params).derivatives(state, params)


def derivatives_batch(states: np.ndarray, params: PendulumParameters) -> np.ndarray:
    """Compute vectorized state derivatives for shape ``(N, 4)``."""
    return _select_model(params).derivatives_batch(states, params)


def state_jacobian_analytic(state: np.ndarray, params: PendulumParameters) -> np.ndarray:
    """Compute the exact analytic 4x4 state Jacobian ``d(f)/d(state)``.

    State order is ``[theta1, omega1, theta2, omega2]``. Differentiates
    ``M(q) * alpha = b(state)`` implicitly and solves
    ``M(q) * (d_alpha / d_y) = d_b / d_y - (d_M / d_y) * alpha`` via
    ``np.linalg.solve`` (no matrix inversion).
    """
    arr = np.asarray(state, dtype=np.float64)
    if arr.shape != (4,):
        raise ValueError(f"State must have shape (4,), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise NumericalInstabilityError(f"Non-finite state encountered: {arr}")

    theta1, omega1, theta2, omega2 = float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])
    c = get_inertial_constants(params)

    delta = theta1 - theta2
    cos_d = float(np.cos(delta))
    sin_d = float(np.sin(delta))

    m_mat = np.array([[c.A, c.B * cos_d], [c.B * cos_d, c.C]], dtype=np.float64)
    det = float(m_mat[0, 0] * m_mat[1, 1] - m_mat[0, 1] * m_mat[1, 0])
    if det <= 0.0 or not np.isfinite(det):
        raise NumericalInstabilityError(
            f"Mass matrix is not positive definite at Jacobian evaluation (det={det:.3e})"
        )
    cond = float(np.linalg.cond(m_mat))
    if not np.isfinite(cond) or cond > CONDITION_NUMBER_LIMIT:
        raise NumericalInstabilityError(
            f"Ill-conditioned mass matrix at Jacobian evaluation (cond={cond:.3e})"
        )

    b_vec = rhs_vector(arr, params)
    alpha = np.linalg.solve(m_mat, b_vec)

    # Partial derivatives of mechanical RHS:
    # b1_mech = -B * w2^2 * sin(delta) - G1 * sin(theta1)
    # b2_mech =  B * w1^2 * sin(delta) - G2 * sin(theta2)
    db_dy = np.array(
        [
            [
                -c.B * omega2 * omega2 * cos_d - c.G1 * float(np.cos(theta1)),
                0.0,
                c.B * omega2 * omega2 * cos_d,
                -2.0 * c.B * omega2 * sin_d,
            ],
            [
                c.B * omega1 * omega1 * cos_d,
                2.0 * c.B * omega1 * sin_d,
                -c.B * omega1 * omega1 * cos_d - c.G2 * float(np.cos(theta2)),
                0.0,
            ],
        ],
        dtype=np.float64,
    )

    # Add generalized non-conservative force Jacobian dQ / dy
    db_dy += friction_jacobian(theta1, omega1, theta2, omega2, params, c.r1, c.r2)

    # Subtract (dM / dy_k) @ alpha for theta1 (k=0) and theta2 (k=2)
    # dM/dtheta1 = [[0, -B*sin(delta)], [-B*sin(delta), 0]]
    dm_dth1_alpha = np.array(
        [-c.B * sin_d * alpha[1], -c.B * sin_d * alpha[0]], dtype=np.float64
    )
    rhs_jac = db_dy.copy()
    rhs_jac[:, 0] -= dm_dth1_alpha
    rhs_jac[:, 2] += dm_dth1_alpha

    dalpha_dy = np.linalg.solve(m_mat, rhs_jac)
    if not np.all(np.isfinite(dalpha_dy)):
        raise NumericalInstabilityError("Non-finite Jacobian encountered")

    jac = np.zeros((4, 4), dtype=np.float64)
    jac[0, 1] = 1.0
    jac[1, :] = dalpha_dy[0, :]
    jac[2, 3] = 1.0
    jac[3, :] = dalpha_dy[1, :]
    return jac


def state_jacobian_fd(
    state: np.ndarray, params: PendulumParameters, eps: float = 1e-7
) -> np.ndarray:
    """Compute central finite-difference 4x4 state Jacobian for verification."""
    if eps <= 0.0 or not np.isfinite(eps):
        raise ValueError(f"eps must be finite and positive, got {eps}")
    arr = np.asarray(state, dtype=np.float64)
    if arr.shape != (4,):
        raise ValueError(f"State must have shape (4,), got {arr.shape}")

    jac = np.empty((4, 4), dtype=np.float64)
    for k in range(4):
        step = np.zeros(4, dtype=np.float64)
        step[k] = eps
        f_plus = derivatives(arr + step, params)
        f_minus = derivatives(arr - step, params)
        jac[:, k] = (f_plus - f_minus) / (2.0 * eps)
    return jac


def small_angle_normal_modes(params: PendulumParameters) -> NormalModeResult:
    """Compute linearized conservative normal modes around ``theta1 = theta2 = 0``.

    Solves the symmetric positive-definite generalized eigenvalue problem
    ``K0 * v = omega^2 * M0 * v`` via Cholesky factorization and linear solves.
    """
    c = get_inertial_constants(params)
    m0 = np.array([[c.A, c.B], [c.B, c.C]], dtype=np.float64)
    k0 = np.array([[c.G1, 0.0], [0.0, c.G2]], dtype=np.float64)

    det = float(m0[0, 0] * m0[1, 1] - m0[0, 1] * m0[1, 0])
    if det <= 0.0 or not np.isfinite(det):
        raise NumericalInstabilityError(
            f"Mass matrix at equilibrium is not positive definite (det={det:.3e})"
        )
    cond = float(np.linalg.cond(m0))
    if not np.isfinite(cond) or cond > CONDITION_NUMBER_LIMIT:
        raise NumericalInstabilityError(
            f"Ill-conditioned mass matrix at equilibrium (cond={cond:.3e})"
        )

    # Cholesky transform: M0 = L @ L.T -> H = L^-1 @ K0 @ L^-T (symmetric)
    chol = np.linalg.cholesky(m0)
    tmp = np.linalg.solve(chol, k0)
    sym_h = np.linalg.solve(chol, tmp.T).T
    sym_h = 0.5 * (sym_h + sym_h.T)

    eigvals, eigvecs_y = np.linalg.eigh(sym_h)
    eigvals = np.maximum(eigvals, 0.0)
    mode_shapes = np.linalg.solve(chol.T, eigvecs_y)

    # Enforce deterministic sign convention: first component of each mode >= 0
    for j in range(mode_shapes.shape[1]):
        if mode_shapes[0, j] < 0.0:
            mode_shapes[:, j] = -mode_shapes[:, j]

    angular_frequencies = np.sqrt(eigvals)
    frequencies_hz = angular_frequencies / (2.0 * np.pi)
    with np.errstate(divide="ignore"):
        periods_s = np.where(
            angular_frequencies > 0.0,
            2.0 * np.pi / angular_frequencies,
            np.inf,
        )

    # Conservative linearized state matrix at equilibrium: d/dt [th1, w1, th2, w2]
    neg_m0_inv_k0 = -np.linalg.solve(m0, k0)
    state_matrix = np.zeros((4, 4), dtype=np.float64)
    state_matrix[0, 1] = 1.0
    state_matrix[1, 0] = neg_m0_inv_k0[0, 0]
    state_matrix[1, 2] = neg_m0_inv_k0[0, 1]
    state_matrix[2, 3] = 1.0
    state_matrix[3, 0] = neg_m0_inv_k0[1, 0]
    state_matrix[3, 2] = neg_m0_inv_k0[1, 1]

    return NormalModeResult(
        angular_frequencies=angular_frequencies,
        frequencies_hz=frequencies_hz,
        periods_s=periods_s,
        mode_shapes=mode_shapes,
        mass_matrix=m0,
        stiffness_matrix=k0,
        state_matrix=state_matrix,
    )

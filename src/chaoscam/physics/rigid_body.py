"""Model B: Distributed-mass rigid-body planar double pendulum equations of motion.

Uses the ``(A, B, C, G1, G2)`` Lagrangian formulation:

- ``A = m1 * r1^2 + I1 + m2 * L1^2``
- ``B = m2 * L1 * r2``
- ``C = m2 * r2^2 + I2``
- ``G1 = (m1 * r1 + m2 * L1) * g``
- ``G2 = m2 * r2 * g``

Reduces identically to Model A (``point_mass``) when ``r1 = L1, r2 = L2, I1 = I2 = 0``.
Solves ``M(q) * alpha = b(q, omega)`` via ``np.linalg.solve`` (never matrix inverse).
"""

from __future__ import annotations

import numpy as np

from chaoscam.contracts.parameters import PendulumParameters
from chaoscam.core.exceptions import NumericalInstabilityError
from chaoscam.physics.friction import generalized_forces
from chaoscam.physics.inertia import get_rigid_body_constants

CONDITION_NUMBER_LIMIT = 1e12


def _check_finite_state(state: np.ndarray) -> np.ndarray:
    arr = np.asarray(state, dtype=np.float64)
    if arr.shape != (4,):
        raise ValueError(f"State must have shape (4,), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise NumericalInstabilityError(f"Non-finite state encountered: {arr}")
    return arr


def _check_conditioning(mat: np.ndarray) -> None:
    if not np.all(np.isfinite(mat)):
        raise NumericalInstabilityError(f"Non-finite mass matrix encountered: {mat}")
    det = float(mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0])
    if det <= 0.0:
        raise NumericalInstabilityError(
            f"Rigid-body mass matrix is not positive definite (det={det:.3e}); "
            "check degenerate r1/I1/I2 values"
        )
    cond = float(np.linalg.cond(mat))
    if not np.isfinite(cond) or cond > CONDITION_NUMBER_LIMIT:
        raise NumericalInstabilityError(
            f"Ill-conditioned rigid-body mass matrix (cond={cond:.3e} > {CONDITION_NUMBER_LIMIT:.1e})"
        )


def mass_matrix(theta1: float, theta2: float, params: PendulumParameters) -> np.ndarray:
    """Return the symmetric 2x2 mass matrix ``M(q)`` for Model B."""
    c = get_rigid_body_constants(params)
    off = c.B * float(np.cos(theta1 - theta2))
    return np.array([[c.A, off], [off, c.C]], dtype=np.float64)


def rhs_vector(state: np.ndarray, params: PendulumParameters) -> np.ndarray:
    """Return the right-hand side force vector ``b(q, omega)`` of shape ``(2,)`` for Model B."""
    s = _check_finite_state(state)
    theta1, omega1, theta2, omega2 = float(s[0]), float(s[1]), float(s[2]), float(s[3])
    c = get_rigid_body_constants(params)
    sin_d = float(np.sin(theta1 - theta2))
    q1, q2 = generalized_forces(theta1, omega1, theta2, omega2, params, r1=c.r1, r2=c.r2)
    b1 = -c.B * omega2 * omega2 * sin_d - c.G1 * float(np.sin(theta1)) + float(q1)
    b2 = c.B * omega1 * omega1 * sin_d - c.G2 * float(np.sin(theta2)) + float(q2)
    return np.array([b1, b2], dtype=np.float64)


def accelerations(state: np.ndarray, params: PendulumParameters) -> np.ndarray:
    """Solve ``M(q) * alpha = b(q, omega)`` for ``[alpha1, alpha2]`` via ``np.linalg.solve``."""
    s = _check_finite_state(state)
    m_mat = mass_matrix(float(s[0]), float(s[2]), params)
    _check_conditioning(m_mat)
    b_vec = rhs_vector(s, params)
    alpha = np.linalg.solve(m_mat, b_vec)
    if not np.all(np.isfinite(alpha)):
        raise NumericalInstabilityError(f"Non-finite angular accelerations: {alpha}")
    return alpha


def derivatives(state: np.ndarray, params: PendulumParameters) -> np.ndarray:
    """Compute time derivative ``[omega1, alpha1, omega2, alpha2]`` for Model B."""
    s = _check_finite_state(state)
    alpha = accelerations(s, params)
    return np.array([s[1], alpha[0], s[3], alpha[1]], dtype=np.float64)


def derivatives_batch(states: np.ndarray, params: PendulumParameters) -> np.ndarray:
    """Vectorized time derivative for a batch of states with shape ``(N, 4)``."""
    arr = np.asarray(states, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"states must have shape (N, 4), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise NumericalInstabilityError("Non-finite value encountered in states batch")

    n = arr.shape[0]
    if n == 0:
        return np.empty((0, 4), dtype=np.float64)

    theta1 = arr[:, 0]
    omega1 = arr[:, 1]
    theta2 = arr[:, 2]
    omega2 = arr[:, 3]

    c = get_rigid_body_constants(params)
    delta = theta1 - theta2
    cos_d = np.cos(delta)
    sin_d = np.sin(delta)

    mats = np.empty((n, 2, 2), dtype=np.float64)
    mats[:, 0, 0] = c.A
    mats[:, 0, 1] = c.B * cos_d
    mats[:, 1, 0] = c.B * cos_d
    mats[:, 1, 1] = c.C

    dets = mats[:, 0, 0] * mats[:, 1, 1] - mats[:, 0, 1] * mats[:, 1, 0]
    if np.any(dets <= 0.0) or not np.all(np.isfinite(dets)):
        raise NumericalInstabilityError("Rigid-body mass matrix batch is not positive definite")
    conds = np.linalg.cond(mats)
    if np.any(~np.isfinite(conds)) or np.any(conds > CONDITION_NUMBER_LIMIT):
        raise NumericalInstabilityError(
            f"Ill-conditioned rigid-body mass matrix in batch (max cond={float(np.max(conds)):.3e})"
        )

    q1, q2 = generalized_forces(theta1, omega1, theta2, omega2, params, r1=c.r1, r2=c.r2)
    b = np.empty((n, 2), dtype=np.float64)
    b[:, 0] = -c.B * omega2 * omega2 * sin_d - c.G1 * np.sin(theta1) + q1
    b[:, 1] = c.B * omega1 * omega1 * sin_d - c.G2 * np.sin(theta2) + q2

    alphas = np.linalg.solve(mats, b[..., np.newaxis])[..., 0]
    if not np.all(np.isfinite(alphas)):
        raise NumericalInstabilityError("Non-finite angular accelerations in batch")

    out = np.empty((n, 4), dtype=np.float64)
    out[:, 0] = omega1
    out[:, 1] = alphas[:, 0]
    out[:, 2] = omega2
    out[:, 3] = alphas[:, 1]
    return out

"""Generalized non-conservative forces and dissipation power for the double pendulum.

Implements:
1. Viscous joint damping via the Rayleigh dissipation function
   ``R = 0.5 * c1 * omega1^2 + 0.5 * c2 * (omega2 - omega1)^2``, yielding:
   ``Q1 = -c1 * omega1 + c2 * (omega2 - omega1)``
   ``Q2 = -c2 * (omega2 - omega1)``
   with exact instantaneous power ``dE/dt = -c1 * omega1^2 - c2 * (omega2 - omega1)^2``.
2. Regularized Coulomb dry friction using ``tanh(omega / coulomb_eps)``.
3. Quadratic aerodynamic drag ``F_i = -drag_coeff * |v_ci| * v_ci`` applied at
   each body's center of mass and mapped via virtual work to generalized torques.
"""

from __future__ import annotations

import numpy as np

from chaoscam.contracts.parameters import PendulumParameters


def _resolve_radii(
    params: PendulumParameters,
    r1: float | None = None,
    r2: float | None = None,
) -> tuple[float, float]:
    eff_r1 = params.effective_r1 if r1 is None else float(r1)
    eff_r2 = params.effective_r2 if r2 is None else float(r2)
    return eff_r1, eff_r2


def viscous_torques(
    omega1: float | np.ndarray,
    omega2: float | np.ndarray,
    c1: float,
    c2: float,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Compute viscous generalized torques ``(Q1, Q2)`` in N*m."""
    rel = omega2 - omega1
    q1 = -c1 * omega1 + c2 * rel
    q2 = -c2 * rel
    return q1, q2


def coulomb_torques(
    omega1: float | np.ndarray,
    omega2: float | np.ndarray,
    coulomb1: float,
    coulomb2: float,
    coulomb_eps: float = 0.05,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Compute smoothly regularized Coulomb friction torques ``(Q1, Q2)`` in N*m."""
    if coulomb1 == 0.0 and coulomb2 == 0.0:
        if isinstance(omega1, np.ndarray):
            zeros = np.zeros_like(omega1, dtype=np.float64)
            return zeros, zeros.copy()
        return 0.0, 0.0
    rel = omega2 - omega1
    t1 = coulomb1 * np.tanh(omega1 / coulomb_eps)
    t2 = coulomb2 * np.tanh(rel / coulomb_eps)
    q1 = -t1 + t2
    q2 = -t2
    return q1, q2


def aerodynamic_drag_torques(
    theta1: float | np.ndarray,
    omega1: float | np.ndarray,
    theta2: float | np.ndarray,
    omega2: float | np.ndarray,
    L1: float,
    r1: float,
    r2: float,
    drag_coeff: float,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Compute quadratic aerodynamic drag generalized torques ``(Q1, Q2)`` in N*m.

    Applies ``F_i = -drag_coeff * ||v_ci|| * v_ci`` at body COM positions
    ``r_c1`` and ``r_c2``. For Model A, pass ``r1 = L1, r2 = L2``.
    """
    if drag_coeff == 0.0:
        if isinstance(omega1, np.ndarray):
            zeros = np.zeros_like(omega1, dtype=np.float64)
            return zeros, zeros.copy()
        return 0.0, 0.0

    delta = theta1 - theta2
    cos_d = np.cos(delta)

    # Body 1 COM speed |v_c1| = r1 * |omega1|
    q1_body1 = -drag_coeff * (r1**3) * np.abs(omega1) * omega1

    # Body 2 COM speed |v_c2|
    v2_sq = (
        (L1 * omega1) ** 2
        + (r2 * omega2) ** 2
        + 2.0 * L1 * r2 * omega1 * omega2 * cos_d
    )
    v2 = np.sqrt(np.maximum(v2_sq, 0.0))

    # v_c2 . (dr_c2 / dtheta1) and v_c2 . (dr_c2 / dtheta2)
    dot1 = L1 * L1 * omega1 + L1 * r2 * omega2 * cos_d
    dot2 = L1 * r2 * omega1 * cos_d + r2 * r2 * omega2

    q1 = q1_body1 - drag_coeff * v2 * dot1
    q2 = -drag_coeff * v2 * dot2
    return q1, q2


def generalized_forces(
    theta1: float | np.ndarray,
    omega1: float | np.ndarray,
    theta2: float | np.ndarray,
    omega2: float | np.ndarray,
    params: PendulumParameters,
    *,
    r1: float | None = None,
    r2: float | None = None,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Return total non-conservative generalized torques ``(Q1, Q2)`` in N*m."""
    eff_r1, eff_r2 = _resolve_radii(params, r1, r2)

    q1, q2 = viscous_torques(omega1, omega2, params.c1, params.c2)
    if params.coulomb1 != 0.0 or params.coulomb2 != 0.0:
        qc1, qc2 = coulomb_torques(
            omega1, omega2, params.coulomb1, params.coulomb2, params.coulomb_eps
        )
        q1 = q1 + qc1
        q2 = q2 + qc2
    if params.drag_coeff != 0.0:
        qd1, qd2 = aerodynamic_drag_torques(
            theta1, omega1, theta2, omega2, params.L1, eff_r1, eff_r2, params.drag_coeff
        )
        q1 = q1 + qd1
        q2 = q2 + qd2
    return q1, q2


def viscous_dissipation_power(
    omega1: float | np.ndarray,
    omega2: float | np.ndarray,
    c1: float,
    c2: float,
) -> float | np.ndarray:
    """Return exact instantaneous viscous power ``dE/dt = -c1*w1^2 - c2*(w2-w1)^2`` (W)."""
    rel = omega2 - omega1
    return -c1 * omega1 * omega1 - c2 * rel * rel


def coulomb_dissipation_power(
    omega1: float | np.ndarray,
    omega2: float | np.ndarray,
    coulomb1: float,
    coulomb2: float,
    coulomb_eps: float = 0.05,
) -> float | np.ndarray:
    """Return instantaneous regularized Coulomb friction power (W, <= 0)."""
    if coulomb1 == 0.0 and coulomb2 == 0.0:
        return np.zeros_like(omega1, dtype=np.float64) if isinstance(omega1, np.ndarray) else 0.0
    rel = omega2 - omega1
    return (
        -coulomb1 * omega1 * np.tanh(omega1 / coulomb_eps)
        - coulomb2 * rel * np.tanh(rel / coulomb_eps)
    )


def drag_dissipation_power(
    theta1: float | np.ndarray,
    omega1: float | np.ndarray,
    theta2: float | np.ndarray,
    omega2: float | np.ndarray,
    L1: float,
    r1: float,
    r2: float,
    drag_coeff: float,
) -> float | np.ndarray:
    """Return instantaneous aerodynamic drag power ``-drag_coeff * (|v_c1|^3 + |v_c2|^3)`` (W)."""
    if drag_coeff == 0.0:
        return np.zeros_like(omega1, dtype=np.float64) if isinstance(omega1, np.ndarray) else 0.0
    v1 = r1 * np.abs(omega1)
    v2_sq = (
        (L1 * omega1) ** 2
        + (r2 * omega2) ** 2
        + 2.0 * L1 * r2 * omega1 * omega2 * np.cos(theta1 - theta2)
    )
    v2 = np.sqrt(np.maximum(v2_sq, 0.0))
    return -drag_coeff * (v1**3 + v2**3)


def dissipation_power(
    state_or_states: np.ndarray,
    params: PendulumParameters,
    *,
    r1: float | None = None,
    r2: float | None = None,
) -> float | np.ndarray:
    """Compute total instantaneous non-conservative power ``dE/dt = Q1*w1 + Q2*w2`` (W).

    Accepts a single state of shape ``(4,)`` or a batch of shape ``(N, 4)`` in
    canonical order ``[theta1, omega1, theta2, omega2]``.
    """
    arr = np.asarray(state_or_states, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape != (4,):
            raise ValueError(f"Expected state shape (4,), got {arr.shape}")
        theta1, omega1, theta2, omega2 = float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])
        eff_r1, eff_r2 = _resolve_radii(params, r1, r2)
        p = float(viscous_dissipation_power(omega1, omega2, params.c1, params.c2))
        if params.coulomb1 != 0.0 or params.coulomb2 != 0.0:
            p += float(
                coulomb_dissipation_power(
                    omega1, omega2, params.coulomb1, params.coulomb2, params.coulomb_eps
                )
            )
        if params.drag_coeff != 0.0:
            p += float(
                drag_dissipation_power(
                    theta1, omega1, theta2, omega2, params.L1, eff_r1, eff_r2, params.drag_coeff
                )
            )
        return p

    if arr.ndim == 2 and arr.shape[1] == 4:
        theta1, omega1, theta2, omega2 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        eff_r1, eff_r2 = _resolve_radii(params, r1, r2)
        p = viscous_dissipation_power(omega1, omega2, params.c1, params.c2)
        if params.coulomb1 != 0.0 or params.coulomb2 != 0.0:
            p = p + coulomb_dissipation_power(
                omega1, omega2, params.coulomb1, params.coulomb2, params.coulomb_eps
            )
        if params.drag_coeff != 0.0:
            p = p + drag_dissipation_power(
                theta1, omega1, theta2, omega2, params.L1, eff_r1, eff_r2, params.drag_coeff
            )
        return np.asarray(p, dtype=np.float64)

    raise ValueError(f"Expected state shape (4,) or (N, 4), got {arr.shape}")


def friction_jacobian(
    theta1: float,
    omega1: float,
    theta2: float,
    omega2: float,
    params: PendulumParameters,
    r1: float,
    r2: float,
) -> np.ndarray:
    """Return exact Jacobian ``d[Q1, Q2] / d[theta1, omega1, theta2, omega2]``, shape ``(2, 4)``."""
    jac = np.zeros((2, 4), dtype=np.float64)

    # Viscous contributions
    if params.c1 != 0.0 or params.c2 != 0.0:
        jac[0, 1] += -(params.c1 + params.c2)
        jac[0, 3] += params.c2
        jac[1, 1] += params.c2
        jac[1, 3] += -params.c2

    # Regularized Coulomb contributions
    if params.coulomb1 != 0.0 or params.coulomb2 != 0.0:
        eps = params.coulomb_eps
        sech1_sq = 1.0 - np.tanh(omega1 / eps) ** 2
        sech2_sq = 1.0 - np.tanh((omega2 - omega1) / eps) ** 2
        dt1_dw1 = (params.coulomb1 / eps) * sech1_sq
        dt2_drel = (params.coulomb2 / eps) * sech2_sq
        jac[0, 1] += -(dt1_dw1 + dt2_drel)
        jac[0, 3] += dt2_drel
        jac[1, 1] += dt2_drel
        jac[1, 3] += -dt2_drel

    # Quadratic aerodynamic drag contributions
    kd = params.drag_coeff
    if kd != 0.0:
        L1 = params.L1
        # Body 1 COM drag: dQ1/dw1 = -2 * kd * r1^3 * |w1|
        jac[0, 1] += -2.0 * kd * (r1**3) * abs(omega1)

        # Body 2 COM drag: Q_j = -kd * ||v2|| * (v2 . u_j)
        delta = theta1 - theta2
        cos_d = np.cos(delta)
        sin_d = np.sin(delta)
        v2_sq = (
            (L1 * omega1) ** 2
            + (r2 * omega2) ** 2
            + 2.0 * L1 * r2 * omega1 * omega2 * cos_d
        )
        if v2_sq > 0.0:
            v2 = float(np.sqrt(v2_sq))
            dot1 = L1 * L1 * omega1 + L1 * r2 * omega2 * cos_d
            dot2 = L1 * r2 * omega1 * cos_d + r2 * r2 * omega2

            # Partial derivatives of (v2_sq / 2) = v2 * dv2
            # d(v2)/dy_k = (1 / (2*v2)) * d(v2_sq)/dy_k
            dv2_sq = np.array(
                [
                    -2.0 * L1 * r2 * omega1 * omega2 * sin_d,  # d/dtheta1
                    2.0 * L1 * L1 * omega1 + 2.0 * L1 * r2 * omega2 * cos_d,  # d/domega1
                    2.0 * L1 * r2 * omega1 * omega2 * sin_d,  # d/dtheta2
                    2.0 * r2 * r2 * omega2 + 2.0 * L1 * r2 * omega1 * cos_d,  # d/domega2
                ],
                dtype=np.float64,
            )
            dv2 = 0.5 * dv2_sq / v2

            ddot1 = np.array(
                [
                    -L1 * r2 * omega2 * sin_d,
                    L1 * L1,
                    L1 * r2 * omega2 * sin_d,
                    L1 * r2 * cos_d,
                ],
                dtype=np.float64,
            )
            ddot2 = np.array(
                [
                    -L1 * r2 * omega1 * sin_d,
                    L1 * r2 * cos_d,
                    L1 * r2 * omega1 * sin_d,
                    r2 * r2,
                ],
                dtype=np.float64,
            )

            jac[0, :] += -kd * (dv2 * dot1 + v2 * ddot1)
            jac[1, :] += -kd * (dv2 * dot2 + v2 * ddot2)

    return jac

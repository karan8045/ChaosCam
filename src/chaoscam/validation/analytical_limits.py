"""Independent SymPy Euler-Lagrange oracle and analytical limit solutions.

IMPORTANT: This module MUST NOT import ``chaoscam.physics``. It serves as an
independent mathematical reference derived directly from Lagrangian mechanics:

    x1 = L1 * sin(theta1),                y1 = -L1 * cos(theta1)
    x2 = x1 + L2 * sin(theta2),           y2 = y1 - L2 * cos(theta2)

For the rigid-body model, link centers of mass lie at distances r1, r2 from
their respective upper joints along the link axes, with centroidal moments of
inertia I1, I2 about axes perpendicular to the plane of motion.

State vector ordering (immutable project convention):
    state = [theta1, omega1, theta2, omega2]
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import sympy as sp

from chaoscam.contracts.parameters import ModelType, PendulumParameters

# Reference Lyapunov spectrum for Lorenz-63 (sigma=10, rho=28, beta=8/3).
# Sum of exponents equals divergence -(sigma + 1 + beta) = -41/3 ~= -13.6667.
LORENZ_REFERENCE_LYAPUNOV: tuple[float, float, float] = (0.9056, 0.0, -14.5723)


@dataclass(frozen=True)
class SymbolicSystem:
    """Container for independently derived SymPy Lagrangian expressions."""

    model_type: ModelType
    symbols: dict[str, sp.Symbol]
    kinetic_trans: sp.Expr
    kinetic_rot: sp.Expr
    kinetic_total: sp.Expr
    potential: sp.Expr
    lagrangian: sp.Expr
    rayleigh_dissipation: sp.Expr
    mass_matrix: sp.Matrix
    rhs_vector: sp.Matrix
    energy_expr: sp.Expr


def _common_symbols() -> dict[str, sp.Symbol]:
    return {
        "theta1": sp.Symbol("theta1", real=True),
        "theta2": sp.Symbol("theta2", real=True),
        "omega1": sp.Symbol("omega1", real=True),
        "omega2": sp.Symbol("omega2", real=True),
        "m1": sp.Symbol("m1", positive=True),
        "m2": sp.Symbol("m2", positive=True),
        "L1": sp.Symbol("L1", positive=True),
        "L2": sp.Symbol("L2", positive=True),
        "g": sp.Symbol("g", nonnegative=True),
        "c1": sp.Symbol("c1", nonnegative=True),
        "c2": sp.Symbol("c2", nonnegative=True),
    }


def _euler_lagrange_matrices(
    kinetic_total: sp.Expr,
    potential: sp.Expr,
    q: list[sp.Symbol],
    qdot: list[sp.Symbol],
    rayleigh: sp.Expr,
) -> tuple[sp.Matrix, sp.Matrix]:
    """Derive M(q) and b(q, qdot) such that M(q) * qddot = b(q, qdot)."""
    lagrangian = kinetic_total - potential
    qddot = [sp.Symbol(f"_qddot_{i}", real=True) for i in range(len(q))]

    equations: list[sp.Expr] = []
    for qi, qdi in zip(q, qdot):
        dL_dqdot = sp.diff(lagrangian, qdi)
        d_dt_dL_dqdot = sum(sp.diff(dL_dqdot, qj) * qdj for qj, qdj in zip(q, qdot)) + sum(
            sp.diff(dL_dqdot, qdj) * qddj for qdj, qddj in zip(qdot, qddot)
        )
        dL_dq = sp.diff(lagrangian, qi)
        dR_dqdot = sp.diff(rayleigh, qdi)
        equations.append(d_dt_dL_dqdot - dL_dq + dR_dqdot)

    mass_matrix = sp.Matrix(
        [[sp.simplify(sp.diff(eq, qddj)) for qddj in qddot] for eq in equations]
    )
    zero_accel = {qddj: 0 for qddj in qddot}
    rhs_vector = sp.Matrix([-sp.simplify(eq.subs(zero_accel)) for eq in equations])
    return mass_matrix, rhs_vector


@functools.lru_cache(maxsize=1)
def derive_point_mass_symbolic() -> SymbolicSystem:
    """Derive point-mass double pendulum EOMs via SymPy Euler-Lagrange."""
    s = _common_symbols()
    t1, t2, w1, w2 = s["theta1"], s["theta2"], s["omega1"], s["omega2"]
    m1, m2, L1, L2, g = s["m1"], s["m2"], s["L1"], s["L2"], s["g"]
    c1, c2 = s["c1"], s["c2"]

    # Positions in physical plane (+X right, +Y upward)
    x1 = L1 * sp.sin(t1)
    y1 = -L1 * sp.cos(t1)
    x2 = x1 + L2 * sp.sin(t2)
    y2 = y1 - L2 * sp.cos(t2)

    # Velocities via chain rule
    vx1 = sp.diff(x1, t1) * w1
    vy1 = sp.diff(y1, t1) * w1
    vx2 = sp.diff(x2, t1) * w1 + sp.diff(x2, t2) * w2
    vy2 = sp.diff(y2, t1) * w1 + sp.diff(y2, t2) * w2

    kinetic_trans = sp.simplify(
        sp.Rational(1, 2) * m1 * (vx1**2 + vy1**2)
        + sp.Rational(1, 2) * m2 * (vx2**2 + vy2**2)
    )
    kinetic_rot = sp.Integer(0)
    kinetic_total = kinetic_trans
    potential = sp.simplify(m1 * g * y1 + m2 * g * y2)
    lagrangian = kinetic_total - potential
    rayleigh = sp.Rational(1, 2) * c1 * w1**2 + sp.Rational(1, 2) * c2 * (w2 - w1) ** 2

    mass_matrix, rhs_vector = _euler_lagrange_matrices(
        kinetic_total, potential, [t1, t2], [w1, w2], rayleigh
    )
    return SymbolicSystem(
        model_type=ModelType.POINT_MASS,
        symbols=s,
        kinetic_trans=kinetic_trans,
        kinetic_rot=kinetic_rot,
        kinetic_total=kinetic_total,
        potential=potential,
        lagrangian=lagrangian,
        rayleigh_dissipation=rayleigh,
        mass_matrix=mass_matrix,
        rhs_vector=rhs_vector,
        energy_expr=sp.simplify(kinetic_total + potential),
    )


@functools.lru_cache(maxsize=1)
def derive_rigid_body_symbolic() -> SymbolicSystem:
    """Derive rigid-body double pendulum EOMs via SymPy Euler-Lagrange."""
    s = _common_symbols()
    s["r1"] = sp.Symbol("r1", nonnegative=True)
    s["r2"] = sp.Symbol("r2", nonnegative=True)
    s["I1"] = sp.Symbol("I1", nonnegative=True)
    s["I2"] = sp.Symbol("I2", nonnegative=True)

    t1, t2, w1, w2 = s["theta1"], s["theta2"], s["omega1"], s["omega2"]
    m1, m2, L1, L2, g = s["m1"], s["m2"], s["L1"], s["L2"], s["g"]
    r1, r2, I1, I2 = s["r1"], s["r2"], s["I1"], s["I2"]
    c1, c2 = s["c1"], s["c2"]

    # Center-of-mass positions (+X right, +Y upward)
    xc1 = r1 * sp.sin(t1)
    yc1 = -r1 * sp.cos(t1)
    xj1 = L1 * sp.sin(t1)
    yj1 = -L1 * sp.cos(t1)
    xc2 = xj1 + r2 * sp.sin(t2)
    yc2 = yj1 - r2 * sp.cos(t2)

    vxc1 = sp.diff(xc1, t1) * w1
    vyc1 = sp.diff(yc1, t1) * w1
    vxc2 = sp.diff(xc2, t1) * w1 + sp.diff(xc2, t2) * w2
    vyc2 = sp.diff(yc2, t1) * w1 + sp.diff(yc2, t2) * w2

    kinetic_trans = sp.simplify(
        sp.Rational(1, 2) * m1 * (vxc1**2 + vyc1**2)
        + sp.Rational(1, 2) * m2 * (vxc2**2 + vyc2**2)
    )
    kinetic_rot = sp.Rational(1, 2) * I1 * w1**2 + sp.Rational(1, 2) * I2 * w2**2
    kinetic_total = sp.simplify(kinetic_trans + kinetic_rot)
    potential = sp.simplify(m1 * g * yc1 + m2 * g * yc2)
    lagrangian = kinetic_total - potential
    rayleigh = sp.Rational(1, 2) * c1 * w1**2 + sp.Rational(1, 2) * c2 * (w2 - w1) ** 2

    mass_matrix, rhs_vector = _euler_lagrange_matrices(
        kinetic_total, potential, [t1, t2], [w1, w2], rayleigh
    )
    return SymbolicSystem(
        model_type=ModelType.RIGID_BODY,
        symbols=s,
        kinetic_trans=kinetic_trans,
        kinetic_rot=kinetic_rot,
        kinetic_total=kinetic_total,
        potential=potential,
        lagrangian=lagrangian,
        rayleigh_dissipation=rayleigh,
        mass_matrix=mass_matrix,
        rhs_vector=rhs_vector,
        energy_expr=sp.simplify(kinetic_total + potential),
    )


def verify_rigid_body_limit_symbolic() -> dict[str, Any]:
    """Symbolically substitute r1=L1, r2=L2, I1=0, I2=0 into rigid-body EOMs.

    Returns a dictionary reporting whether every matrix/vector entry reduces
    identically to zero when subtracted from the point-mass derivation.
    """
    pm = derive_point_mass_symbolic()
    rb = derive_rigid_body_symbolic()
    sr = rb.symbols
    limit_subs = {
        sr["r1"]: sr["L1"],
        sr["r2"]: sr["L2"],
        sr["I1"]: sp.Integer(0),
        sr["I2"]: sp.Integer(0),
    }

    m_diff = (rb.mass_matrix.subs(limit_subs) - pm.mass_matrix).applyfunc(sp.simplify)
    rhs_diff = (rb.rhs_vector.subs(limit_subs) - pm.rhs_vector).applyfunc(sp.simplify)
    e_diff = sp.simplify(rb.energy_expr.subs(limit_subs) - pm.energy_expr)

    is_exact = all(val == 0 for val in m_diff) and all(val == 0 for val in rhs_diff) and e_diff == 0
    return {
        "is_exact": bool(is_exact),
        "mass_matrix_diff": m_diff,
        "rhs_diff": rhs_diff,
        "energy_diff": e_diff,
    }


@dataclass(frozen=True)
class _CompiledOracle:
    mass_func: Callable[..., Any]
    rhs_func: Callable[..., Any]
    t_trans_func: Callable[..., Any]
    t_rot_func: Callable[..., Any]
    v_func: Callable[..., Any]


@functools.lru_cache(maxsize=2)
def _get_compiled_oracle(model_type: ModelType) -> _CompiledOracle:
    if model_type == ModelType.POINT_MASS:
        sys_sym = derive_point_mass_symbolic()
        s = sys_sym.symbols
        args = (
            s["theta1"],
            s["omega1"],
            s["theta2"],
            s["omega2"],
            s["m1"],
            s["m2"],
            s["L1"],
            s["L2"],
            s["g"],
            s["c1"],
            s["c2"],
        )
    else:
        sys_sym = derive_rigid_body_symbolic()
        s = sys_sym.symbols
        args = (
            s["theta1"],
            s["omega1"],
            s["theta2"],
            s["omega2"],
            s["m1"],
            s["m2"],
            s["L1"],
            s["L2"],
            s["g"],
            s["c1"],
            s["c2"],
            s["r1"],
            s["r2"],
            s["I1"],
            s["I2"],
        )

    m_flat = [
        sys_sym.mass_matrix[0, 0],
        sys_sym.mass_matrix[0, 1],
        sys_sym.mass_matrix[1, 0],
        sys_sym.mass_matrix[1, 1],
    ]
    b_flat = [sys_sym.rhs_vector[0], sys_sym.rhs_vector[1]]

    return _CompiledOracle(
        mass_func=sp.lambdify(args, m_flat, modules="numpy"),
        rhs_func=sp.lambdify(args, b_flat, modules="numpy"),
        t_trans_func=sp.lambdify(args, sys_sym.kinetic_trans, modules="numpy"),
        t_rot_func=sp.lambdify(args, sys_sym.kinetic_rot, modules="numpy"),
        v_func=sp.lambdify(args, sys_sym.potential, modules="numpy"),
    )


def _oracle_args(
    theta1: float | np.ndarray,
    omega1: float | np.ndarray,
    theta2: float | np.ndarray,
    omega2: float | np.ndarray,
    params: PendulumParameters,
) -> tuple[Any, ...]:
    if params.model_type == ModelType.POINT_MASS:
        return (
            theta1,
            omega1,
            theta2,
            omega2,
            params.m1,
            params.m2,
            params.L1,
            params.L2,
            params.g,
            params.c1,
            params.c2,
        )
    return (
        theta1,
        omega1,
        theta2,
        omega2,
        params.m1,
        params.m2,
        params.L1,
        params.L2,
        params.g,
        params.c1,
        params.c2,
        params.effective_r1,
        params.effective_r2,
        params.effective_I1,
        params.effective_I2,
    )


def _extra_generalized_torques(
    theta1: float,
    omega1: float,
    theta2: float,
    omega2: float,
    params: PendulumParameters,
) -> tuple[float, float]:
    """Optional regularized Coulomb friction and aerodynamic quadratic drag."""
    q1 = 0.0
    q2 = 0.0

    if params.coulomb1 != 0.0:
        q1 -= params.coulomb1 * math.tanh(omega1 / params.coulomb_eps)
    if params.coulomb2 != 0.0:
        tau2 = -params.coulomb2 * math.tanh((omega2 - omega1) / params.coulomb_eps)
        q2 += tau2
        q1 -= tau2  # equal and opposite reaction torque on upper link

    if params.drag_coeff != 0.0:
        r1 = params.effective_r1
        r2 = params.effective_r2
        L1 = params.L1
        c1, s1 = math.cos(theta1), math.sin(theta1)
        c2, s2 = math.cos(theta2), math.sin(theta2)

        # Link 1 reference point (COM or bob)
        vx1 = r1 * c1 * omega1
        vy1 = r1 * s1 * omega1
        speed1 = math.hypot(vx1, vy1)
        fx1 = -params.drag_coeff * speed1 * vx1
        fy1 = -params.drag_coeff * speed1 * vy1
        q1 += fx1 * (r1 * c1) + fy1 * (r1 * s1)

        # Link 2 reference point (COM or bob)
        vx2 = L1 * c1 * omega1 + r2 * c2 * omega2
        vy2 = L1 * s1 * omega1 + r2 * s2 * omega2
        speed2 = math.hypot(vx2, vy2)
        fx2 = -params.drag_coeff * speed2 * vx2
        fy2 = -params.drag_coeff * speed2 * vy2
        q1 += fx2 * (L1 * c1) + fy2 * (L1 * s1)
        q2 += fx2 * (r2 * c2) + fy2 * (r2 * s2)

    return q1, q2


def sympy_derivatives(state: np.ndarray, params: PendulumParameters) -> np.ndarray:
    """Evaluate state derivative [omega1, alpha1, omega2, alpha2] via SymPy oracle."""
    arr = np.asarray(state, dtype=np.float64).reshape(4)
    theta1, omega1, theta2, omega2 = float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])

    oracle = _get_compiled_oracle(params.model_type)
    args = _oracle_args(theta1, omega1, theta2, omega2, params)

    m00, m01, m10, m11 = oracle.mass_func(*args)
    b0, b1 = oracle.rhs_func(*args)

    if params.coulomb1 != 0.0 or params.coulomb2 != 0.0 or params.drag_coeff != 0.0:
        q1_ext, q2_ext = _extra_generalized_torques(theta1, omega1, theta2, omega2, params)
        b0 = float(b0) + q1_ext
        b1 = float(b1) + q2_ext

    mass_mat = np.array([[float(m00), float(m01)], [float(m10), float(m11)]], dtype=np.float64)
    rhs_vec = np.array([float(b0), float(b1)], dtype=np.float64)
    alpha1, alpha2 = np.linalg.solve(mass_mat, rhs_vec)
    return np.array([omega1, float(alpha1), omega2, float(alpha2)], dtype=np.float64)


def sympy_energy(
    state_or_states: np.ndarray,
    params: PendulumParameters,
) -> dict[str, np.ndarray | float]:
    """Compute mechanical energy decomposition from the SymPy Lagrangian oracle."""
    arr = np.asarray(state_or_states, dtype=np.float64)
    is_single = arr.ndim == 1
    states = arr.reshape(1, 4) if is_single else arr
    if states.ndim != 2 or states.shape[1] != 4:
        raise ValueError(f"Expected shape (4,) or (N, 4), got {arr.shape}")

    oracle = _get_compiled_oracle(params.model_type)
    args = _oracle_args(states[:, 0], states[:, 1], states[:, 2], states[:, 3], params)

    n = states.shape[0]
    t_trans = np.broadcast_to(np.asarray(oracle.t_trans_func(*args), dtype=np.float64), (n,)).copy()
    t_rot = np.broadcast_to(np.asarray(oracle.t_rot_func(*args), dtype=np.float64), (n,)).copy()
    v = np.broadcast_to(np.asarray(oracle.v_func(*args), dtype=np.float64), (n,)).copy()
    t_tot = t_trans + t_rot
    total = t_tot + v

    if is_single:
        return {
            "kinetic_trans": float(t_trans[0]),
            "kinetic_rot": float(t_rot[0]),
            "kinetic_total": float(t_tot[0]),
            "potential": float(v[0]),
            "total": float(total[0]),
        }
    return {
        "kinetic_trans": t_trans,
        "kinetic_rot": t_rot,
        "kinetic_total": t_tot,
        "potential": v,
        "total": total,
    }


def static_equilibrium_residual(
    params: PendulumParameters,
    state: np.ndarray | None = None,
) -> float:
    """Return max absolute derivative norm at an equilibrium (default hanging rest)."""
    eq = np.zeros(4, dtype=np.float64) if state is None else np.asarray(state, dtype=np.float64)
    return float(np.max(np.abs(sympy_derivatives(eq, params))))


def normal_mode_frequencies(g: float, L: float) -> tuple[float, float]:
    """Analytical small-angle normal mode frequencies for equal-mass, equal-length point mass.

    Formula: omega^2 = (g / L) * (2 +/- sqrt(2)).

    Returns (omega_slow, omega_fast) in rad/s.
    """
    if g < 0.0 or L <= 0.0:
        raise ValueError(f"Expected g >= 0 and L > 0, got g={g}, L={L}")
    omega_slow = math.sqrt((g / L) * (2.0 - math.sqrt(2.0)))
    omega_fast = math.sqrt((g / L) * (2.0 + math.sqrt(2.0)))
    return omega_slow, omega_fast


def normal_mode_eigenvectors() -> tuple[np.ndarray, np.ndarray]:
    """Return normalized (theta1, theta2) eigenvectors for (slow, fast) modes."""
    slow = np.array([1.0, math.sqrt(2.0)], dtype=np.float64)
    fast = np.array([1.0, -math.sqrt(2.0)], dtype=np.float64)
    return slow / np.linalg.norm(slow), fast / np.linalg.norm(fast)


def normal_mode_trajectory(
    t: np.ndarray,
    params: PendulumParameters,
    mode: str = "slow",
    amplitude: float = 0.02,
) -> np.ndarray:
    """Analytical linearized solution for equal m, L conservative point-mass pendulum."""
    if params.model_type != ModelType.POINT_MASS:
        raise ValueError("Closed-form equal-L normal mode helper requires POINT_MASS model.")
    if not math.isclose(params.m1, params.m2, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError("Closed-form equal-m normal mode formula requires m1 == m2.")
    if not math.isclose(params.L1, params.L2, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError("Closed-form equal-L normal mode formula requires L1 == L2.")

    omega_slow, omega_fast = normal_mode_frequencies(params.g, params.L1)
    if mode == "slow":
        omega = omega_slow
        ratio = math.sqrt(2.0)
    elif mode == "fast":
        omega = omega_fast
        ratio = -math.sqrt(2.0)
    else:
        raise ValueError(f"Unknown mode '{mode}'; expected 'slow' or 'fast'.")

    t_arr = np.asarray(t, dtype=np.float64)
    cos_wt = np.cos(omega * t_arr)
    sin_wt = np.sin(omega * t_arr)
    states = np.empty((t_arr.shape[0], 4), dtype=np.float64)
    states[:, 0] = amplitude * cos_wt
    states[:, 1] = -amplitude * omega * sin_wt
    states[:, 2] = amplitude * ratio * cos_wt
    states[:, 3] = -amplitude * ratio * omega * sin_wt
    return states


def linearized_jacobian(
    params: PendulumParameters,
    state: np.ndarray | None = None,
) -> np.ndarray:
    """Compute the 4x4 state-space Jacobian derived symbolically via SymPy."""
    eq = np.zeros(4, dtype=np.float64) if state is None else np.asarray(state, dtype=np.float64)
    sys_sym = (
        derive_point_mass_symbolic()
        if params.model_type == ModelType.POINT_MASS
        else derive_rigid_body_symbolic()
    )
    s = sys_sym.symbols
    t1, w1, t2, w2 = s["theta1"], s["omega1"], s["theta2"], s["omega2"]
    subs: dict[sp.Symbol, float] = {
        s["m1"]: params.m1,
        s["m2"]: params.m2,
        s["L1"]: params.L1,
        s["L2"]: params.L2,
        s["g"]: params.g,
        s["c1"]: params.c1,
        s["c2"]: params.c2,
    }
    if params.model_type == ModelType.RIGID_BODY:
        subs[s["r1"]] = params.effective_r1
        subs[s["r2"]] = params.effective_r2
        subs[s["I1"]] = params.effective_I1
        subs[s["I2"]] = params.effective_I2

    m_num = sys_sym.mass_matrix.subs(subs)
    b_num = sys_sym.rhs_vector.subs(subs)
    acc = m_num.LUsolve(b_num)
    f_vec = sp.Matrix([w1, acc[0], w2, acc[1]])
    jac_sym = f_vec.jacobian([t1, w1, t2, w2])
    jac_eval = jac_sym.subs({t1: float(eq[0]), w1: float(eq[1]), t2: float(eq[2]), w2: float(eq[3])})
    return np.array(jac_eval.tolist(), dtype=np.float64)


def viscous_dissipation_power(
    state_or_states: np.ndarray,
    params: PendulumParameters,
) -> np.ndarray | float:
    """Exact Rayleigh viscous power dE/dt = -c1*omega1^2 - c2*(omega2 - omega1)^2."""
    arr = np.asarray(state_or_states, dtype=np.float64)
    if arr.ndim == 1:
        w1 = float(arr[1])
        w2 = float(arr[3])
        return -params.c1 * w1 * w1 - params.c2 * (w2 - w1) ** 2
    w1 = arr[:, 1]
    w2 = arr[:, 3]
    return -params.c1 * w1 * w1 - params.c2 * (w2 - w1) ** 2


def viscous_dissipation_integral(
    timestamps: np.ndarray,
    states: np.ndarray,
    params: PendulumParameters,
) -> np.ndarray:
    """Cumulative trapezoidal integral of viscous dissipation power (J)."""
    t = np.asarray(timestamps, dtype=np.float64)
    power = np.asarray(viscous_dissipation_power(states, params), dtype=np.float64)
    cumulative = np.zeros_like(t)
    if t.shape[0] > 1:
        dt = np.diff(t)
        cumulative[1:] = np.cumsum(0.5 * (power[:-1] + power[1:]) * dt)
    return cumulative


# ---------------------------------------------------------------------------
# Independent benchmark dynamical systems for Lyapunov & solver validation
# ---------------------------------------------------------------------------


def harmonic_oscillator_rhs(
    t: float,
    state: np.ndarray,
    omega: float = 1.0,
) -> np.ndarray:
    """1D simple harmonic oscillator: d/dt [x, v] = [v, -omega^2 * x]."""
    del t
    x, v = float(state[0]), float(state[1])
    return np.array([v, -(omega**2) * x], dtype=np.float64)


def harmonic_oscillator_solution(
    t: np.ndarray | float,
    x0: float = 1.0,
    v0: float = 0.0,
    omega: float = 1.0,
) -> np.ndarray:
    """Analytical solution [x(t), v(t)] for the harmonic oscillator."""
    t_arr = np.asarray(t, dtype=np.float64)
    cos_wt = np.cos(omega * t_arr)
    sin_wt = np.sin(omega * t_arr)
    x = x0 * cos_wt + (v0 / omega) * sin_wt
    v = -x0 * omega * sin_wt + v0 * cos_wt
    if np.ndim(t) == 0:
        return np.array([float(x), float(v)], dtype=np.float64)
    return np.stack([x, v], axis=-1)


def harmonic_oscillator_expected_lyapunov() -> tuple[float, float]:
    """Expected Lyapunov spectrum for the conservative harmonic oscillator."""
    return (0.0, 0.0)


def stable_linear_system_rhs(
    t: float,
    state: np.ndarray,
    rates: tuple[float, float] = (-1.0, -2.5),
) -> np.ndarray:
    """Uncoupled stable linear ODE: dx_i/dt = rate_i * x_i (all rates < 0)."""
    del t
    s = np.asarray(state, dtype=np.float64)
    return np.array([rates[0] * s[0], rates[1] * s[1]], dtype=np.float64)


def stable_linear_system_solution(
    t: np.ndarray | float,
    state0: np.ndarray = np.array([1.0, 1.0]),
    rates: tuple[float, float] = (-1.0, -2.5),
) -> np.ndarray:
    """Analytical solution x_i(t) = x_i(0) * exp(rate_i * t)."""
    t_arr = np.asarray(t, dtype=np.float64)
    s0 = np.asarray(state0, dtype=np.float64)
    if np.ndim(t) == 0:
        return np.array([s0[0] * math.exp(rates[0] * float(t_arr)), s0[1] * math.exp(rates[1] * float(t_arr))])
    return np.stack([s0[0] * np.exp(rates[0] * t_arr), s0[1] * np.exp(rates[1] * t_arr)], axis=-1)


def stable_linear_system_expected_lyapunov(
    rates: tuple[float, float] = (-1.0, -2.5),
) -> tuple[float, float]:
    """Expected Lyapunov spectrum sorted descending for the stable linear system."""
    ordered = sorted(float(r) for r in rates)
    return (ordered[-1], ordered[0])


def lorenz_rhs(
    t: float,
    state: np.ndarray,
    sigma: float = 10.0,
    rho: float = 28.0,
    beta: float = 8.0 / 3.0,
) -> np.ndarray:
    """Classic Lorenz-63 chaotic system."""
    del t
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
    """Exact 3x3 Jacobian matrix of the Lorenz-63 vector field."""
    x, y, z = float(state[0]), float(state[1]), float(state[2])
    return np.array(
        [
            [-sigma, sigma, 0.0],
            [rho - z, -1.0, -x],
            [y, x, -beta],
        ],
        dtype=np.float64,
    )


def lorenz_fixed_points(
    sigma: float = 10.0,
    rho: float = 28.0,
    beta: float = 8.0 / 3.0,
) -> tuple[np.ndarray, ...]:
    """Analytical equilibria of the Lorenz-63 system."""
    del sigma
    origin = np.zeros(3, dtype=np.float64)
    if rho <= 1.0:
        return (origin,)
    c = math.sqrt(beta * (rho - 1.0))
    return (
        origin,
        np.array([c, c, rho - 1.0], dtype=np.float64),
        np.array([-c, -c, rho - 1.0], dtype=np.float64),
    )

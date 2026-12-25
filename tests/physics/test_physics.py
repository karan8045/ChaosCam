"""Comprehensive unit and symbolic verification tests for chaoscam.physics."""

from __future__ import annotations

import math

import numpy as np
import pytest
import sympy as sp
from scipy.integrate import solve_ivp

from chaoscam.contracts import EnergyReport, ModelType, PendulumParameters, PhysicalState
from chaoscam.core.exceptions import NumericalInstabilityError
from chaoscam.physics import (
    CompositeComponent,
    aerodynamic_drag_torques,
    build_energy_report,
    compute_composite_link_properties,
    compute_energy,
    coulomb_dissipation_power,
    coulomb_torques,
    derivatives,
    derivatives_batch,
    dissipation_power,
    drag_dissipation_power,
    generalized_forces,
    get_inertial_constants,
    mass_matrix,
    parallel_axis_inertia,
    point_mass,
    rhs_vector,
    rigid_body,
    small_angle_normal_modes,
    state_jacobian_analytic,
    state_jacobian_fd,
    uniform_rod_com,
    uniform_rod_inertia_com,
    uniform_rod_inertia_pivot,
    viscous_dissipation_power,
    viscous_torques,
)


def _sympy_rigid_body_model():
    """Independently derive Model B Euler-Lagrange accelerations and Jacobian via SymPy."""
    t = sp.Symbol("t")
    m1, m2, L1, L2, r1, r2, I1, I2, g = sp.symbols("m1 m2 L1 L2 r1 r2 I1 I2 g", positive=True)
    c1, c2 = sp.symbols("c1 c2", nonnegative=True)
    th1, w1, th2, w2 = sp.symbols("th1 w1 th2 w2", real=True)

    q1 = sp.Function("q1")(t)
    q2 = sp.Function("q2")(t)
    dq1 = sp.diff(q1, t)
    dq2 = sp.diff(q2, t)

    # Kinematics (+Y upward, angles from downward -Y toward +X)
    x1 = r1 * sp.sin(q1)
    y1 = -r1 * sp.cos(q1)
    x2 = L1 * sp.sin(q1) + r2 * sp.sin(q2)
    y2 = -L1 * sp.cos(q1) - r2 * sp.cos(q2)

    vx1, vy1 = sp.diff(x1, t), sp.diff(y1, t)
    vx2, vy2 = sp.diff(x2, t), sp.diff(y2, t)

    T = sp.Rational(1, 2) * (m1 * (vx1**2 + vy1**2) + m2 * (vx2**2 + vy2**2) + I1 * dq1**2 + I2 * dq2**2)
    V = m1 * g * y1 + m2 * g * y2
    Lag = T - V
    Rayleigh = sp.Rational(1, 2) * c1 * dq1**2 + sp.Rational(1, 2) * c2 * (dq2 - dq1) ** 2

    eq1 = sp.diff(sp.diff(Lag, dq1), t) - sp.diff(Lag, q1) + sp.diff(Rayleigh, dq1)
    eq2 = sp.diff(sp.diff(Lag, dq2), t) - sp.diff(Lag, q2) + sp.diff(Rayleigh, dq2)

    ddq1, ddq2 = sp.diff(q1, t, 2), sp.diff(q2, t, 2)
    sol = sp.solve([eq1, eq2], [ddq1, ddq2])

    subs = {q1: th1, dq1: w1, q2: th2, dq2: w2}
    a1_expr = sp.simplify(sol[ddq1].subs(subs))
    a2_expr = sp.simplify(sol[ddq2].subs(subs))
    f_vec = sp.Matrix([w1, a1_expr, w2, a2_expr])
    jac_mat = f_vec.jacobian([th1, w1, th2, w2])

    syms = (th1, w1, th2, w2, m1, m2, L1, L2, r1, r2, I1, I2, g, c1, c2)
    f_num = sp.lambdify(syms, f_vec, "numpy")
    j_num = sp.lambdify(syms, jac_mat, "numpy")
    return f_num, j_num


@pytest.fixture(scope="module")
def sympy_oracle():
    return _sympy_rigid_body_model()


def _sample_params_point_mass() -> PendulumParameters:
    return PendulumParameters(m1=0.35, m2=0.22, L1=0.4, L2=0.3, g=9.80665, model_type=ModelType.POINT_MASS)


def _sample_params_rigid_body() -> PendulumParameters:
    return PendulumParameters(
        m1=0.42,
        m2=0.31,
        L1=0.36,
        L2=0.28,
        r1=0.17,
        r2=0.13,
        I1=0.0045,
        I2=0.0021,
        g=9.80665,
        model_type=ModelType.RIGID_BODY,
    )


def _sample_params_damped_all() -> PendulumParameters:
    return PendulumParameters(
        m1=0.3,
        m2=0.25,
        L1=0.32,
        L2=0.27,
        r1=0.15,
        r2=0.14,
        I1=0.003,
        I2=0.0018,
        g=9.80665,
        c1=0.04,
        c2=0.025,
        coulomb1=0.015,
        coulomb2=0.01,
        coulomb_eps=0.05,
        drag_coeff=0.08,
        model_type=ModelType.RIGID_BODY,
    )


class TestStaticEquilibria:
    @pytest.mark.parametrize("theta1,theta2", [(0.0, 0.0), (math.pi, 0.0), (0.0, math.pi), (math.pi, math.pi)])
    @pytest.mark.parametrize("model_type", [ModelType.POINT_MASS, ModelType.RIGID_BODY])
    def test_equilibria_zero_derivatives(self, theta1: float, theta2: float, model_type: ModelType) -> None:
        params = PendulumParameters(
            m1=0.25,
            m2=0.18,
            L1=0.3,
            L2=0.24,
            c1=0.03,
            c2=0.02,
            coulomb1=0.01,
            coulomb2=0.01,
            drag_coeff=0.05,
            model_type=model_type,
        )
        state = np.array([theta1, 0.0, theta2, 0.0], dtype=np.float64)
        deriv = derivatives(state, params)
        np.testing.assert_allclose(deriv, np.zeros(4), atol=1e-13)


class TestRigidBodyToPointMassLimit:
    def test_exact_reduction_across_all_apis(self) -> None:
        rng = np.random.default_rng(42)
        states = rng.uniform(low=[-np.pi, -6.0, -np.pi, -6.0], high=[np.pi, 6.0, np.pi, 6.0], size=(50, 4))

        p_a = PendulumParameters(
            m1=0.37,
            m2=0.29,
            L1=0.41,
            L2=0.27,
            g=9.80665,
            c1=0.05,
            c2=0.03,
            coulomb1=0.02,
            coulomb2=0.015,
            coulomb_eps=0.04,
            drag_coeff=0.07,
            model_type=ModelType.POINT_MASS,
        )
        p_b = PendulumParameters(
            m1=0.37,
            m2=0.29,
            L1=0.41,
            L2=0.27,
            g=9.80665,
            c1=0.05,
            c2=0.03,
            coulomb1=0.02,
            coulomb2=0.015,
            coulomb_eps=0.04,
            drag_coeff=0.07,
            model_type=ModelType.RIGID_BODY,
            r1=0.41,
            r2=0.27,
            I1=0.0,
            I2=0.0,
        )

        # Constants match identically
        ca = get_inertial_constants(p_a)
        cb = get_inertial_constants(p_b)
        assert ca.A == pytest.approx(cb.A, rel=1e-15)
        assert ca.B == pytest.approx(cb.B, rel=1e-15)
        assert ca.C == pytest.approx(cb.C, rel=1e-15)
        assert ca.G1 == pytest.approx(cb.G1, rel=1e-15)
        assert ca.G2 == pytest.approx(cb.G2, rel=1e-15)

        # Batch derivatives match
        np.testing.assert_allclose(derivatives_batch(states, p_a), derivatives_batch(states, p_b), rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(
            point_mass.derivatives_batch(states, p_a),
            rigid_body.derivatives_batch(states, p_b),
            rtol=1e-14,
            atol=1e-14,
        )

        # Scalar APIs match
        for s in states[:10]:
            np.testing.assert_allclose(mass_matrix(s[0], s[2], p_a), mass_matrix(s[0], s[2], p_b), rtol=1e-14, atol=1e-14)
            np.testing.assert_allclose(rhs_vector(s, p_a), rhs_vector(s, p_b), rtol=1e-14, atol=1e-14)
            np.testing.assert_allclose(derivatives(s, p_a), derivatives(s, p_b), rtol=1e-14, atol=1e-14)
            np.testing.assert_allclose(
                state_jacobian_analytic(s, p_a),
                state_jacobian_analytic(s, p_b),
                rtol=1e-13,
                atol=1e-13,
            )

        # Energy matches identically
        ea = compute_energy(states, p_a)
        eb = compute_energy(states, p_b)
        for key in ("kinetic_trans", "kinetic_rot", "kinetic_total", "potential", "total"):
            np.testing.assert_allclose(ea[key], eb[key], rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(eb["kinetic_rot"], 0.0, atol=0.0)

        # Normal modes match identically
        nma = small_angle_normal_modes(p_a)
        nmb = small_angle_normal_modes(p_b)
        np.testing.assert_allclose(nma.angular_frequencies, nmb.angular_frequencies, rtol=1e-14)
        np.testing.assert_allclose(nma.mode_shapes, nmb.mode_shapes, rtol=1e-14)

    def test_point_mass_ignores_optional_r_I_overrides(self) -> None:
        p_default = PendulumParameters(m1=0.2, m2=0.3, L1=0.5, L2=0.4, model_type=ModelType.POINT_MASS)
        p_override = PendulumParameters(
            m1=0.2, m2=0.3, L1=0.5, L2=0.4, r1=0.1, r2=0.1, I1=0.9, I2=0.9, model_type=ModelType.POINT_MASS
        )
        s = np.array([0.8, -1.2, -0.5, 2.3])
        np.testing.assert_allclose(point_mass.derivatives(s, p_default), point_mass.derivatives(s, p_override), rtol=0, atol=0)


class TestSympyVerificationAndJacobian:
    def test_derivatives_and_jacobian_match_sympy(self, sympy_oracle) -> None:
        f_num, j_num = sympy_oracle
        rng = np.random.default_rng(123)

        cases = [
            _sample_params_point_mass(),
            _sample_params_rigid_body(),
            PendulumParameters(
                m1=0.27,
                m2=0.19,
                L1=0.33,
                L2=0.29,
                r1=0.16,
                r2=0.12,
                I1=0.0028,
                I2=0.0014,
                g=3.72076,
                c1=0.06,
                c2=0.04,
                model_type=ModelType.RIGID_BODY,
            ),
        ]

        for p in cases:
            c = get_inertial_constants(p)
            for _ in range(10):
                s = rng.uniform([-np.pi, -5.0, -np.pi, -5.0], [np.pi, 5.0, np.pi, 5.0])
                args = (s[0], s[1], s[2], s[3], c.m1, c.m2, c.L1, c.L2, c.r1, c.r2, c.I1, c.I2, c.g, p.c1, p.c2)
                f_sym = np.asarray(f_num(*args), dtype=np.float64).reshape(4)
                j_sym = np.asarray(j_num(*args), dtype=np.float64).reshape(4, 4)
                np.testing.assert_allclose(derivatives(s, p), f_sym, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(state_jacobian_analytic(s, p), j_sym, rtol=1e-11, atol=1e-11)

    def test_analytic_jacobian_matches_fd_with_all_friction(self) -> None:
        p = _sample_params_damped_all()
        rng = np.random.default_rng(7)
        for _ in range(15):
            s = rng.uniform([-np.pi, -4.0, -np.pi, -4.0], [np.pi, 4.0, np.pi, 4.0])
            j_an = state_jacobian_analytic(s, p)
            j_fd = state_jacobian_fd(s, p, eps=1e-7)
            np.testing.assert_allclose(j_an, j_fd, rtol=1e-6, atol=1e-6)

        # Zero-velocity edge case (v2 == 0)
        s_zero = np.array([0.5, 0.0, -0.3, 0.0])
        np.testing.assert_allclose(
            state_jacobian_analytic(s_zero, p),
            state_jacobian_fd(s_zero, p, eps=1e-7),
            rtol=1e-6,
            atol=1e-6,
        )


class TestMassMatrixProperties:
    @pytest.mark.parametrize("params_fn", [_sample_params_point_mass, _sample_params_rigid_body])
    def test_symmetry_and_positive_definiteness(self, params_fn) -> None:
        params = params_fn()
        c = get_inertial_constants(params)
        thetas = np.linspace(-np.pi, np.pi, 25)
        for th1 in thetas:
            for th2 in thetas:
                m_mat = mass_matrix(float(th1), float(th2), params)
                assert m_mat.shape == (2, 2)
                np.testing.assert_allclose(m_mat, m_mat.T, atol=0.0)
                eigvals = np.linalg.eigvalsh(m_mat)
                assert np.all(eigvals > 0.0)
                det = float(np.linalg.det(m_mat))
                assert det >= c.min_determinant - 1e-15


class TestEnergyAndDissipation:
    def test_energy_decomposition_and_reference_conventions(self) -> None:
        p_pm = _sample_params_point_mass()
        p_rb = _sample_params_rigid_body()
        s = np.array([1.1, -2.5, -0.7, 3.4])

        # Scalar 1D returns Python floats
        e_pm = compute_energy(s, p_pm, potential_reference="pivot")
        assert all(isinstance(v, float) for v in e_pm.values())
        assert e_pm["kinetic_rot"] == 0.0
        assert e_pm["kinetic_trans"] == pytest.approx(e_pm["kinetic_total"], rel=1e-15)
        assert e_pm["kinetic_total"] + e_pm["potential"] == pytest.approx(e_pm["total"], rel=1e-15)

        # Rigid body has non-zero rotational KE
        e_rb_piv = compute_energy(s, p_rb, potential_reference="pivot")
        e_rb_low = compute_energy(s, p_rb, potential_reference="lowest")
        assert e_rb_piv["kinetic_rot"] > 0.0
        assert e_rb_piv["kinetic_trans"] + e_rb_piv["kinetic_rot"] == pytest.approx(
            e_rb_piv["kinetic_total"], rel=1e-15
        )
        c = get_inertial_constants(p_rb)
        assert e_rb_low["potential"] - e_rb_piv["potential"] == pytest.approx(c.G1 + c.G2, rel=1e-14)
        assert e_rb_low["total"] - e_rb_piv["total"] == pytest.approx(c.G1 + c.G2, rel=1e-14)

        # Lowest reference at rest at bottom has V = 0, E = 0
        e_bottom = compute_energy(np.zeros(4), p_rb, potential_reference="lowest")
        assert e_bottom["potential"] == pytest.approx(0.0, abs=1e-15)
        assert e_bottom["total"] == pytest.approx(0.0, abs=1e-15)

        # Batch 2D returns ndarrays matching scalar
        batch = np.vstack([s, np.zeros(4), np.array([np.pi, 1.0, -np.pi / 2, -2.0])])
        eb = compute_energy(batch, p_rb, potential_reference="pivot")
        for key in ("kinetic_trans", "kinetic_rot", "kinetic_total", "potential", "total"):
            assert isinstance(eb[key], np.ndarray)
            assert eb[key].shape == (3,)
            assert eb[key][0] == pytest.approx(e_rb_piv[key], rel=1e-15)

    def test_instantaneous_power_identities(self) -> None:
        rng = np.random.default_rng(99)
        states = rng.uniform([-np.pi, -6.0, -np.pi, -6.0], [np.pi, 6.0, np.pi, 6.0], size=(40, 4))

        # Pure viscous identity: Q1*w1 + Q2*w2 == -c1*w1^2 - c2*(w2-w1)^2
        c1, c2 = 0.08, 0.05
        p_visc = PendulumParameters(
            m1=0.3, m2=0.2, L1=0.4, L2=0.3, c1=c1, c2=c2, model_type=ModelType.RIGID_BODY
        )
        for s in states:
            th1, w1, th2, w2 = s
            q1, q2 = viscous_torques(w1, w2, c1, c2)
            assert q1 == pytest.approx(-c1 * w1 + c2 * (w2 - w1), rel=1e-15)
            assert q2 == pytest.approx(-c2 * (w2 - w1), rel=1e-15)
            power_direct = q1 * w1 + q2 * w2
            power_expected = -c1 * w1**2 - c2 * (w2 - w1) ** 2
            assert power_direct == pytest.approx(power_expected, rel=1e-15)
            assert dissipation_power(s, p_visc) == pytest.approx(power_expected, rel=1e-15)
            assert viscous_dissipation_power(w1, w2, c1, c2) == pytest.approx(power_expected, rel=1e-15)
            assert power_expected <= 0.0

        # Coulomb + aerodynamic drag identities
        p_all = _sample_params_damped_all()
        c = get_inertial_constants(p_all)
        for s in states:
            th1, w1, th2, w2 = s
            qc1, qc2 = coulomb_torques(w1, w2, p_all.coulomb1, p_all.coulomb2, p_all.coulomb_eps)
            assert qc1 * w1 + qc2 * w2 == pytest.approx(
                coulomb_dissipation_power(w1, w2, p_all.coulomb1, p_all.coulomb2, p_all.coulomb_eps),
                rel=1e-14,
            )
            qd1, qd2 = aerodynamic_drag_torques(th1, w1, th2, w2, c.L1, c.r1, c.r2, p_all.drag_coeff)
            assert qd1 * w1 + qd2 * w2 == pytest.approx(
                drag_dissipation_power(th1, w1, th2, w2, c.L1, c.r1, c.r2, p_all.drag_coeff),
                rel=1e-14,
            )
            q1, q2 = generalized_forces(th1, w1, th2, w2, p_all, r1=c.r1, r2=c.r2)
            assert q1 * w1 + q2 * w2 == pytest.approx(dissipation_power(s, p_all), rel=1e-14)
            assert dissipation_power(s, p_all) <= 1e-15

    def test_viscous_dissipation_rate_along_trajectory(self) -> None:
        p = PendulumParameters(
            m1=0.25,
            m2=0.2,
            L1=0.35,
            L2=0.25,
            r1=0.18,
            r2=0.12,
            I1=0.0026,
            I2=0.0011,
            c1=0.04,
            c2=0.03,
            model_type=ModelType.RIGID_BODY,
        )
        y0 = np.array([1.9, 0.5, 2.4, -0.8])
        t_eval = np.linspace(0.0, 4.0, 2001)
        sol = solve_ivp(lambda _t, y: derivatives(y, p), (0.0, 4.0), y0, method="DOP853", t_eval=t_eval, rtol=1e-11, atol=1e-13)
        assert sol.success
        states = sol.y.T

        report = build_energy_report(t_eval, states, p)
        assert isinstance(report, EnergyReport)
        assert report.expected_dissipation is not None
        assert report.residual_discrepancy is not None
        # Total energy strictly decreases (up to tiny solver tolerance)
        assert report.total[-1] < report.total[0]
        assert np.all(report.expected_dissipation <= 1e-15)
        # Work-energy theorem residual is tiny
        assert float(np.max(np.abs(report.residual_discrepancy))) < 1e-5

        # Direct point-wise check via exact chain rule: dE/dt = grad_E(y) . f(y) == -c1*w1^2 - c2*(w2-w1)^2
        c = get_inertial_constants(p)
        dedt_exact = viscous_dissipation_power(states[:, 1], states[:, 3], p.c1, p.c2)
        dedt_chain = np.empty_like(dedt_exact)
        for i, s in enumerate(states):
            th1, w1, th2, w2 = s
            f = derivatives(s, p)
            sin_d = math.sin(th1 - th2)
            cos_d = math.cos(th1 - th2)
            grad_e = np.array(
                [
                    -c.B * w1 * w2 * sin_d + c.G1 * math.sin(th1),
                    c.A * w1 + c.B * w2 * cos_d,
                    c.B * w1 * w2 * sin_d + c.G2 * math.sin(th2),
                    c.C * w2 + c.B * w1 * cos_d,
                ],
                dtype=np.float64,
            )
            dedt_chain[i] = float(np.dot(grad_e, f))
        np.testing.assert_allclose(dedt_chain, dedt_exact, rtol=1e-13, atol=1e-14)

        # Also check 4th-order central finite difference of E(t) matches exact dissipation rate
        dt = float(t_eval[1] - t_eval[0])
        dedt_fd4 = (
            -report.total[4:]
            + 8.0 * report.total[3:-1]
            - 8.0 * report.total[1:-3]
            + report.total[:-4]
        ) / (12.0 * dt)
        np.testing.assert_allclose(dedt_fd4, dedt_exact[2:-2], rtol=1e-5, atol=1e-5)

    def test_conservative_energy_report_and_single_sample(self) -> None:
        p = _sample_params_point_mass()
        y0 = np.array([1.5, 0.0, 1.5, 0.0])
        t_eval = np.linspace(0.0, 3.0, 301)
        sol = solve_ivp(lambda _t, y: derivatives(y, p), (0.0, 3.0), y0, method="DOP853", t_eval=t_eval, rtol=1e-11, atol=1e-13)
        report = build_energy_report(t_eval, sol.y.T, p)
        assert report.relative_drift < 1e-9
        np.testing.assert_allclose(report.expected_dissipation, 0.0, atol=0.0)
        np.testing.assert_allclose(report.residual_discrepancy, report.total - report.initial_energy, atol=1e-15)

        # Single sample report works gracefully
        single = build_energy_report(np.array([0.0]), y0[np.newaxis, :], p)
        assert single.max_drift == 0.0
        assert single.expected_dissipation is None


class TestSmallAngleNormalModes:
    def test_equal_point_mass_closed_form(self) -> None:
        m, L, g = 0.25, 0.4, 9.80665
        p = PendulumParameters(m1=m, m2=m, L1=L, L2=L, g=g, model_type=ModelType.POINT_MASS)
        nm = small_angle_normal_modes(p)

        w_low_exact = math.sqrt((g / L) * (2.0 - math.sqrt(2.0)))
        w_high_exact = math.sqrt((g / L) * (2.0 + math.sqrt(2.0)))
        np.testing.assert_allclose(nm.angular_frequencies, [w_low_exact, w_high_exact], rtol=1e-13)
        np.testing.assert_allclose(nm.frequencies_hz, nm.angular_frequencies / (2.0 * math.pi), rtol=1e-14)
        np.testing.assert_allclose(nm.periods_s, 2.0 * math.pi / nm.angular_frequencies, rtol=1e-14)

        # Mode amplitude ratios theta2 / theta1 = +sqrt(2), -sqrt(2)
        ratio_low = nm.mode_shapes[1, 0] / nm.mode_shapes[0, 0]
        ratio_high = nm.mode_shapes[1, 1] / nm.mode_shapes[0, 1]
        assert ratio_low == pytest.approx(math.sqrt(2.0), rel=1e-13)
        assert ratio_high == pytest.approx(-math.sqrt(2.0), rel=1e-13)

    def test_orthogonality_and_jacobian_consistency_rigid_body(self) -> None:
        p = _sample_params_rigid_body()
        nm = small_angle_normal_modes(p)
        v = nm.mode_shapes
        # M0-orthogonality
        np.testing.assert_allclose(v.T @ nm.mass_matrix @ v, np.eye(2), atol=1e-13)
        # Generalized eigenproblem residual
        np.testing.assert_allclose(
            nm.stiffness_matrix @ v,
            nm.mass_matrix @ v @ np.diag(nm.angular_frequencies**2),
            atol=1e-13,
        )
        # Linearized state matrix matches analytic Jacobian at equilibrium
        j0 = state_jacobian_analytic(np.zeros(4), p)
        np.testing.assert_allclose(nm.state_matrix, j0, rtol=1e-13, atol=1e-13)
        # State matrix eigenvalues are pure imaginary ±i*omega
        eigs = np.linalg.eigvals(nm.state_matrix)
        np.testing.assert_allclose(np.real(eigs), 0.0, atol=1e-12)
        np.testing.assert_allclose(
            np.sort(np.abs(np.imag(eigs))),
            np.repeat(nm.angular_frequencies, 2),
            rtol=1e-12,
        )

    def test_zero_gravity_modes(self) -> None:
        p = PendulumParameters(m1=0.2, m2=0.2, L1=0.3, L2=0.3, g=0.0)
        nm = small_angle_normal_modes(p)
        np.testing.assert_allclose(nm.angular_frequencies, [0.0, 0.0], atol=1e-15)
        assert np.all(np.isinf(nm.periods_s))


class TestBatchScalarParity:
    @pytest.mark.parametrize("params_fn", [_sample_params_point_mass, _sample_params_damped_all])
    def test_batch_matches_scalar_and_empty(self, params_fn) -> None:
        p = params_fn()
        rng = np.random.default_rng(55)
        states = rng.uniform([-np.pi, -5.0, -np.pi, -5.0], [np.pi, 5.0, np.pi, 5.0], size=(30, 4))

        batch_out = derivatives_batch(states, p)
        scalar_out = np.vstack([derivatives(s, p) for s in states])
        np.testing.assert_allclose(batch_out, scalar_out, rtol=1e-14, atol=1e-14)

        power_batch = dissipation_power(states, p)
        power_scalar = np.array([dissipation_power(s, p) for s in states])
        np.testing.assert_allclose(power_batch, power_scalar, rtol=1e-14, atol=1e-14)

        empty_out = derivatives_batch(np.empty((0, 4)), p)
        assert empty_out.shape == (0, 4)


class TestInertiaHelpers:
    def test_uniform_rod_and_parallel_axis(self) -> None:
        m, L = 0.5, 0.6
        assert uniform_rod_com(L) == pytest.approx(0.3)
        ic = uniform_rod_inertia_com(m, L)
        assert ic == pytest.approx(m * L**2 / 12.0)
        ip = uniform_rod_inertia_pivot(m, L)
        assert ip == pytest.approx(m * L**2 / 3.0)
        assert parallel_axis_inertia(ic, m, 0.5 * L) == pytest.approx(ip, rel=1e-15)

    def test_composite_link_properties(self) -> None:
        # Uniform rod + end bob
        m_rod, L = 0.2, 0.4
        m_bob = 0.3
        rod = CompositeComponent("rod_1", m_rod, 0.5 * L, uniform_rod_inertia_com(m_rod, L))
        bob = CompositeComponent("bob_1", m_bob, L, 0.0)
        m_tot, r_com, i_com = compute_composite_link_properties([rod, bob])
        assert m_tot == pytest.approx(m_rod + m_bob)
        expected_r = (m_rod * 0.5 * L + m_bob * L) / (m_rod + m_bob)
        assert r_com == pytest.approx(expected_r)
        expected_i = (
            uniform_rod_inertia_com(m_rod, L)
            + m_rod * (0.5 * L - expected_r) ** 2
            + m_bob * (L - expected_r) ** 2
        )
        assert i_com == pytest.approx(expected_i, rel=1e-15)

        # Duplicate name raises to prevent double-counting joint hardware
        with pytest.raises(ValueError, match="Duplicate component name"):
            compute_composite_link_properties([rod, CompositeComponent("rod_1", 0.01, L, 0.0)])

        with pytest.raises(ValueError, match="non-empty"):
            compute_composite_link_properties([])


class TestValidationAndErrorHandling:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"m1": 0.0},
            {"m2": -0.1},
            {"L1": 0.0},
            {"L2": -0.2},
            {"g": -9.8},
            {"c1": -0.01},
            {"c2": -0.01},
            {"coulomb1": -0.01},
            {"coulomb_eps": 0.0},
            {"drag_coeff": -0.1},
            {"r1": -0.05},
            {"I1": -0.001},
            {"m1": float("nan")},
            {"L1": float("inf")},
        ],
    )
    def test_invalid_parameters_rejected(self, kwargs) -> None:
        with pytest.raises(ValueError):
            PendulumParameters(**kwargs)

    def test_degenerate_singular_rigid_body_raises(self) -> None:
        # r1 = 0, I1 = 0, I2 = 0 => det(M) = 0 when theta1 == theta2
        p_deg = PendulumParameters(
            m1=0.1,
            m2=0.1,
            L1=0.25,
            L2=0.25,
            r1=0.0,
            r2=0.25,
            I1=0.0,
            I2=0.0,
            model_type=ModelType.RIGID_BODY,
        )
        s = np.array([0.3, 0.1, 0.3, -0.2])
        with pytest.raises(NumericalInstabilityError):
            derivatives(s, p_deg)
        with pytest.raises(NumericalInstabilityError):
            derivatives_batch(s[np.newaxis, :], p_deg)
        with pytest.raises(NumericalInstabilityError):
            state_jacobian_analytic(s, p_deg)
        with pytest.raises(NumericalInstabilityError):
            small_angle_normal_modes(p_deg)

    def test_nonfinite_state_and_bad_shapes(self) -> None:
        p = _sample_params_point_mass()
        with pytest.raises(NumericalInstabilityError):
            derivatives(np.array([0.0, np.nan, 0.0, 0.0]), p)
        with pytest.raises(NumericalInstabilityError):
            derivatives_batch(np.array([[0.0, np.inf, 0.0, 0.0]]), p)
        with pytest.raises(ValueError):
            derivatives(np.zeros(3), p)
        with pytest.raises(ValueError):
            derivatives_batch(np.zeros((5, 3)), p)
        with pytest.raises(ValueError):
            compute_energy(np.zeros(4), p, potential_reference="invalid")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            build_energy_report(np.array([]), np.empty((0, 4)), p)

    def test_physical_state_contract_integration(self) -> None:
        p = _sample_params_rigid_body()
        ps = PhysicalState(timestamp=0.0, theta1=0.5, omega1=-0.2, theta2=1.1, omega2=0.4)
        e = compute_energy(ps.as_array(), p)
        d = derivatives(ps.as_array(), p)
        assert np.isfinite(e["total"])
        assert d.shape == (4,)
        assert np.all(np.isfinite(d))

# ChaosCam — Physical Models Guide

This document describes the physical modeling choices, parameter conventions, and composite rigid-body assembly helpers in [`src/chaoscam/physics/`](../src/chaoscam/physics/).

---

## 1. Model A: Ideal Point-Mass Double Pendulum (`ModelType.POINT_MASS`)

Module: [`src/chaoscam/physics/point_mass.py`](../src/chaoscam/physics/point_mass.py)

**Assumptions:**
- Two massless, inextensible rigid rods of lengths $L_1, L_2$.
- Point masses $m_1, m_2$ concentrated at the distal ends $P_1, P_2$.
- Zero rotational inertia about the bob COMs ($I_1 = I_2 = 0$) and COM distances equal to full link lengths ($r_1 = L_1, r_2 = L_2$).
- Planar motion in a uniform gravitational field $g \ge 0$ along $-Y$.

**When to use:**
- Analytical benchmarks, synthetic verification, textbook chaos studies, and fast parameter sweeps where link rod mass is negligible compared to the bob masses.

**Parameter behavior:**
- `point_mass.py` always uses `r1 = L1`, `r2 = L2`, `I1 = 0`, `I2 = 0`, ignoring any optional `r1, r2, I1, I2` overrides.

---

## 2. Model B: Distributed-Mass Rigid-Body Double Pendulum (`ModelType.RIGID_BODY`)

Module: [`src/chaoscam/physics/rigid_body.py`](../src/chaoscam/physics/rigid_body.py)

**Assumptions:**
- Two rigid links of joint-to-joint lengths $L_1, L_2$ with arbitrary mass distributions.
- Total link masses $m_1, m_2$, proximal-joint-to-COM distances $r_1, r_2$, and moments of inertia $I_1, I_2$ measured **about each link's own COM**.

**Defaults when optional fields are `None`:**
- Uniform slender rod approximation:
  $$r_i = \frac{L_i}{2}, \qquad I_i = \frac{m_i L_i^2}{12}$$

**Exact Point-Mass Limit:**
When explicitly configured with `model_type=ModelType.RIGID_BODY, r1=L1, r2=L2, I1=0.0, I2=0.0`, Model B evaluates the identical $(A, B, C, G_1, G_2)$ constants, mass matrix, RHS, derivatives, Jacobian, and energies as Model A.

**Degenerate Parameter Guard:**
If a user supplies unphysical rigid-body parameters such as $r_1 = 0, I_1 = 0, I_2 = 0$, the mass matrix determinant bound $A C - B^2$ vanishes and the matrix becomes singular when $\cos(\theta_1 - \theta_2) = \pm 1$. Both scalar and batch solvers check positive definiteness and condition number ($\kappa_2 \le 10^{12}$) and raise `NumericalInstabilityError` instead of producing silent `NaN`/`Inf` values.

---

## 3. Building Composite Rigid Links Without Double-Counting

Module: [`src/chaoscam/physics/inertia.py`](../src/chaoscam/physics/inertia.py)

Real physical double pendulums consist of machined bars, bearings, bolts, spacers, and end weights. Use `CompositeComponent` and `compute_composite_link_properties` to compute $(m_i, r_i, I_i)$ via Steiner's parallel-axis theorem:

$$m_{\text{tot}} = \sum_k m_k, \qquad r_{\text{com}} = \frac{\sum_k m_k d_k}{m_{\text{tot}}}, \qquad I_{\text{com}} = \sum_k \left(I_{c,k} + m_k (d_k - r_{\text{com}})^2\right)$$

**Critical physical rule — avoid double-counting joint masses:**
- Bearing races, pivot bolts, spacers, and encoders located at joint $P_1$ belong physically to **either** Link 1 (outer housing rotating with $\theta_1$) **or** Link 2 (inner race/shaft rotating with $\theta_2$), **never both**.
- `compute_composite_link_properties()` enforces unique component names within a single link to catch accidental duplication, and validates non-negative masses/inertias and positive total mass.

---

## 4. Dissipation & Friction Models

Module: [`src/chaoscam/physics/friction.py`](../src/chaoscam/physics/friction.py)

| Mechanism | Parameter(s) | Units | Notes |
|---|---|---|---|
| Upper pivot viscous damping | `c1` | $\text{N}\cdot\text{m}\cdot\text{s}/\text{rad}$ | Models bearing grease/air film at $P_0$ |
| Lower joint viscous damping | `c2` | $\text{N}\cdot\text{m}\cdot\text{s}/\text{rad}$ | Depends strictly on **relative** velocity $\omega_2 - \omega_1$ |
| Regularized Coulomb friction | `coulomb1`, `coulomb2`, `coulomb_eps` | $\text{N}\cdot\text{m}$, $\text{rad/s}$ | Smooth $\tanh(\omega / \epsilon)$ avoids ODE stiffness near zero velocity |
| Quadratic aerodynamic drag | `drag_coeff` | $\text{kg/m}$ | Acts at body COMs with virtual-work torque mapping; equals $\frac{1}{2}\rho C_d A_{\text{proj}}$ for a single body |

When `coulomb1 = coulomb2 = drag_coeff = 0` (viscous-only damping), the energy loss rate obeys the exact identity:
$$\frac{dE}{dt} = -c_1 \omega_1^2 - c_2 (\omega_2 - \omega_1)^2$$

---

## 5. Energy Reporting Conventions

Module: [`src/chaoscam/physics/energy.py`](../src/chaoscam/physics/energy.py)

- `compute_energy(state_or_states, params, potential_reference="pivot")` returns:
  - `kinetic_trans`, `kinetic_rot`, `kinetic_total`, `potential`, `total`
  - Accepts both single state `(4,)` (returns Python `float`s) and trajectory `(N, 4)` (returns `np.ndarray` of shape `(N,)`).
- `build_energy_report(timestamps, states, params, potential_reference="pivot")` returns a `chaoscam.contracts.EnergyReport`:
  - `max_drift = max(|E(t) - E(0)|)`
  - `reference_scale = max(|E(0)|, G1 + G2, 1e-12)` (avoids blow-up when $E(0) \approx 0$)
  - `relative_drift = max_drift / reference_scale`
  - `expected_dissipation[k] = ∫_{t0}^{tk} P(τ) dτ <= 0`
  - `residual_discrepancy = total - (initial_energy + expected_dissipation)`

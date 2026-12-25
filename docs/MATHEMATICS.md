# ChaosCam — Mathematical Formulation

This document derives the exact Lagrangian equations of motion, non-conservative generalized forces, energy balance identities, variational Jacobian, and linearized normal modes implemented in [`src/chaoscam/physics/`](../src/chaoscam/physics/).

All internal quantities strictly use SI units (`s`, `m`, `kg`, `kg·m²`, `rad`, `rad/s`, `rad/s²`, `N·m`, `J`, `W`).

---

## 1. Coordinate System & Kinematics

The physical plane has its origin at the fixed upper pivot $P_0 = (0, 0)$, with $+X$ pointing right and $+Y$ pointing **upward**.

Generalized coordinates are **absolute** angles measured from the downward vertical ($-Y$), positive toward $+X$:
$$\mathbf{q} = \begin{bmatrix} \theta_1 \\ \theta_2 \end{bmatrix}, \qquad \boldsymbol{\omega} = \dot{\mathbf{q}} = \begin{bmatrix} \omega_1 \\ \omega_2 \end{bmatrix}, \qquad \boldsymbol{\alpha} = \ddot{\mathbf{q}} = \begin{bmatrix} \alpha_1 \\ \alpha_2 \end{bmatrix}$$

The canonical 4D state vector order across all ChaosCam modules is:
$$\mathbf{y} = \begin{bmatrix} \theta_1 \\ \omega_1 \\ \theta_2 \\ \omega_2 \end{bmatrix} \in \mathbb{R}^4$$

Define the relative angle $\Delta = \theta_1 - \theta_2$.

### Joint and Center-of-Mass Positions

Let $L_1, L_2$ be the link lengths and $r_1, r_2$ the distances from each link's proximal joint to its center of mass (COM) along the link axis:

$$x_1 = L_1 \sin\theta_1, \qquad y_1 = -L_1 \cos\theta_1$$
$$x_{c1} = r_1 \sin\theta_1, \qquad y_{c1} = -r_1 \cos\theta_1$$
$$x_{c2} = L_1 \sin\theta_1 + r_2 \sin\theta_2, \qquad y_{c2} = -L_1 \cos\theta_1 - r_2 \cos\theta_2$$
$$x_2 = L_1 \sin\theta_1 + L_2 \sin\theta_2, \qquad y_2 = -L_1 \cos\theta_1 - L_2 \cos\theta_2$$

### COM Velocities

$$\dot{x}_{c1} = r_1 \omega_1 \cos\theta_1, \qquad \dot{y}_{c1} = r_1 \omega_1 \sin\theta_1$$
$$v_{c1}^2 = r_1^2 \omega_1^2$$

$$\dot{x}_{c2} = L_1 \omega_1 \cos\theta_1 + r_2 \omega_2 \cos\theta_2, \qquad \dot{y}_{c2} = L_1 \omega_1 \sin\theta_1 + r_2 \omega_2 \sin\theta_2$$
$$v_{c2}^2 = L_1^2 \omega_1^2 + r_2^2 \omega_2^2 + 2 L_1 r_2 \omega_1 \omega_2 \cos\Delta$$

---

## 2. Energy & Inertial Constants

Define the constant inertial and gravitational coefficients:

$$A = m_1 r_1^2 + I_1 + m_2 L_1^2$$
$$B = m_2 L_1 r_2$$
$$C = m_2 r_2^2 + I_2$$
$$G_1 = (m_1 r_1 + m_2 L_1) g$$
$$G_2 = m_2 r_2 g$$

where $I_1, I_2$ are the rotational moments of inertia of links 1 and 2 about their respective centers of mass.

### Kinetic Energy Decomposition

$$T_{\text{trans}} = \frac{1}{2} m_1 v_{c1}^2 + \frac{1}{2} m_2 v_{c2}^2 = \frac{1}{2}\left(m_1 r_1^2 + m_2 L_1^2\right)\omega_1^2 + \frac{1}{2} m_2 r_2^2 \omega_2^2 + B \omega_1 \omega_2 \cos\Delta$$
$$T_{\text{rot}} = \frac{1}{2} I_1 \omega_1^2 + \frac{1}{2} I_2 \omega_2^2$$
$$T = T_{\text{trans}} + T_{\text{rot}} = \frac{1}{2} A \omega_1^2 + \frac{1}{2} C \omega_2^2 + B \omega_1 \omega_2 \cos\Delta$$

### Potential Energy Reference Conventions

ChaosCam supports two zero-reference conventions (selectable via `potential_reference`):

- **`"pivot"` (default):** $V = 0$ on the horizontal plane $y = 0$ through the pivot $P_0$:
  $$V_{\text{pivot}} = m_1 g y_{c1} + m_2 g y_{c2} = -G_1 \cos\theta_1 - G_2 \cos\theta_2$$
- **`"lowest"`:** $V = 0$ at the downward equilibrium $\theta_1 = \theta_2 = 0$:
  $$V_{\text{lowest}} = G_1 (1 - \cos\theta_1) + G_2 (1 - \cos\theta_2)$$

The two conventions differ by the constant $G_1 + G_2$, leaving all equations of motion identical.

---

## 3. Euler–Lagrange Equations

With Lagrangian $\mathcal{L} = T - V$ and generalized non-conservative torques $Q_1, Q_2$:
$$\frac{d}{dt}\left(\frac{\partial \mathcal{L}}{\partial \omega_i}\right) - \frac{\partial \mathcal{L}}{\partial \theta_i} = Q_i, \qquad i \in \{1, 2\}$$

Evaluating each term explicitly:

$$\frac{\partial \mathcal{L}}{\partial \omega_1} = A \omega_1 + B \omega_2 \cos\Delta$$
$$\frac{d}{dt}\left(\frac{\partial \mathcal{L}}{\partial \omega_1}\right) = A \alpha_1 + B \alpha_2 \cos\Delta - B \omega_2 (\omega_1 - \omega_2) \sin\Delta$$
$$\frac{\partial \mathcal{L}}{\partial \theta_1} = -B \omega_1 \omega_2 \sin\Delta - G_1 \sin\theta_1$$

$$\frac{\partial \mathcal{L}}{\partial \omega_2} = C \omega_2 + B \omega_1 \cos\Delta$$
$$\frac{d}{dt}\left(\frac{\partial \mathcal{L}}{\partial \omega_2}\right) = C \alpha_2 + B \alpha_1 \cos\Delta - B \omega_1 (\omega_1 - \omega_2) \sin\Delta$$
$$\frac{\partial \mathcal{L}}{\partial \theta_2} = +B \omega_1 \omega_2 \sin\Delta - G_2 \sin\theta_2$$

Rearranging into the symmetric linear system $M(\mathbf{q})\,\boldsymbol{\alpha} = \mathbf{b}(\mathbf{q}, \boldsymbol{\omega})$:

$$M(\mathbf{q}) = \begin{bmatrix} A & B \cos\Delta \\ B \cos\Delta & C \end{bmatrix}, \qquad
\mathbf{b}(\mathbf{q}, \boldsymbol{\omega}) = \begin{bmatrix}
-B \omega_2^2 \sin\Delta - G_1 \sin\theta_1 + Q_1 \\
+B \omega_1^2 \sin\Delta - G_2 \sin\theta_2 + Q_2
\end{bmatrix}$$

### Positive Definiteness & Conditioning

The determinant of $M(\mathbf{q})$ satisfies:
$$\det M(\mathbf{q}) = A C - B^2 \cos^2\Delta \ge A C - B^2 = (m_1 r_1^2 + I_1)(m_2 r_2^2 + I_2) + m_2 L_1^2 I_2 \ge 0$$

For all non-degenerate physical pendulums, $M(\mathbf{q})$ is symmetric positive definite uniformly over $(\theta_1, \theta_2)$. ChaosCam solves $M\boldsymbol{\alpha} = \mathbf{b}$ via `np.linalg.solve` (never explicit inversion) and raises `NumericalInstabilityError` if $\det M \le 0$ or $\kappa_2(M) > 10^{12}$.

### Exact Reduction of Model B to Model A

Setting $r_1 = L_1$, $r_2 = L_2$, $I_1 = 0$, $I_2 = 0$ yields:
$$A = (m_1 + m_2) L_1^2, \quad B = m_2 L_1 L_2, \quad C = m_2 L_2^2, \quad G_1 = (m_1 + m_2) g L_1, \quad G_2 = m_2 g L_2$$
which is algebraically identical to the ideal point-mass double pendulum (Model A).

---

## 4. Non-Conservative Generalized Forces & Power Balance

### 4.1 Viscous Joint Damping

From the Rayleigh dissipation function with upper pivot coefficient $c_1 \ge 0$ and relative lower joint coefficient $c_2 \ge 0$:
$$\mathcal{R} = \frac{1}{2} c_1 \omega_1^2 + \frac{1}{2} c_2 (\omega_2 - \omega_1)^2$$
$$Q_{1,\text{visc}} = -\frac{\partial \mathcal{R}}{\partial \omega_1} = -c_1 \omega_1 + c_2 (\omega_2 - \omega_1)$$
$$Q_{2,\text{visc}} = -\frac{\partial \mathcal{R}}{\partial \omega_2} = -c_2 (\omega_2 - \omega_1)$$

Exact instantaneous viscous dissipation power:
$$\left.\frac{dE}{dt}\right|_{\text{visc}} = Q_{1,\text{visc}}\omega_1 + Q_{2,\text{visc}}\omega_2 = -c_1 \omega_1^2 - c_2 (\omega_2 - \omega_1)^2 \le 0$$

### 4.2 Regularized Coulomb Friction

Using smooth $\tanh$ regularization with scale $\epsilon = \text{coulomb\_eps} > 0$:
$$Q_{1,\text{coul}} = -\tau_{c1} \tanh\!\left(\frac{\omega_1}{\epsilon}\right) + \tau_{c2} \tanh\!\left(\frac{\omega_2 - \omega_1}{\epsilon}\right)$$
$$Q_{2,\text{coul}} = -\tau_{c2} \tanh\!\left(\frac{\omega_2 - \omega_1}{\epsilon}\right)$$

Instantaneous power:
$$P_{\text{coul}} = -\tau_{c1}\omega_1\tanh\!\left(\frac{\omega_1}{\epsilon}\right) - \tau_{c2}(\omega_2 - \omega_1)\tanh\!\left(\frac{\omega_2 - \omega_1}{\epsilon}\right) \le 0$$

### 4.3 Quadratic Aerodynamic Drag

Applying $\mathbf{F}_i = -k_d \|\mathbf{v}_{ci}\| \mathbf{v}_{ci}$ (with $k_d = \text{drag\_coeff}$ in $\text{kg/m}$) at each body's COM and mapping via virtual work $Q_{j,\text{drag}} = \sum_i \mathbf{F}_i \cdot \frac{\partial \mathbf{r}_{ci}}{\partial \theta_j}$:
$$Q_{1,\text{drag}} = -k_d r_1^3 |\omega_1|\omega_1 - k_d v_{c2}\left(L_1^2 \omega_1 + L_1 r_2 \omega_2 \cos\Delta\right)$$
$$Q_{2,\text{drag}} = -k_d v_{c2}\left(L_1 r_2 \omega_1 \cos\Delta + r_2^2 \omega_2\right)$$

Instantaneous power:
$$P_{\text{drag}} = -k_d \left(v_{c1}^3 + v_{c2}^3\right) \le 0$$

### 4.4 Work–Energy Audit

For any trajectory, total mechanical energy satisfies:
$$E(t) = E(0) + \int_0^t P(\tau)\,d\tau$$
where $P = P_{\text{visc}} + P_{\text{coul}} + P_{\text{drag}} \le 0$. `build_energy_report()` computes `expected_dissipation` as the cumulative trapezoidal integral $\int_{t_0}^{t_k} P(\tau)\,d\tau \le 0$ and `residual_discrepancy` as $E(t) - \left(E(0) + \text{expected\_dissipation}(t)\right)$.

---

## 5. Exact Analytic State Jacobian

For variational Lyapunov spectra and Extended Kalman Filter linearization, we require $J(\mathbf{y}) = \frac{\partial \dot{\mathbf{y}}}{\partial \mathbf{y}} \in \mathbb{R}^{4\times 4}$:
$$J = \begin{bmatrix}
0 & 1 & 0 & 0 \\
\frac{\partial \alpha_1}{\partial \theta_1} & \frac{\partial \alpha_1}{\partial \omega_1} & \frac{\partial \alpha_1}{\partial \theta_2} & \frac{\partial \alpha_1}{\partial \omega_2} \\
0 & 0 & 0 & 1 \\
\frac{\partial \alpha_2}{\partial \theta_1} & \frac{\partial \alpha_2}{\partial \omega_1} & \frac{\partial \alpha_2}{\partial \theta_2} & \frac{\partial \alpha_2}{\partial \omega_2}
\end{bmatrix}$$

Differentiating $M(\mathbf{q})\boldsymbol{\alpha} = \mathbf{b}(\mathbf{y})$ implicitly gives:
$$M(\mathbf{q}) \frac{\partial \boldsymbol{\alpha}}{\partial y_k} = \frac{\partial \mathbf{b}}{\partial y_k} - \frac{\partial M}{\partial y_k} \boldsymbol{\alpha}$$
solved directly with `np.linalg.solve` (for all 4 columns simultaneously).

---

## 6. Small-Angle Normal Modes

Linearizing the conservative system about the downward equilibrium $\theta_1 = \theta_2 = 0$:
$$M_0 \ddot{\boldsymbol{\theta}} + K_0 \boldsymbol{\theta} = \mathbf{0}, \qquad
M_0 = \begin{bmatrix} A & B \\ B & C \end{bmatrix}, \qquad
K_0 = \begin{bmatrix} G_1 & 0 \\ 0 & G_2 \end{bmatrix}$$

Factoring $M_0 = L L^T$ (Cholesky), the symmetric reduced eigenproblem is:
$$\left(L^{-1} K_0 L^{-T}\right) \mathbf{u} = \omega^2 \mathbf{u}, \qquad \mathbf{v} = L^{-T} \mathbf{u}$$

The eigenvectors satisfy the orthogonality relation $\mathbf{v}_i^T M_0 \mathbf{v}_j = \delta_{ij}$. For the special case of equal ideal point masses ($m_1 = m_2 = m$, $L_1 = L_2 = L$), this yields the exact closed-form normal-mode frequencies:
$$\omega_{\pm}^2 = \frac{g}{L}\left(2 \pm \sqrt{2}\right)$$
with mode amplitude ratios $\theta_2 / \theta_1 = +\sqrt{2}$ (in-phase) and $-\sqrt{2}$ (anti-phase).

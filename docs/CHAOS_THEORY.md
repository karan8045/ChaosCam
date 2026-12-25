# Chaos Theory and Nonlinear Dynamics (`CHAOS_THEORY.md`)

Project ChaosCam provides three distinct Lyapunov-exponent estimators alongside exact phase-space, Poincaré-section, recurrence, delay-embedding, butterfly-divergence, and initial-condition map diagnostics. Across all modules, **units are SI** (`s`, `rad`, `rad/s`, `m`, `J`, `s^-1`), the canonical double-pendulum state vector is `[theta1, omega1, theta2, omega2]`, and **positive Lyapunov exponents are never forced**.

---

## 1. Dimensionless State-Space Norm & Divergence Curves

Angles (`rad`) and angular velocities (`rad/s`) carry different physical dimensions. Comparing raw Euclidean norms biases perturbations arbitrarily toward whichever quantity has larger numerical magnitude. ChaosCam defines the dimensionless norm:

$$
\| \Delta y \|_S = \sqrt{ \sum_{i} \left( \frac{\Delta_w y_i}{s_i} \right)^2 }
$$

where for the double pendulum `s = (1, sqrt(g / L1), 1, sqrt(g / L1))` and angular differences at indices `(0, 2)` are wrapped onto `(-pi, pi]` via `wrap_angle` before scaling.

Two-trajectory divergence fitting (`chaoscam.chaos.divergence.fit_exponential_region`) performs ordinary least-squares regression on `ln d(t) = lambda * t + c` over an unsaturated window:
- Negative slopes are reported honestly as `status="decaying"`.
- Near-zero slopes are reported as `status="flat"`.
- Short or saturated curves are flagged as `status="insufficient_data"` or `"saturated"`.

---

## 2. Method A — Benettin Two-Trajectory Largest Lyapunov Exponent

Implemented in `chaoscam.chaos.lyapunov.benettin_largest_lyapunov`.

Given a reference trajectory $y(t)$ and a perturbed trajectory $y_p(t)$ separated initially by $\|y_p(0) - y(0)\|_S = d_0$:

1. Optionally integrate $y(t)$ alone over `transient_time` to settle onto the invariant set / attractor.
2. Repeat for $k = 1, \dots, N$ intervals of duration $\Delta t = \text{renorm\_dt}$:
   - Integrate both $y$ and $y_p$ over $[t_{k-1}, t_k]$ with high-order adaptive integration (`DOP853`, default `rtol=1e-10, atol=1e-12`).
   - Compute the wrapped dimensionless separation $d_{1,k} = \|y_p(t_k) - y(t_k)\|_S$.
   - Accumulate $\ln(d_{1,k} / d_0)$ and update the running estimate:
     $$
     \lambda_1(t_k) = \frac{1}{t_k - t_{\text{start}}} \sum_{j=1}^{k} \ln\!\left(\frac{d_{1,j}}{d_0}\right)
     $$
   - Rescale the perturbed state back onto the sphere of radius $d_0$ along the evolved separation vector:
     $$
     y_p(t_k) \leftarrow y(t_k) + \frac{d_0}{d_{1,k}}\,\Delta_w(y_p(t_k), y(t_k))
     $$
3. Evaluate block-averaged standard errors (to reduce serial autocorrelation) and tail convergence (`tail_std`, `tail_drift`). If the run is cancelled, too short, or still drifting, `status="inconclusive"` and `exponent=None` are returned (with `raw_exponent` preserved in `metadata`).

**Numerical precision trade-off:** $d_0$ must be small enough to stay in the linear tangent regime during $\Delta t$, yet well above the ODE solver tolerance floor (`max(atol, rtol * ||y||_S)`). ChaosCam warns automatically when $d_0 < 50 \times \text{floor}$.

---

## 3. Method B — Variational Equations + Periodic QR Full Spectrum

Implemented in `chaoscam.chaos.variational.variational_lyapunov_spectrum`.

Using the Shimada–Nagashima / Benettin–Galgani–Giorgilli–Strelcyn algorithm, ChaosCam integrates the coupled $(n + n^2)$-dimensional system:

$$
\dot{y} = f(y), \qquad \dot{\Phi} = J(y)\,\Phi, \qquad \Phi(t_0) = I_n
$$

At each interval $\Delta t = \text{qr\_dt}$, compute the QR factorization $\Phi = Q R$ with positive diagonal convention $R_{ii} > 0$, accumulate $\ln R_{ii}$, and reset $\Phi \leftarrow Q$:

$$
\lambda_i = \lim_{T \to \infty} \frac{1}{T} \sum_{k=1}^{K} \ln R_{ii}^{(k)}, \qquad \lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_n
$$

**Physical sanity invariants reported automatically:**
- **Sum of exponents vs. mean divergence:** $\sum_i \lambda_i = \langle \mathrm{tr}\,J(y) \rangle$.
  - For a conservative Hamiltonian double pendulum: $\sum \lambda_i = 0$ and symplectic pairing $\lambda_1 = -\lambda_4$, $\lambda_2 = -\lambda_3 = 0$.
  - For Lorenz-63 ($\sigma=10, \rho=28, \beta=8/3$): $\sum \lambda_i = -(\sigma + 1 + \beta) \approx -13.6667$, $\lambda_1 \approx +0.9056\;\mathrm{s}^{-1}$, $\lambda_2 \approx 0$, $\lambda_3 \approx -14.5723\;\mathrm{s}^{-1}$.
- **Kaplan–Yorke (Lyapunov) dimension:**
  $$
  D_{KY} = j + \frac{\sum_{i=1}^{j} \lambda_i}{|\lambda_{j+1}|}
  $$
  where $j$ is the largest index with $\sum_{i=1}^{j} \lambda_i \ge 0$.

Supports both generic `(rhs, jacobian)` systems (with central finite-difference Jacobian fallback) and the double pendulum via `chaoscam.physics.lagrangian.state_jacobian_analytic`.

---

## 4. Method C — Rosenstein Experimental Time-Series Estimator

Implemented in `chaoscam.chaos.rosenstein.rosenstein_lyapunov`.

Given a single scalar observable $x(t_n)$ (e.g., tracked $\theta_2(t)$ or $x_2(t)$ from video):

1. **Timestamp validation:** enforces strict monotonicity and finiteness; flags high VFR jitter (`std(dt)/median(dt)`).
2. **Delay selection (`chaoscam.nonlinear.embedding`):** first local minimum of Average Mutual Information (AMI), with autocorrelation utilities also provided.
3. **Embedding dimension:** Kennel–Brown–Abarbanel (1992) False Nearest Neighbors (FNN) using both distance-expansion ($R_{\text{tol}} = 15$) and attractor-size ($A_{\text{tol}} = 2$) thresholds.
4. **Theiler window exclusion:** estimates the dominant oscillation period $T_{\text{dom}}$ via Hann-windowed FFT and excludes temporally adjacent neighbors $|i - j| \le W$ with $W \ge \max(\tau, T_{\text{dom}}/\Delta t)$.
5. **Nearest-neighbor divergence tracking:** finds nearest spatial neighbors with `scipy.spatial.cKDTree` and averages:
   $$
   y(k) = \left\langle \ln \| \mathbf{X}_{i+k} - \mathbf{X}_{j+k} \|_2 \right\rangle
   $$
6. **Unsaturated fit & block-bootstrap CI:** skips $k=0$ by default (to avoid single-step noise-floor jumps masquerading as exponential growth), fits the unsaturated window via OLS without forcing positive slope, and computes a 95% CI by block-bootstrapping reference pairs.

### Critical Experimental Pitfalls (Why Positive Slope != Proof of Chaos)

Real double-pendulum video recordings routinely violate ideal ergodic-attractor assumptions:
1. **Dissipation / Nonstationarity:** A physical pendulum loses mechanical energy due to pivot friction and air drag. Its phase-space volume contracts and its amplitude decays steadily. ChaosCam compares the final-quarter and first-quarter RMS amplitudes and flags heavily decaying signals as nonstationary (`status="inconclusive"`).
2. **Measurement Noise:** White or quantization noise inflates initial nearest-neighbor distances at small $k$, producing either a rapid noise-floor jump followed by a flat plateau or erratic oscillations that can fool naive linear fits. High second-difference noise ratios mark results inconclusive.
3. **Finite Data & Periodicity:** Short time series lack sufficient true recurrences outside the Theiler window. Periodic or quasi-periodic signals (such as a noisy sine wave) exhibit flat divergence curves or strong downward fold-backs every period; ChaosCam detects periodic return and low $R^2$ / narrow dynamic range and returns `status="inconclusive"`.
4. **Temporal Correlations:** Standard i.i.d. regression standard errors dramatically underestimate uncertainty along correlated trajectories; ChaosCam reports block-bootstrap confidence intervals and marks results inconclusive whenever the 95% CI overlaps zero.
5. **Scientific Standard:** Even a clean `status="converged"` Rosenstein estimate from a single experimental observable is *consistent with* sensitive dependence on initial conditions, **not standalone proof of deterministic chaos**. Rigorous claims require corroboration against a calibrated physics model (Methods A & B), surrogate-data testing, and Poincaré/recurrence structure.

---

## 5. Butterfly Effect Multi-Scale Divergence

Implemented in `chaoscam.chaos.butterfly.analyze_butterfly_effect`.

Integrates perturbed initial conditions across user-specified scales (default `1e-2` down to `1e-8`), reporting:
- Dimensionless state-space separation curves and log-divergence.
- Physical distal-bob Cartesian separation $\|r_{2,\text{pert}}(t) - r_{2,\text{ref}}(t)\|_2$ in meters.
- Linearly interpolated threshold-crossing divergence time $t_d$.
- Explicit `precision_floor_warning` whenever a perturbation scale is within $100\times$ of $\max(\text{atol}, \text{rtol}\,\|y\|_S, 10\,\varepsilon_{\text{mach}}\,\|y\|_S)$.

---

## 6. Interactive Initial-Condition Chaos Maps (FTLE & Diagnostics)

Implemented in `chaoscam.chaos.chaos_map.generate_chaos_map`.

Scans a 2D grid over initial $(\theta_1, \theta_2)$ conditions with support for:
- `ftle`: Finite-Time Lyapunov Exponent $\frac{1}{T}\ln(d(T)/d_0)$.
- `max_endpoint_sep`: maximum distal-bob separation in meters over $[0, T]$.
- `first_flip_time`: earliest time either link crosses $\pm \pi$ (`NaN` if non-flipping).
- `flip_count`: total number of complete link revolutions across odd multiples of $\pi$.
- `max_ke`: peak total kinetic energy (`J`).
- `energy_loss`: $E(0) - E(T)$ (`J`), useful for damped maps.

Optional **constant-energy slice mode** solves for $\omega_1(\theta_1, \theta_2)$ (with $\omega_2 = 0$) at fixed total energy $E$, masking energetically forbidden cells ($E < V(\theta_1, \theta_2)$) as `NaN`. Supports multi-process execution (`ProcessPoolExecutor`), cooperative cancellation (`threading.Event`), progress callbacks, and SHA-256 keyed `.npz` disk caching.

---

## 7. Exact Poincaré Sections & Recurrence Quantification Analysis

### Poincaré Sections (`chaoscam.nonlinear.poincare`)
Never relies on arbitrary video-frame sampling. For a surface of section $g(y) = 0$ (e.g., $\theta_2 = 0 \pmod{2\pi}$ with $\dot{\theta}_2 > 0$):
- Angular sections monitor $g(t) = \mathrm{wrap\_angle}(\theta(t) - \theta_s)$ and explicitly reject branch-cut discontinuities near $\pm \pi$.
- Linear mode uses exact fractional linear interpolation across adjacent samples.
- Cubic mode uses cubic Hermite interpolation with exact kinematic velocity $\dot{\theta} = \omega$ (or `CubicSpline` for non-angular variables) refined via `scipy.optimize.brentq` to `1e-13`.
- Direct event-driven integration (`integrate_poincare_section`) uses `solve_ivp(..., events=...)` with the branch-cut-free indicator $\sin((\theta - \theta_s)/2) = 0$.

### Recurrence Plots & RQA (`chaoscam.nonlinear.recurrence`)
Constructs the binary matrix $R_{ij} = \Theta(\epsilon - \|x_i - x_j\|)$ with optional wrapped angular metrics and computes (excluding the Theiler band $|i - j| \le W$):
- **RR**: Recurrence Rate
- **DET**: Determinism (fraction of off-Theiler recurrence points on diagonal lines of length $\ge l_{\min}$)
- **L**, **Lmax**, **DIV** ($= 1/L_{\max}$), **ENTR** (Shannon entropy of diagonal line lengths)
- **LAM**: Laminarity (fraction on vertical lines of length $\ge v_{\min}$)
- **TT**: Trapping Time (mean vertical line length $\ge v_{\min}$)

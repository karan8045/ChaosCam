# ChaosCam — Scientific Validation Methodology

## Independence Principle

`src/chaoscam/validation/` is strictly isolated from `src/chaoscam/physics/` for equation derivation and ground-truth generation. Instead, `src/chaoscam/validation/analytical_limits.py` derives both the **point-mass** and **rigid-body** double-pendulum equations of motion directly from first principles using SymPy symbolic Euler–Lagrange differentiation:

$$\frac{d}{dt}\left(\frac{\partial \mathcal{L}}{\partial \dot{q}_i}\right) - \frac{\partial \mathcal{L}}{\partial q_i} + \frac{\partial \mathcal{R}}{\partial \dot{q}_i} = Q_i^{\text{ext}}$$

where:
- Generalized coordinates are absolute angles $q = [\theta_1, \theta_2]^T$ measured from downward vertical ($-Y$), positive toward $+X$ in a physical plane with $+Y$ upward.
- State ordering is immutable across all modules: $[\theta_1, \omega_1, \theta_2, \omega_2]$.
- Rayleigh viscous dissipation function is $\mathcal{R} = \tfrac{1}{2} c_1 \omega_1^2 + \tfrac{1}{2} c_2 (\omega_2 - \omega_1)^2$, yielding exact power balance:
  $$\frac{dE}{dt} = -c_1 \omega_1^2 - c_2 (\omega_2 - \omega_1)^2$$
- Optional regularized Coulomb friction and quadratic aerodynamic drag enter strictly through virtual work generalized torques $Q_i^{\text{ext}}$.
- Mass matrix $M(q)$ and forcing vector $b(q, \dot{q})$ are lambdified to NumPy and solved via `np.linalg.solve` (never explicit inversion).

## Coordinate Mapping

| Plane | `+X` | `+Y` | Pivot |
|---|---|---|---|
| Physical (`m`) | Right | Upward | `(0, 0)` |
| Image (`px`) | Right | Downward | `calibration.pivot_px` |

$$x_1 = L_1 \sin\theta_1, \quad y_1 = -L_1 \cos\theta_1$$
$$x_2 = x_1 + L_2 \sin\theta_2, \quad y_2 = y_1 - L_2 \cos\theta_2$$

## Analytical Oracles & Limit Cases

1. **Static Equilibrium**: $(0, 0, 0, 0)$ and inverted $(\pi, 0, \pi, 0)$ yield zero acceleration to machine precision.
2. **Rigid-Body → Point-Mass Limit**: Symbolically substituting $r_1 = L_1, r_2 = L_2, I_1 = 0, I_2 = 0$ reduces rigid-body $M(q)$, $b(q, \dot{q})$, and $E(q, \dot{q})$ identically to the point-mass system.
3. **Small-Angle Normal Modes** (equal $m, L$, point-mass, conservative):
   $$\omega_\pm^2 = \frac{g}{L}\left(2 \pm \sqrt{2}\right)$$
   with mode shapes $[1, +\sqrt{2}]^T$ (slow, in-phase) and $[1, -\sqrt{2}]^T$ (fast, out-of-phase).
4. **Harmonic Oscillator Oracle**: $\ddot{x} + \omega^2 x = 0$, expected Lyapunov spectrum $(0, 0)$.
5. **Stable Linear System Oracle**: $\dot{x}_i = \lambda_i x_i$ ($\lambda_i < 0$), expected Lyapunov spectrum sorted descending.
6. **Lorenz-63 Benchmark Oracle**: $\sigma = 10, \rho = 28, \beta = 8/3$, analytical fixed points, exact $3\times 3$ Jacobian, phase-space divergence $-(\sigma + 1 + \beta) = -41/3$, reference Lyapunov spectrum $\approx (0.9056, 0.0, -14.5723)\ \text{s}^{-1}$.

## Synthetic Ground-Truth Artifacts

Both `ground_truth.py` and `synthetic_video.py` always mark generated data with `is_synthetic=True`:
- `GroundTruthTrajectory`: integrated via `scipy.integrate.solve_ivp(..., method="DOP853")` using the independent SymPy oracle.
- `generate_synthetic_video(...)`: renders physically consistent MP4/AVI videos (fallback to MJPG/AVI if codec unavailable) with maximally separated OpenCV BGR markers:
  - `P0` (pivot): Blue `(255, 0, 0)`
  - `P1` (middle joint): Green `(0, 255, 0)`
  - `P2` (distal bob): Red `(0, 0, 255)`
- Configurable degradations: Gaussian sensor noise, Gaussian blur, velocity-aligned directional motion blur, temporal/spatial lighting variation, camera shake (true rendered pixel coordinates recorded), frame occlusion (with explicit boolean `occlusion_mask`), and frame drops (with explicit `dropped_frame_indices` and exact kept presentation timestamps).

## Acceptance Test Suite (01–18)

| ID | Check | Status |
|---|---|---|
| 01 | Static equilibrium | Verified by independent oracle (`tests/scientific/test_independent_oracle.py`) |
| 02 | Geometric arm-length constraints | Verified by independent oracle (`tests/scientific/test_independent_oracle.py`) |
| 03 | Energy conservation | Verified by independent oracle (`tests/scientific/test_independent_oracle.py`) |
| 04 | Viscous dissipation power integral | Verified by independent oracle (`tests/scientific/test_independent_oracle.py`) |
| 05 | Small-angle normal modes | Verified by independent oracle (`tests/scientific/test_independent_oracle.py`) |
| 06 | Rigid-body limit | Verified symbolically & numerically (`tests/scientific/test_independent_oracle.py`) |
| 07–18 | Cross-subsystem acceptance tests | Scheduled for Wave D integration once sibling agents complete |

## Running Validation Tests

```bash
pytest tests/scientific/
```

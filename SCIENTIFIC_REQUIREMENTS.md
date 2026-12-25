# CHAOSCAM — Scientific Requirements

1. **SI units everywhere internally** (`s`, `m`, `kg`, `rad`, `rad/s`, `J`, `s^-1`). Conversions to degrees/mm/px happen strictly at UI/export boundaries.
2. **Absolute angles from downward vertical**, positive toward `+X` with physical `+Y` upward.
3. **Two verified Lagrangian models**:
   - Model A: Ideal point-mass double pendulum via linear mass-matrix solve `M(q) q_ddot = b(q, q_dot)`.
   - Model B: Distributed-mass rigid-body double pendulum (`I_i`, `r_i`, `m_i`, `L_i`) reducing identically to Model A when `r1=L1, r2=L2, I1=I2=0`.
4. **Physical dissipation**: Viscous upper pivot `c1`, viscous relative lower joint `c2`, optional regularized Coulomb friction, optional aerodynamic drag. Must satisfy `dE/dt = -c1*omega1^2 - c2*(omega2 - omega1)^2` for viscous-only damping.
5. **No naive Euler as primary solver**: Provide RK4, adaptive RK45, DOP853 (reference), and implicit midpoint (symplectic-style geometric solver).
6. **Tracking transparency**: Every sample labeled (`MEASURED`, `ESTIMATED`, `MISSING`, `INTERPOLATED`, `SYNTHETIC`). Geometric arm-length checks flag outliers.
7. **Zero future leakage**: Forecasts are frozen at origin timestamp; causal estimators never read `t > t_origin`.
8. **Honest chaos claims**: Benettin two-trajectory, variational QR spectrum, and Rosenstein experimental estimator never force positive Lyapunov exponents. Inconclusive / noisy / decaying data is labeled appropriately.
9. **Independent validation**: `validation/` derives equations independently (SymPy / analytical limits / linear harmonic oscillator / Lorenz benchmark) and runs acceptance tests 01–18.
10. **Local-only operation**: Zero cloud APIs, zero runtime AI agents, zero mandatory auth, runs on Apple Silicon macOS, Windows, and Linux.

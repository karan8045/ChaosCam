# CHAOSCAM — Validation Plan (`VALIDATION_PLAN.md`)

All 18 scientific acceptance tests are implemented in `tests/scientific/` and `src/chaoscam/validation/` and executed via `pytest` and `python -m chaoscam validate`:

1. **TEST 01 — Static Equilibrium**: `(0, 0, 0, 0)` stays at rest to machine precision over 10 s.
2. **TEST 02 — Geometric Constraints**: Arm lengths `L1, L2` constant to `< 1e-12 m` throughout integration.
3. **TEST 03 — Energy Conservation**: Conservative DOP853 drift `< 1e-9 J` over 20 s; convergence verified across step sizes for RK4/implicit midpoint.
4. **TEST 04 — Damping**: Viscous dissipation integral matches `E(t) - E(0)` within numerical tolerance.
5. **TEST 05 — Small-Angle Normal Modes**: Equal `m, L` frequencies match `sqrt((g/L)*(2 ± sqrt(2)))` within `< 0.5%`.
6. **TEST 06 — Rigid-Body Limit**: `r1=L1, r2=L2, I1=I2=0` matches point-mass derivatives to `< 1e-13`.
7. **TEST 07 — Time Reversal**: Conservative short-duration forward + velocity flip + forward returns within tight tolerance.
8. **TEST 08 — Tracking Accuracy**: Clean synthetic video median marker error `< 1.0 px` (actual error reported).
9. **TEST 09 — Angular Wrapping**: Continuous velocity recovery across `±pi` crossing with zero spike artifacts.
10. **TEST 10 — Forecast Integrity**: Immutability and zero-future-leakage verification; retrospective flag enforcement.
11. **TEST 11 — Lyapunov Validation**: Stable linear system (`lambda < 0`), harmonic oscillator (`lambda ≈ 0`), Lorenz system (`lambda1 ≈ 0.9056`), and conservative double pendulum pairing check.
12. **TEST 12 — Nonchaotic Negative Control**: Periodic small-angle double pendulum and noisy sine wave do NOT get falsely flagged as strongly chaotic.
13. **TEST 13 — Dropped Frames**: Timestamp-aware velocity and state reconstruction under 15–30% dropped frames.
14. **TEST 14 — Missing Markers**: Occlusion produces `MISSING` status, never silently fabricated `MEASURED` coordinates.
15. **TEST 15 — Solver Agreement**: Short-time RK4, RK45, DOP853, implicit midpoint agree closely.
16. **TEST 16 — Parameter Recovery**: Synthetic noisy trajectory recovers `c1, c2` / `L1` with reported error and covariance.
17. **TEST 17 — Save and Reload**: Full round-trip via SQLite/JSON/HDF5 preserves reproducibility.
18. **TEST 18 — Performance Benchmarks**: Measured throughput for tracking, DOP853 integration, vectorized ensemble, forecast latency, and memory usage.

# CHAOSCAM — Architecture Specification

## Coordinate & Unit Conventions (Immutable Across All Modules)
| Quantity | Unit | Convention |
|---|---|---|
| Time `t` | seconds (`s`) | Monotonic acquisition time for live, presentation timestamps for video |
| Length / Position | meters (`m`) | Physical plane: `+X` right, `+Y` **upward**. Image plane: `+X` right, `+Y` **downward** |
| Mass | kilograms (`kg`) | SI |
| Inertia | `kg·m^2` | About link center of mass |
| Angles `theta1, theta2` | radians (`rad`) | **Absolute** angles measured from downward vertical (`-Y`), positive toward `+X` |
| Angular velocity `omega1, omega2` | `rad/s` | Time derivative of unwrapped angles |
| Angular acceleration `alpha1, alpha2` | `rad/s^2` | Second derivative |
| Gravity `g` | `m/s^2` | Positive magnitude (Earth default `9.80665`) |
| Viscous damping `c1, c2` | `N·m·s/rad` | Upper pivot `c1`, relative lower joint `c2` |
| Energy `T, V, E` | joules (`J`) | `V = 0` at horizontal pivot plane (`y = 0`) |
| Lyapunov exponent `lambda` | `s^-1` | Inverse seconds |

## Kinematic Mapping
```text
x1 = L1 * sin(theta1)
y1 = -L1 * cos(theta1)
x2 = x1 + L2 * sin(theta2)
y2 = y1 - L2 * cos(theta2)

theta1 = atan2(x1 - x0, -(y1 - y0))
theta2 = atan2(x2 - x1, -(y2 - y1))
```

## State Vector Order
```text
state = [theta1, omega1, theta2, omega2]  # shape (4,), float64
```
All physics RHS functions, solvers, EKF/UKF filters, Lyapunov routines, and forecasters strictly use this ordering.

## Architectural Layers
```text
contracts/  (pure immutable dataclasses & enums — zero heavy deps)
core/       (config, events, logging, workers, exceptions)
   ↓
capture/ → vision/ → tracking/ → calibration/
   ↓                                ↓
physics/ ← solvers/ ← simulation/   estimation/ → identification/
   ↓                       ↓             ↓
chaos/  nonlinear/      prediction/ (immutable forecasts + horizon)
   ↓                       ↓
validation/ (independent derivations, synthetic ground truth, benchmarks)
   ↓
storage/ (SQLite, JSON, HDF5, NPZ)   export/ (CSV, PNG, SVG, PDF, MP4)
   ↓
visualization/ (QPainter, PyQtGraph, Matplotlib renderers)
   ↓
ui/ (PySide6 dark laboratory desktop app)
   ↓
application/ (controller, lifecycle, CLI in __main__.py)
```

## Scientific Integrity Guarantees
1. **Measured vs Estimated vs Predicted vs Missing**: Every observation sample carries a `SampleStatus` (`MEASURED`, `ESTIMATED`, `MISSING`, `INTERPOLATED`, `SYNTHETIC`). Missing markers are never silently replaced with simulated positions.
2. **No Future Leakage**: `Forecast` objects are frozen at `origin_time` (`frozen=True` or deep-copied arrays) and contain only state/parameter information available at or before `origin_time`. Retrospective computations are explicitly marked `is_retrospective=True`.
3. **Separate Modes**: Assimilated Digital Twin (continuously updated by EKF/observations) is strictly separated from Open-Loop Forecast (frozen state integrated independently).
4. **Honest Chaos Diagnostics**: Positive Lyapunov exponents are never forced. Inconclusive results from noisy/short/decaying signals return `status="inconclusive"`.
5. **Independent Validation**: `src/chaoscam/validation/` uses its own SymPy-derived / independent equations rather than importing `src/chaoscam/physics/` as the sole oracle.

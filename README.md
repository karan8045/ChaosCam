<div align="center">

# CHAOSCAM

**Predict When Motion Becomes Unpredictable**

*“How far into the future can physics see?”*

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-00E5FF?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PySide6](https://img.shields.io/badge/UI-PySide6%20%7C%20PyQtGraph-F8C555?style=flat-square)](https://doc.qt.io/qtforpython-6/)
[![License: MIT](https://img.shields.io/badge/license-MIT-30D99A?style=flat-square)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-170%20passed-30D99A?style=flat-square)](#verification--test-results)

A complete, local-first computational physics desktop instrument that observes a physical double pendulum via computer vision, reconstructs its dynamical state, synchronizes Lagrangian differential-equation models, issues immutable open-loop forecasts, and investigates deterministic chaos.

</div>

---

## Screenshots

| Interactive Physics Simulation | Butterfly Effect Ensemble (48 members) |
|---|---|
| ![Interactive Simulation](tests/ui/screenshots/main_simulation.png) | ![Butterfly Effect](tests/ui/screenshots/butterfly_effect.png) |

| Finite-Time Lyapunov Exponent Map | Laboratory Dashboard |
|---|---|
| ![Chaos Map](tests/ui/screenshots/chaos_map.png) | ![Dashboard](tests/ui/screenshots/dashboard.png) |

---

## Core Scientific Capabilities

- **Dual Lagrangian Physics Engine** (`src/chaoscam/physics/`)
  - **Model A**: Ideal point-mass double pendulum solved via `M(q) q̈ = b(q, q̇)` using `np.linalg.solve` (never explicit inversion).
  - **Model B**: Distributed-mass rigid-body double pendulum (`m_i, L_i, r_i, I_i`) reducing identically to Model A when `r₁=L₁, r₂=L₂, I₁=I₂=0`.
  - Viscous pivot & relative joint damping (`dE/dt = -c₁ω₁² - c₂(ω₂-ω₁)²`), `tanh`-regularized Coulomb friction, quadratic aerodynamic drag, analytic state Jacobian, and small-angle normal modes.
- **Computer Vision & Marker Tracking** (`capture/`, `vision/`, `tracking/`)
  - Live webcam / USB camera / video file (MP4, MOV, AVI, MKV, WebM) / image sequence acquisition with monotonic & presentation timestamps and slow-motion support.
  - HSV wrap-around red/green/blue marker detection, click-to-calibrate color range estimation, subpixel contrast-weighted centroiding, Kalman prediction gating, Lucas–Kanade optical flow fallback, and geometric arm-length validation.
  - Explicit sample provenance (`MEASURED`, `ESTIMATED`, `MISSING`, `INTERPOLATED`, `SYNTHETIC`) — missing markers are never silently fabricated.
- **Spatial Calibration & Guided Experiments** (`calibration/`, `experiments/`, `printable/`)
  - Manual reference ruler, known arm-length calibration, 4-point planar homography (`+Y down` image → `+Y up` physics), and OpenCV checkerboard / ChArUco intrinsics.
  - Ready-to-print tracking markers (`P0` blue, `P1` green, `P2` red), 10 cm calibration ruler, and 4-point perspective sheet in [`printable/`](printable/).
  - Guided Experiments **A–J** plus **The Arrow of Time** (reverse-time experiment).
- **Numerical Solvers & Vectorized Simulation** (`solvers/`, `simulation/`)
  - Classical `RK4`, adaptive `RK45`, high-accuracy `DOP853` reference solver (20 s energy drift `< 1e-9 J`), and symplectic time-reversible `IMPLICIT_MIDPOINT` (`3.272e-14` forward/backward round-trip symmetry).
  - Vectorized `EnsembleSimulator` supporting 2 to 1,000+ simultaneous pendulums.
- **Immutable Open-Loop Prediction & The Predictability Horizon** (`estimation/`, `prediction/`, `identification/`)
  - Timestamp-aware unwrapped angle reconstruction, causal backward differences, offline-labeled Savitzky–Golay, local polynomial regression, causal EKF & UKF.
  - Read-only `Forecast` objects with zero future leakage and SHA-256 append-only `ForecastArchive`.
  - Predictability Horizon estimation (first/sustained crossing rules + guarded theoretical `(1/λ)·ln(tol/err₀)` approximation).
  - Bounded `soft_l1` nonlinear least-squares parameter/damping estimation with SVD identifiability analysis.
- **Chaos Theory & Nonlinear Dynamics** (`chaos/`, `nonlinear/`)
  - **Method A**: Benettin two-trajectory largest Lyapunov exponent.
  - **Method B**: Tangent-space variational equations + periodic QR decomposition for the full Lyapunov spectrum (Lorenz-63 verified `[0.9017, -0.0061, -14.5623]`, trace `-13.6667 = -41/3`).
  - **Method C**: Experimental Rosenstein estimator with AMI delay, FNN dimension, Theiler window, block-bootstrap CI, and honest `status="inconclusive"` handling on noisy/short/decaying signals.
  - Interactive FTLE Chaos Map generator, exact event-interpolated Poincaré sections, delay-coordinate embedding, and Recurrence Quantification Analysis (RR, DET, LAM).
- **Scientific Storage, Exports & 22-Section PDF Reports** (`storage/`, `export/`)
  - SQLite experiment registry, SHA-256-verified directory bundles, strict RFC-8259 JSON, gzip HDF5, and NPZ archives.
  - Unit-labeled CSV / Excel-CSV / TSV, dark-theme Matplotlib PNG/SVG figures, OpenCV side-by-side MP4 video export, and ReportLab 22-section publication-style PDF reports.

---

## Multi-Agent Delivery Matrix

ChaosCam was architected and implemented by 10 specialized engineering agents with strict module ownership and parallel wave execution:

| Feature Area | Responsible Agent | Status | Verification Method | Test Results |
|---|---|---|---|---|
| Architecture, contracts, core, controller, CLI | Agent 01 — Principal Architect | `INTEGRATED` | `tests/integration/`, CLI smoke tests | `2/2` passed |
| Capture, vision, subpixel tracking, optical flow | Agent 02 — CV & Tracking | `INTEGRATED` | `tests/vision/` | `22/22` passed |
| Lagrangian physics (Models A & B), friction, energy | Agent 03 — Computational Physicist | `INTEGRATED` | `tests/physics/` + SymPy oracle cross-check | `42/42` passed |
| RK4, RK45, DOP853, Implicit Midpoint, ensemble | Agent 04 — Numerical Methods | `INTEGRATED` | `tests/simulation/` | `21/21` passed |
| Benettin, QR variational, Rosenstein, chaos map, Poincaré | Agent 05 — Chaos Theory | `INTEGRATED` | `tests/chaos/` | `21/21` passed |
| EKF/UKF, immutable Forecaster, horizon, parameter ID | Agent 06 — State Estimation & Prediction | `INTEGRATED` | `tests/prediction/` | `13/13` passed |
| Visualization & PySide6 dark laboratory desktop UI | Agent 07 — Visualization & UI | `INTEGRATED` | `QT_QPA_PLATFORM=offscreen pytest tests/ui/` + visual inspection | `3/3` passed |
| Calibration, homography, printable markers, Experiments A–J | Agent 08 — Calibration & Experiments | `INTEGRATED` | `tests/calibration/` + generated PDF/SVG/PNG | `12/12` passed |
| Independent SymPy oracle, synthetic video, benchmarks | Agent 09 — Independent Validation | `INTEGRATED` | `tests/scientific/` + live benchmarks | `13/13` passed |
| SQLite/JSON/HDF5/NPZ, CSV/MP4/PNG/PDF, scripts, packaging | Agent 10 — Data, Reporting & Release | `INTEGRATED` | `tests/storage/`, `tests/export/` | `21/21` passed |

**Total automated test suite: `170 passed` (0 failed).**

---

## Quick Start

### Installation

```bash
git clone https://github.com/karan8045/ChaosCam.git
cd ChaosCam
./scripts/install.sh --dev
```

Or install manually with Python 3.11+:

```bash
python3 -m pip install -e ".[dev]"
```

### Launch Desktop Application

```bash
python3 -m chaoscam
```

### Command-Line Research Interface

```bash
# Integrate a trajectory and export CSV
python3 -m chaoscam simulate --theta1-deg 120 --theta2-deg 80 --duration 20 --output simulation.csv

# Full video analysis pipeline (CV tracking -> EKF -> forecast -> energy -> Lyapunov -> PDF report)
python3 -m chaoscam analyze experiment.mp4 --calibration calibration.json --output results/

# Butterfly effect ensemble
python3 -m chaoscam butterfly --perturbation 0.000001 --count 100 --duration 15

# Lyapunov spectrum via tangent-space QR decomposition
python3 -m chaoscam lyapunov --method variational --duration 60 --output lyapunov.csv

# FTLE initial-condition chaos map
python3 -m chaoscam chaos-map --resolution 64 --duration 10 --output chaos_map.png

# Run scientific validation & live benchmarks
python3 -m chaoscam validate
python3 -m chaoscam benchmark
```

### Run Tests

```bash
QT_QPA_PLATFORM=offscreen pytest -v
```

---

## Live Measured Benchmarks

Measured on **macOS 27.3.1 (`arm64`, Apple M5)**, Python `3.14.6`, NumPy `2.5.4`, SciPy `1.16.2`, OpenCV `5.0.0`:

| Benchmark | Status | Elapsed (ms) | Peak Memory (KB) | Key Throughput / Detail |
|---|---|---:|---:|---|
| `oracle_derivatives` | `ok` | 39.22 | 1.4 | **50,998 evals/s** |
| `oracle_dop853` | `ok` | 472.42 | 477.6 | **21.2× realtime** |
| `synthetic_video_generation` | `ok` | 76.74 | 2767.9 | **781.9 FPS** (640×480) |
| `physics_derivatives` | `ok` | 409.89 | 2.9 | **24,397 evals/s** |
| `dop853_solver` | `ok` | 849.76 | 1553.4 | **11.8× realtime** |
| `ensemble_integration` | `ok` | 762.29 | 88.9 | **167,916 member-steps/s** |
| `tracking_throughput` | `ok` | 144.85 | 5412.1 | **414.2 FPS** (640×480) |
| `forecast_latency` | `ok` | 185.09 | 103.0 | 301 samples (3.0 s horizon) |

---

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) & [INTERFACES.md](INTERFACES.md) — system design & shared contracts
- [docs/MATHEMATICS.md](docs/MATHEMATICS.md) & [docs/PHYSICAL_MODELS.md](docs/PHYSICAL_MODELS.md) — Euler–Lagrange derivations & inertial modeling
- [docs/CHAOS_THEORY.md](docs/CHAOS_THEORY.md) — Benettin, variational QR, Rosenstein pitfalls, Poincaré sections
- [docs/BUILD_PENDULUM.md](docs/BUILD_PENDULUM.md) — Design A (low-cost) & Design B (precision) physical build guide
- [docs/CALIBRATION.md](docs/CALIBRATION.md) — Spatial calibration & printable marker instructions
- [docs/VALIDATION.md](docs/VALIDATION.md) & [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Scientific acceptance methodology & live metrics
- [docs/INSTALLATION.md](docs/INSTALLATION.md) & [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) — Setup & debugging

## Known Limitations & Hardware Verification Checklist

- Physical webcam capture was not executed against live hardware in the automated CI environment; the full OpenCV tracking, EKF, forecasting, and reporting pipeline was verified end-to-end on physically consistent synthetic videos with sensor noise and occlusions.
- Single-camera tracking assumes strictly planar motion perpendicular to the optical axis; significant out-of-plane swing requires multi-camera geometry (interface ready).
- A freely decaying physical double pendulum is nonstationary — its asymptotic Lyapunov exponent is not assumed positive.
- Optional ML comparison module (Section 24) is intentionally omitted from default dependencies so the core scientific instrument stays lightweight and local-only.

## License

[MIT](LICENSE)

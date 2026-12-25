# CHAOSCAM — Architectural Decisions Log

## ADR-001: Python 3.14 Compatibility & Dependency Set
- Host environment runs macOS Apple Silicon (M5, `arm64`) with Python 3.14.6.
- All required packages (`numpy`, `scipy`, `sympy`, `opencv-python`, `scikit-image`, `PySide6-Essentials`, `PySide6-Addons`, `pyqtgraph`, `matplotlib`, `pandas`, `reportlab`, `h5py`, `pytest`, `pytest-qt`, `hypothesis`) have native arm64 binary wheels.
- `PySide6-Essentials` + `PySide6-Addons` used instead of full `PySide6` bundle to avoid unnecessary WebEngine download (~300 MB).

## ADR-002: Strictly Typed Contracts Layer
- `src/chaoscam/contracts/` depends only on Python stdlib + NumPy so all 10 agents can share contracts without circular imports or GUI/CV dependencies.

## ADR-003: Mass-Matrix Linear Solve
- Use `np.linalg.solve` (and closed-form 2×2 Cramer's rule in vectorized batch mode with conditioning check) rather than explicitly inverting `M(q)`.

## ADR-004: Independent Scientific Validation
- `src/chaoscam/validation/analytical_limits.py` derives point-mass and rigid-body EOMs independently via SymPy Euler-Lagrange differentiation to cross-verify `src/chaoscam/physics/`.

## ADR-005: Multi-Agent Execution via Subagents with Strict Ownership
- Antigravity `define_subagent` and `invoke_subagent` are used to run specialized agents 02–10 in coordinated parallel waves with disjoint file ownership, while Agent 01 orchestrates, integrates, and verifies everything.

## ADR-006: Headless-Safe Desktop UI
- PySide6 UI works both interactively on macOS/Windows/Linux and under `QT_QPA_PLATFORM=offscreen` for automated `pytest-qt` verification and visual screenshot capture.

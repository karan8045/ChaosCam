# ChaosCam Installation Guide

ChaosCam runs completely locally with zero cloud APIs or mandatory accounts.

## System Requirements

- **Python**: 3.11 or newer
- **Operating Systems**: macOS (Apple Silicon or Intel), Linux (x86_64/arm64), Windows 10/11
- **RAM**: 4 GB minimum (8 GB+ recommended for high-FPS video tracking and MP4 export)
- **Camera**: Optional USB/built-in webcam for live physical experiments (synthetic benchmarks and recorded video files require no camera)

## Quick Install (macOS / Linux)

```bash
chmod +x scripts/install.sh scripts/run.sh
./scripts/install.sh --dev
```

Options for `scripts/install.sh`:
- `--dev` — installs development/testing dependencies (`pytest`, `pytest-qt`, `hypothesis`)
- `--no-venv` — installs into the active Python environment instead of creating `.venv`
- `--python /path/to/python3` — selects a specific Python 3.11+ interpreter

Launch ChaosCam:

```bash
./scripts/run.sh
```

## Manual Install (All Platforms including Windows)

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip setuptools wheel
pip install -e ".[dev]"
```

Run ChaosCam:

```bash
python -m chaoscam
```

## Dependencies Overview

Core runtime dependencies (from `pyproject.toml`):
- Numerical/physics: `numpy`, `scipy`, `sympy`
- Vision/video: `opencv-python`, `scikit-image`
- Desktop UI & live plotting: `PySide6-Essentials`, `pyqtgraph`, `matplotlib`
- Data persistence & reporting: `pandas`, `h5py`, `reportlab`

Optional extras:
- `.[dev]` — `pytest`, `pytest-qt`, `hypothesis`
- `.[video]` — `av` (PyAV)
- `.[packaging]` — `pyinstaller`

## macOS Camera Permission

When using live camera capture for the first time on macOS, grant access under:
**System Settings → Privacy & Security → Camera** for your terminal or the packaged `ChaosCam.app`.

## Verifying the Installation

```bash
pytest tests/storage/ tests/export/
```

To verify all core imports without launching the GUI:

```bash
python -c "import chaoscam, h5py, cv2, matplotlib, pandas, reportlab; print(chaoscam.__version__)"
```

## Building a Standalone Desktop Bundle

```bash
pip install -e ".[packaging]"
pyinstaller packaging/chaoscam.spec
```

Outputs are written to `dist/ChaosCam/` (and `dist/ChaosCam.app` on macOS).

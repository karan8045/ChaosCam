#!/usr/bin/env bash
set -euo pipefail

# ChaosCam installation script (macOS / Linux)
# Usage:
#   ./scripts/install.sh [--dev] [--no-venv] [--python python3]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${VENV_DIR:-${PROJECT_ROOT}/.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
INSTALL_DEV=0
USE_VENV=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dev)
      INSTALL_DEV=1
      shift
      ;;
    --no-venv)
      USE_VENV=0
      shift
      ;;
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 [--dev] [--no-venv] [--python PYTHON_BIN]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Error: Python interpreter '${PYTHON_BIN}' not found on PATH." >&2
  exit 1
fi

"${PYTHON_BIN}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' || {
  echo "Error: ChaosCam requires Python 3.11 or newer." >&2
  "${PYTHON_BIN}" --version >&2
  exit 1
}

echo "[ChaosCam] Project root: ${PROJECT_ROOT}"
echo "[ChaosCam] Python: $("${PYTHON_BIN}" --version)"

if [[ "${USE_VENV}" -eq 1 ]]; then
  if [[ ! -d "${VENV_DIR}" ]]; then
    echo "[ChaosCam] Creating virtual environment at ${VENV_DIR}"
    "${PYTHON_BIN}" -m venv "${VENV_DIR}"
  else
    echo "[ChaosCam] Using existing virtual environment at ${VENV_DIR}"
  fi
  # shellcheck disable=SC1091
  source "${VENV_DIR}/bin/activate"
  PIP_PYTHON="${VENV_DIR}/bin/python"
else
  PIP_PYTHON="${PYTHON_BIN}"
fi

echo "[ChaosCam] Upgrading pip, setuptools, and wheel..."
"${PIP_PYTHON}" -m pip install --upgrade pip setuptools wheel

if [[ "${INSTALL_DEV}" -eq 1 ]]; then
  echo "[ChaosCam] Installing ChaosCam with development dependencies..."
  "${PIP_PYTHON}" -m pip install -e "${PROJECT_ROOT}[dev]"
else
  echo "[ChaosCam] Installing ChaosCam..."
  "${PIP_PYTHON}" -m pip install -e "${PROJECT_ROOT}"
fi

echo "[ChaosCam] Verifying core imports..."
"${PIP_PYTHON}" -c "
import chaoscam, numpy, scipy, cv2, h5py, matplotlib, pandas, reportlab
print('ChaosCam version:', chaoscam.__version__)
print('Core scientific, storage, vision, and export dependencies OK.')
"

echo "[ChaosCam] Installation complete."
echo "[ChaosCam] Launch with: ./scripts/run.sh"

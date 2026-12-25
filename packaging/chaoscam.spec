# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for packaging the ChaosCam desktop application.

Build command (from repository root):
    pyinstaller packaging/chaoscam.spec
"""

import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

block_cipher = None

PROJECT_ROOT = Path(SPECPATH).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
ENTRY_SCRIPT = str(SRC_ROOT / "chaoscam" / "__main__.py")

hiddenimports = (
    collect_submodules("chaoscam")
    + collect_submodules("reportlab")
    + [
        "cv2",
        "h5py",
        "h5py.defs",
        "h5py.utils",
        "h5py.h5ac",
        "h5py._proxy",
        "matplotlib.backends.backend_agg",
        "matplotlib.backends.backend_qtagg",
        "pandas",
        "pyqtgraph",
        "PySide6.QtCore",
        "PySide6.QtGui",
        "PySide6.QtWidgets",
        "scipy.integrate",
        "scipy.linalg",
        "scipy.optimize",
        "scipy.signal",
        "scipy.special",
        "skimage.filters",
        "skimage.measure",
        "sympy",
    ]
)

datas = []
datas += collect_data_files("matplotlib")
datas += collect_data_files("reportlab")

docs_dir = PROJECT_ROOT / "docs"
if docs_dir.is_dir():
    datas.append((str(docs_dir), "docs"))

a = Analysis(
    [ENTRY_SCRIPT],
    pathex=[str(SRC_ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "PyQt5", "PyQt6"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ChaosCam",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="ChaosCam",
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="ChaosCam.app",
        icon=None,
        bundle_identifier="org.chaoscam.desktop",
        info_plist={
            "CFBundleDisplayName": "ChaosCam",
            "CFBundleShortVersionString": "1.0.0",
            "CFBundleVersion": "1.0.0",
            "NSHighResolutionCapable": True,
            "NSCameraUsageDescription": "ChaosCam uses the camera to track a physical double pendulum.",
        },
    )

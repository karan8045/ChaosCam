"""Desktop PySide6 application launcher for ChaosCam."""

from __future__ import annotations

import sys
from pathlib import Path

from chaoscam.application.lifecycle import AppLifecycle


def launch_desktop_app(argv: list[str] | None = None) -> int:
    """Launch the ChaosCam PySide6 desktop laboratory application."""
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from chaoscam.ui.main_window import ChaosCamMainWindow

    lifecycle = AppLifecycle()
    app = QApplication.instance() or QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("ChaosCam")
    app.setOrganizationName("ChaosCam Physics Lab")

    icon_path = Path(__file__).resolve().parents[3] / "assets" / "icon.svg"
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))

    window = ChaosCamMainWindow()
    window.show()
    exit_code = int(app.exec())
    lifecycle.shutdown()
    return exit_code

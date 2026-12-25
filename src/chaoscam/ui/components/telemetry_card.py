"""Reusable scientific telemetry readout card with provenance badge."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout

from chaoscam.core.config import DEFAULT_PALETTE
from chaoscam.ui.themes.dark_lab import status_pill_style


class TelemetryCard(QFrame):
    """Crisp dark scientific readout card showing label, monospace value, unit, and badge."""

    def __init__(
        self,
        title: str,
        value: str = "—",
        unit: str = "",
        *,
        accent: str = "cyan",
        badge: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("elevatedCard")
        self._accent = accent

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 7, 10, 7)
        layout.setSpacing(3)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        self._title_lbl = QLabel(title)
        self._title_lbl.setObjectName("panelHeader")
        top.addWidget(self._title_lbl)
        top.addStretch(1)

        self._badge_lbl = QLabel(badge)
        self._badge_lbl.setVisible(bool(badge))
        if badge:
            self._badge_lbl.setStyleSheet(status_pill_style(accent))
        top.addWidget(self._badge_lbl)
        layout.addLayout(top)

        val_row = QHBoxLayout()
        val_row.setContentsMargins(0, 0, 0, 0)
        val_row.setSpacing(5)
        self._val_lbl = QLabel(value)
        hex_color = DEFAULT_PALETTE.get(accent, DEFAULT_PALETTE["white"])
        self._val_lbl.setStyleSheet(
            f"font-family: 'JetBrains Mono', 'SF Mono', Menlo, Consolas, monospace;"
            f"font-size: 16px; font-weight: 700; color: {hex_color}; background: transparent;"
        )
        val_row.addWidget(self._val_lbl)

        self._unit_lbl = QLabel(unit)
        self._unit_lbl.setAlignment(Qt.AlignmentFlag.AlignBottom)
        self._unit_lbl.setStyleSheet(
            f"font-family: 'JetBrains Mono', 'SF Mono', Menlo, Consolas, monospace;"
            f"font-size: 10px; color: {DEFAULT_PALETTE['text_secondary']};"
            f"padding-bottom: 2px; background: transparent;"
        )
        val_row.addWidget(self._unit_lbl)
        val_row.addStretch(1)
        layout.addLayout(val_row)

    def set_value(self, value: str, *, accent: str | None = None) -> None:
        self._val_lbl.setText(value)
        if accent is not None and accent != self._accent:
            self._accent = accent
            hex_color = DEFAULT_PALETTE.get(accent, DEFAULT_PALETTE["white"])
            self._val_lbl.setStyleSheet(
                f"font-family: 'JetBrains Mono', 'SF Mono', Menlo, Consolas, monospace;"
                f"font-size: 16px; font-weight: 700; color: {hex_color}; background: transparent;"
            )

    def set_badge(self, text: str, color_key: str = "cyan") -> None:
        self._badge_lbl.setText(text)
        self._badge_lbl.setVisible(bool(text))
        if text:
            self._badge_lbl.setStyleSheet(status_pill_style(color_key))

    def set_unit(self, unit: str) -> None:
        self._unit_lbl.setText(unit)

    @property
    def value_text(self) -> str:
        return self._val_lbl.text()

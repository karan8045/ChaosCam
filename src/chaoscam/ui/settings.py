"""Application Settings panel (solver tolerances, plot Hz, theme tokens, hardware checklist)."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from chaoscam.core.config import DEFAULT_PALETTE, AppConfig, save_config


class SettingsView(QWidget):
    """Configuration editor for ChaosCam solver tolerances, rendering, and storage."""

    def __init__(self, config: AppConfig | None = None, parent=None) -> None:
        super().__init__(parent)
        self._config = config or AppConfig()
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(12)

        t = QLabel("Laboratory Settings")
        t.setObjectName("sectionTitle")
        st = QLabel("Configure default numerical tolerances, refresh rates, storage, and hardware checklist.")
        st.setObjectName("sectionSubtitle")
        root.addWidget(t)
        root.addWidget(st)

        form_card = QFrame()
        form_card.setObjectName("surfaceCard")
        fl = QFormLayout(form_card)
        fl.setContentsMargins(16, 14, 16, 14)
        fl.setSpacing(10)

        self._dir_edit = QLineEdit(self._config.data_dir)
        self._solver_combo = QComboBox()
        for m in ("DOP853", "RK45", "RK4", "IMPLICIT_MIDPOINT"):
            self._solver_combo.addItem(m)
        self._solver_combo.setCurrentText(self._config.default_solver)

        self._plot_hz = QDoubleSpinBox()
        self._plot_hz.setRange(5.0, 60.0)
        self._plot_hz.setValue(self._config.plot_refresh_hz)
        self._plot_hz.setSuffix(" Hz")

        self._horizon = QDoubleSpinBox()
        self._horizon.setRange(0.5, 10.0)
        self._horizon.setValue(self._config.default_horizon_s)
        self._horizon.setSuffix(" s")

        self._tol_mm = QDoubleSpinBox()
        self._tol_mm.setRange(1.0, 200.0)
        self._tol_mm.setValue(self._config.default_tolerance_mm)
        self._tol_mm.setSuffix(" mm")

        fl.addRow("Data Directory:", self._dir_edit)
        fl.addRow("Default Integrator:", self._solver_combo)
        fl.addRow("Plot Refresh Rate:", self._plot_hz)
        fl.addRow("Default Forecast Horizon:", self._horizon)
        fl.addRow("Default Error Tolerance:", self._tol_mm)

        btn_save = QPushButton("Save Settings")
        btn_save.setObjectName("primaryButton")
        btn_save.clicked.connect(self._save)
        fl.addRow(btn_save)
        root.addWidget(form_card)

        # Palette tokens preview
        pal_card = QFrame()
        pal_card.setObjectName("surfaceCard")
        pl = QVBoxLayout(pal_card)
        pl.setContentsMargins(14, 12, 14, 12)
        ph = QLabel("COLOR SEMANTICS (DEFAULT_PALETTE)")
        ph.setObjectName("panelHeader")
        pl.addWidget(ph)

        grid = QGridLayout()
        grid.setSpacing(6)
        for idx, (k, hex_c) in enumerate(DEFAULT_PALETTE.items()):
            sw = QFrame()
            sw.setFixedHeight(26)
            sw.setStyleSheet(
                f"background-color: {hex_c}; border: 1px solid {DEFAULT_PALETTE['border']}; border-radius: 4px;"
            )
            lbl = QLabel(f"{k}\n{hex_c}")
            lbl.setStyleSheet(
                "font-family: 'JetBrains Mono', Menlo, Consolas, monospace; font-size: 9px;"
                f"color: {DEFAULT_PALETTE['text_secondary']}; background: transparent;"
            )
            box = QHBoxLayout()
            box.setSpacing(6)
            box.addWidget(sw, 1)
            box.addWidget(lbl, 2)
            wrap = QWidget()
            wrap.setLayout(box)
            grid.addWidget(wrap, idx // 3, idx % 3)
        pl.addLayout(grid)
        root.addWidget(pal_card)

        # Hardware checklist note
        hw_card = QFrame()
        hw_card.setObjectName("surfaceCard")
        hl = QVBoxLayout(hw_card)
        hl.setContentsMargins(14, 10, 14, 10)
        hh = QLabel("PHYSICAL RIG HARDWARE CHECKLIST")
        hh.setObjectName("panelHeader")
        hl.addWidget(hh)
        note = QLabel(
            "• Rigid planar double pendulum with low-friction ball bearings and high-contrast matte markers (P0, P1, P2).\n"
            "• Camera mounted perpendicular to swing plane on a locked tripod; disable auto-exposure & motion blur.\n"
            "• Even diffuse lighting with shutter speed ≤ 1/500 s for crisp sub-pixel centroid tracking."
        )
        note.setWordWrap(True)
        note.setObjectName("secondaryText")
        hl.addWidget(note)
        root.addWidget(hw_card)

        self._status = QLabel("")
        self._status.setObjectName("secondaryText")
        root.addWidget(self._status)
        root.addStretch(1)

    def _save(self) -> None:
        self._config.data_dir = self._dir_edit.text().strip() or self._config.data_dir
        self._config.default_solver = self._solver_combo.currentText()
        self._config.plot_refresh_hz = self._plot_hz.value()
        self._config.default_horizon_s = self._horizon.value()
        self._config.default_tolerance_mm = self._tol_mm.value()
        try:
            path = save_config(self._config)
            self._status.setText(f"Saved settings to {path}")
        except Exception as exc:
            self._status.setText(f"Failed to save settings: {exc}")

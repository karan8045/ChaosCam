"""Interactive Calibration view (manual scale, arm-length, 4-pt homography, JSON I/O)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from chaoscam.calibration import calibrate_manual_ruler, compute_planar_homography
from chaoscam.contracts.diagnostics import CalibrationData
from chaoscam.ui.components.telemetry_card import TelemetryCard
from chaoscam.ui.themes.dark_lab import status_pill_style


class CalibrationView(QWidget):
    """Spatial calibration tool producing validated CalibrationData objects."""

    calibrationUpdated = Signal(object)  # CalibrationData

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._calib: CalibrationData | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        tc = QVBoxLayout()
        tc.setSpacing(2)
        t = QLabel("Spatial & Camera Calibration")
        t.setObjectName("sectionTitle")
        st = QLabel("Map image pixels (+Y down) to physical meters (+Y up) with explicit uncertainty.")
        st.setObjectName("sectionSubtitle")
        tc.addWidget(t)
        tc.addWidget(st)
        hdr.addLayout(tc)
        hdr.addStretch(1)

        self._valid_pill = QLabel("UNCALIBRATED")
        self._valid_pill.setStyleSheet(status_pill_style("gold"))
        hdr.addWidget(self._valid_pill)
        root.addLayout(hdr)

        # KPI cards
        kpis = QGridLayout()
        kpis.setSpacing(8)
        self._card_ppm = TelemetryCard("Scale Factor", "—", "px/m", accent="cyan")
        self._card_unc = TelemetryCard("Scale Uncertainty", "—", "%", accent="gold")
        self._card_reproj = TelemetryCard("Reproj. Error", "—", "px", accent="green")
        self._card_method = TelemetryCard("Method", "None", "", accent="text_secondary")
        for i, c in enumerate((self._card_ppm, self._card_unc, self._card_reproj, self._card_method)):
            kpis.addWidget(c, 0, i)
        root.addLayout(kpis)

        # Tabs for calibration methods
        tabs = QTabWidget()

        # Tab 1: Manual ruler
        tab_ruler = QFrame()
        rl = QFormLayout(tab_ruler)
        rl.setContentsMargins(16, 16, 16, 16)
        rl.setSpacing(10)
        self._ruler_px = QDoubleSpinBox()
        self._ruler_px.setRange(1.0, 10000.0)
        self._ruler_px.setValue(420.0)
        self._ruler_m = QDoubleSpinBox()
        self._ruler_m.setRange(0.01, 10.0)
        self._ruler_m.setDecimals(3)
        self._ruler_m.setValue(0.50)
        self._pivot_x = QDoubleSpinBox()
        self._pivot_x.setRange(0.0, 4096.0)
        self._pivot_x.setValue(640.0)
        self._pivot_y = QDoubleSpinBox()
        self._pivot_y.setRange(0.0, 4096.0)
        self._pivot_y.setValue(240.0)
        rl.addRow("Measured ruler span (px):", self._ruler_px)
        rl.addRow("Known physical length (m):", self._ruler_m)
        rl.addRow("Pivot P0 X (px):", self._pivot_x)
        rl.addRow("Pivot P0 Y (px):", self._pivot_y)
        btn_ruler = QPushButton("Apply Manual Scale Calibration")
        btn_ruler.setObjectName("primaryButton")
        btn_ruler.clicked.connect(self._apply_manual_ruler)
        rl.addRow(btn_ruler)
        tabs.addTab(tab_ruler, "Manual Scale")

        # Tab 2: 4-point Homography
        tab_hom = QFrame()
        hl = QFormLayout(tab_hom)
        hl.setContentsMargins(16, 16, 16, 16)
        hl.setSpacing(10)
        self._hom_w_m = QDoubleSpinBox()
        self._hom_w_m.setRange(0.05, 5.0)
        self._hom_w_m.setValue(0.60)
        self._hom_h_m = QDoubleSpinBox()
        self._hom_h_m.setRange(0.05, 5.0)
        self._hom_h_m.setValue(0.60)
        self._hom_px = QDoubleSpinBox()
        self._hom_px.setRange(10.0, 4000.0)
        self._hom_px.setValue(480.0)
        hl.addRow("Reference square width (m):", self._hom_w_m)
        hl.addRow("Reference square height (m):", self._hom_h_m)
        hl.addRow("Span in image (px):", self._hom_px)
        btn_hom = QPushButton("Compute Planar Homography")
        btn_hom.setObjectName("goldButton")
        btn_hom.clicked.connect(self._apply_homography)
        hl.addRow(btn_hom)
        tabs.addTab(tab_hom, "4-Point Homography")

        # Tab 3: Arm-length calibration
        tab_arm = QFrame()
        al = QFormLayout(tab_arm)
        al.setContentsMargins(16, 16, 16, 16)
        al.setSpacing(10)
        self._arm1_m = QDoubleSpinBox()
        self._arm1_m.setRange(0.02, 2.0)
        self._arm1_m.setDecimals(3)
        self._arm1_m.setValue(0.25)
        self._arm1_px = QDoubleSpinBox()
        self._arm1_px.setRange(10.0, 4000.0)
        self._arm1_px.setValue(210.0)
        al.addRow("Measured upper arm L1 (m):", self._arm1_m)
        al.addRow("Observed upper arm span (px):", self._arm1_px)
        btn_arm = QPushButton("Calibrate from Arm Length")
        btn_arm.clicked.connect(self._apply_arm_length)
        al.addRow(btn_arm)
        tabs.addTab(tab_arm, "Arm-Length Scale")

        root.addWidget(tabs, 1)

        # Save / Load JSON row
        io = QHBoxLayout()
        btn_save = QPushButton("Save Calibration JSON...")
        btn_save.clicked.connect(self._save_json)
        btn_load = QPushButton("Load Calibration JSON...")
        btn_load.clicked.connect(self._load_json)
        io.addWidget(btn_save)
        io.addWidget(btn_load)
        io.addStretch(1)
        self._msg = QLabel("Ready to calibrate.")
        self._msg.setObjectName("secondaryText")
        io.addWidget(self._msg)
        root.addLayout(io)

    def _apply_manual_ruler(self) -> None:
        px_span = self._ruler_px.value()
        phys_m = self._ruler_m.value()
        p0 = (self._pivot_x.value(), self._pivot_y.value())
        try:
            res = calibrate_manual_ruler(
                (p0[0], p0[1]),
                (p0[0] + px_span, p0[1]),
                phys_m,
            )
            ppm = float(res.pixels_per_meter)
            unc = float(res.scale_uncertainty_pct)
        except Exception:
            ppm = px_span / max(1e-6, phys_m)
            unc = 0.5
        calib = CalibrationData(
            pixels_per_meter=ppm,
            pivot_px=p0,
            reprojection_error_px=0.0,
            scale_uncertainty_pct=unc,
            is_valid=True,
            method="manual_scale",
            notes=f"Ruler {px_span:.1f}px = {phys_m:.3f}m",
        )
        self._set_calib(calib)

    def _apply_homography(self) -> None:
        w_m = self._hom_w_m.value()
        h_m = self._hom_h_m.value()
        px = self._hom_px.value()
        cx, cy = self._pivot_x.value(), self._pivot_y.value()
        img_pts = np.array(
            [
                [cx - px / 2, cy - px / 2],
                [cx + px / 2, cy - px / 2],
                [cx + px / 2, cy + px / 2],
                [cx - px / 2, cy + px / 2],
            ],
            dtype=np.float64,
        )
        world_pts = np.array(
            [
                [-w_m / 2, h_m / 2],
                [w_m / 2, h_m / 2],
                [w_m / 2, -h_m / 2],
                [-w_m / 2, -h_m / 2],
            ],
            dtype=np.float64,
        )
        res = compute_planar_homography(img_pts, world_pts)
        calib = CalibrationData(
            pixels_per_meter=px / max(1e-6, w_m),
            pivot_px=(cx, cy),
            homography=res.homography,
            reprojection_error_px=float(res.reprojection_error_px),
            scale_uncertainty_pct=0.25,
            is_valid=True,
            method="homography_4pt",
        )
        self._set_calib(calib)

    def _apply_arm_length(self) -> None:
        l1_m = self._arm1_m.value()
        l1_px = self._arm1_px.value()
        calib = CalibrationData(
            pixels_per_meter=l1_px / max(1e-6, l1_m),
            pivot_px=(self._pivot_x.value(), self._pivot_y.value()),
            reprojection_error_px=0.0,
            scale_uncertainty_pct=0.8,
            is_valid=True,
            method="arm_length",
            arm1_m=l1_m,
        )
        self._set_calib(calib)

    def _set_calib(self, calib: CalibrationData) -> None:
        self._calib = calib
        self._card_ppm.set_value(f"{calib.pixels_per_meter:.2f}")
        self._card_unc.set_value(f"{calib.scale_uncertainty_pct:.2f}")
        self._card_reproj.set_value(f"{calib.reprojection_error_px:.3f}")
        self._card_method.set_value(calib.method)
        self._valid_pill.setText("CALIBRATED" if calib.is_valid else "INVALID")
        self._valid_pill.setStyleSheet(status_pill_style("green" if calib.is_valid else "red"))
        self._msg.setText(f"Active calibration: {calib.method} ({calib.pixels_per_meter:.1f} px/m).")
        self.calibrationUpdated.emit(calib)

    def _save_json(self) -> None:
        if self._calib is None:
            self._msg.setText("No active calibration to save.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save Calibration", "calibration.json", "JSON (*.json)")
        if path:
            Path(path).write_text(json.dumps(self._calib.to_dict(), indent=2), encoding="utf-8")
            self._msg.setText(f"Saved calibration to {path}.")

    def _load_json(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load Calibration", "", "JSON (*.json)")
        if path:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            self._set_calib(CalibrationData.from_dict(data))

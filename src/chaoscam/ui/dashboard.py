"""Laboratory overview dashboard — zero fake random metrics, honest live status."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from chaoscam.contracts.diagnostics import CalibrationData
from chaoscam.contracts.parameters import PendulumParameters, SolverMethod
from chaoscam.core.config import DEFAULT_PALETTE
from chaoscam.physics.energy import compute_energy
from chaoscam.physics.lagrangian import small_angle_normal_modes
from chaoscam.ui.components.pendulum_canvas import PendulumCanvas
from chaoscam.ui.components.telemetry_card import TelemetryCard
from chaoscam.ui.themes.dark_lab import status_pill_style


class DashboardView(QWidget):
    """Clean dark scientific overview wired strictly to live app state."""

    navigateRequested = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(12)

        # Header
        hdr = QHBoxLayout()
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        title = QLabel("Laboratory Overview")
        title.setObjectName("sectionTitle")
        subtitle = QLabel("How far into the future can physics see? — Live double-pendulum instrumentation.")
        subtitle.setObjectName("sectionSubtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        hdr.addLayout(title_box)
        hdr.addStretch(1)

        self._exp_pill = QLabel("AWAITING RECORDING")
        self._exp_pill.setStyleSheet(status_pill_style("gold"))
        hdr.addWidget(self._exp_pill)
        root.addLayout(hdr)

        # Top KPI row (real physics / real experiment state)
        kpi_grid = QGridLayout()
        kpi_grid.setSpacing(10)
        self._card_energy = TelemetryCard("ENERGY E", "—", "J", accent="cyan", badge="LIVE")
        self._card_mode_slow = TelemetryCard("MODE 1", "—", "Hz", accent="green", badge="LINEAR")
        self._card_mode_fast = TelemetryCard("MODE 2", "—", "Hz", accent="magenta", badge="LINEAR")
        self._card_horizon = TelemetryCard("HORIZON", "Awaiting", "", accent="gold", badge="NONE")
        self._card_calib = TelemetryCard("SCALE", "Uncalib.", "", accent="text_secondary", badge="DEFAULT")

        for col, card in enumerate(
            [
                self._card_energy,
                self._card_mode_slow,
                self._card_mode_fast,
                self._card_horizon,
                self._card_calib,
            ]
        ):
            kpi_grid.addWidget(card, 0, col)
        root.addLayout(kpi_grid)

        # Main split: Live preview canvas + Quick Actions / Scientific Integrity summary
        body = QHBoxLayout()
        body.setSpacing(12)

        canvas_frame = QFrame()
        canvas_frame.setObjectName("surfaceCard")
        cf_layout = QVBoxLayout(canvas_frame)
        cf_layout.setContentsMargins(10, 10, 10, 10)
        cf_layout.setSpacing(6)
        cf_hdr = QHBoxLayout()
        lbl = QLabel("ACTIVE SYSTEM PREVIEW")
        lbl.setObjectName("panelHeader")
        cf_hdr.addWidget(lbl)
        cf_hdr.addStretch(1)
        self._model_badge = QLabel("POINT MASS · DOP853")
        self._model_badge.setStyleSheet(status_pill_style("cyan"))
        cf_hdr.addWidget(self._model_badge)
        cf_layout.addLayout(cf_hdr)

        self._preview_canvas = PendulumCanvas(interactive=False, primary_label="SIMULATION")
        self._preview_canvas.setMinimumHeight(260)
        cf_layout.addWidget(self._preview_canvas, 1)
        body.addWidget(canvas_frame, 3)

        right_col = QVBoxLayout()
        right_col.setSpacing(10)

        # Quick launch panel
        qa_frame = QFrame()
        qa_frame.setObjectName("surfaceCard")
        qa_lay = QVBoxLayout(qa_frame)
        qa_lay.setContentsMargins(12, 10, 12, 10)
        qa_lay.setSpacing(7)
        qa_hdr = QLabel("QUICK LAUNCH")
        qa_hdr.setObjectName("panelHeader")
        qa_lay.addWidget(qa_hdr)

        actions = [
            ("Open Interactive Simulation", "Simulation", "primaryButton"),
            ("Butterfly Effect Ensemble", "Butterfly Effect", ""),
            ("Compute FTLE Chaos Map", "Chaos Map", "goldButton"),
            ("Lyapunov Exponent Lab", "Lyapunov Lab", ""),
            ("Predictability Horizon Lab", "Predictions", ""),
            ("Start Live / Video Capture", "Live Experiment", ""),
        ]
        for text, target, obj_name in actions:
            btn = QPushButton(text)
            if obj_name:
                btn.setObjectName(obj_name)
            btn.clicked.connect(lambda _c=False, t=target: self.navigateRequested.emit(t))
            qa_lay.addWidget(btn)
        right_col.addWidget(qa_frame)

        # Experiment / Integrity Status card
        status_frame = QFrame()
        status_frame.setObjectName("surfaceCard")
        st_lay = QVBoxLayout(status_frame)
        st_lay.setContentsMargins(12, 10, 12, 10)
        st_lay.setSpacing(6)
        st_hdr = QLabel("SCIENTIFIC INTEGRITY & STATUS")
        st_hdr.setObjectName("panelHeader")
        st_lay.addWidget(st_hdr)

        self._status_recording = QLabel("Physical Recording:  Awaiting recording")
        self._status_recording.setObjectName("secondaryText")
        self._status_tracking = QLabel("Tracking Quality:    No live feed active")
        self._status_tracking.setObjectName("secondaryText")
        self._status_params = QLabel("Parameters:          m1=0.12 kg  m2=0.12 kg  L1=0.25 m  L2=0.25 m")
        self._status_params.setObjectName("secondaryText")
        self._status_mode = QLabel("Provenance:          Measured (White) · Estimate (Cyan) · Forecast (Gold)")
        self._status_mode.setStyleSheet(
            f"color: {DEFAULT_PALETTE['text_secondary']}; font-size: 10px; background: transparent;"
        )
        self._status_mode.setWordWrap(True)

        for w in (self._status_recording, self._status_tracking, self._status_params, self._status_mode):
            st_lay.addWidget(w)

        st_lay.addStretch(1)
        note = QLabel(
            "All numerical readouts are computed directly from the Lagrangian ODEs "
            "and active sensor/experiment streams. Zero simulated placeholders."
        )
        note.setWordWrap(True)
        note.setStyleSheet(
            f"color: {DEFAULT_PALETTE['text_secondary']}; font-size: 10px; "
            f"font-style: italic; background: transparent;"
        )
        st_lay.addWidget(note)
        right_col.addWidget(status_frame, 1)

        body.addLayout(right_col, 2)
        root.addLayout(body, 1)

        # Initialize preview with default parameters
        self.update_live_state(
            self._preview_canvas.state,
            self._preview_canvas.params,
            SolverMethod.DOP853,
        )

    def update_live_state(
        self,
        state,
        params: PendulumParameters,
        solver: SolverMethod,
        *,
        calibration: CalibrationData | None = None,
        forecast_xy2=None,
    ) -> None:
        """Update dashboard preview and KPI cards from real physics state."""
        self._preview_canvas.set_params(params)
        self._preview_canvas.set_state(state, record_trail=True)
        self._preview_canvas.set_forecast_xy2(forecast_xy2)

        e = compute_energy(state, params)
        self._card_energy.set_value(f"{float(e['total']):+.4f}")

        try:
            modes = small_angle_normal_modes(params)
            self._card_mode_slow.set_value(f"{float(modes.frequencies_hz[0]):.3f}")
            self._card_mode_fast.set_value(f"{float(modes.frequencies_hz[1]):.3f}")
        except Exception:
            self._card_mode_slow.set_value("—")
            self._card_mode_fast.set_value("—")

        model_lbl = "POINT MASS" if params.model_type.value == "point_mass" else "RIGID BODY"
        self._model_badge.setText(f"{model_lbl} · {solver.value}")
        self._status_params.setText(
            f"Parameters:          m1={params.m1:.2f} kg  m2={params.m2:.2f} kg  "
            f"L1={params.L1:.2f} m  L2={params.L2:.2f} m  g={params.g:.2f} m/s²"
        )
        if calibration is not None and calibration.is_valid:
            self._card_calib.set_value(f"{calibration.pixels_per_meter:.1f}", accent="green")
            self._card_calib.set_unit("px/m")
            self._card_calib.set_badge("VALID", "green")
        else:
            self._card_calib.set_value("Uncalibrated", accent="text_secondary")
            self._card_calib.set_unit("")
            self._card_calib.set_badge("DEFAULT", "text_secondary")

    def set_experiment_status(self, label: str, *, active: bool = False) -> None:
        self._exp_pill.setText(label.upper())
        self._exp_pill.setStyleSheet(status_pill_style("green" if active else "gold"))
        self._status_recording.setText(f"Physical Recording:  {label}")
        if active:
            self._card_horizon.set_badge("COMPUTED", "green")

    def set_predictability_horizon(self, horizon_s: float | None) -> None:
        if horizon_s is None:
            self._card_horizon.set_value("Awaiting", accent="gold")
            self._card_horizon.set_unit("")
            self._card_horizon.set_badge("NO RECORD", "gold")
        else:
            self._card_horizon.set_value(f"{horizon_s:.2f}", accent="gold")
            self._card_horizon.set_unit("s")
            self._card_horizon.set_badge("MEASURED", "gold")

    def clear_preview_trail(self) -> None:
        self._preview_canvas.clear_trails()

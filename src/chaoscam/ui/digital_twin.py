"""Dual-mode Digital Twin view: Assimilated Twin vs Open-Loop Forecast."""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from chaoscam.contracts.parameters import PendulumParameters, SolverMethod
from chaoscam.ui._compute import integrate_trajectory, step_state
from chaoscam.ui.components.pendulum_canvas import PendulumCanvas
from chaoscam.ui.components.telemetry_card import TelemetryCard
from chaoscam.ui.themes.dark_lab import status_pill_style
from chaoscam.visualization.pendulum_renderer import state_to_positions
from chaoscam.visualization.phase_plots import PhasePlotFactory


class DigitalTwinView(QWidget):
    """Side-by-side comparison of Assimilated Twin (cyan) vs Open-Loop Forecast (gold)."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._mode = "assimilated"
        self._origin_state: np.ndarray | None = None
        self._origin_time: float = 0.0
        self._forecast_state: np.ndarray | None = None
        self._forecast_xy2: np.ndarray | None = None
        self._horizon_s = 2.0
        self._sim_time = 0.0
        self._err_t: list[float] = []
        self._err_mm: list[float] = []
        self._plot_factory = PhasePlotFactory()
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        tc = QVBoxLayout()
        tc.setSpacing(2)
        t = QLabel("Digital Twin & Open-Loop Forecast")
        t.setObjectName("sectionTitle")
        st = QLabel("Strictly separate continuous state assimilation from frozen open-loop physics forecasts.")
        st.setObjectName("sectionSubtitle")
        tc.addWidget(t)
        tc.addWidget(st)
        hdr.addLayout(tc)
        hdr.addStretch(1)

        self._mode_pill = QLabel("MODE: ASSIMILATED TWIN")
        self._mode_pill.setStyleSheet(status_pill_style("cyan"))
        hdr.addWidget(self._mode_pill)
        root.addLayout(hdr)

        # Controls bar
        ctrl = QHBoxLayout()
        ctrl.setSpacing(8)
        self._btn_assim = QPushButton("Assimilated Twin")
        self._btn_assim.setCheckable(True)
        self._btn_assim.setChecked(True)
        self._btn_assim.clicked.connect(lambda: self._set_mode("assimilated"))

        self._btn_open = QPushButton("Open-Loop Forecast")
        self._btn_open.setCheckable(True)
        self._btn_open.clicked.connect(lambda: self._set_mode("open_loop"))

        self._btn_lock = QPushButton("Lock Forecast Origin")
        self._btn_lock.setObjectName("goldButton")
        self._btn_lock.clicked.connect(self._lock_origin_now)

        ctrl.addWidget(self._btn_assim)
        ctrl.addWidget(self._btn_open)
        ctrl.addWidget(self._btn_lock)
        ctrl.addStretch(1)

        hz_lbl = QLabel("Horizon:")
        hz_lbl.setObjectName("secondaryText")
        ctrl.addWidget(hz_lbl)
        self._horizon_combo = QComboBox()
        for h in (1.0, 2.0, 3.0, 5.0):
            self._horizon_combo.addItem(f"{h:.1f} s", h)
        self._horizon_combo.setCurrentIndex(1)
        self._horizon_combo.currentIndexChanged.connect(self._on_horizon_changed)
        ctrl.addWidget(self._horizon_combo)
        root.addLayout(ctrl)

        # KPI Row
        kpis = QGridLayout()
        kpis.setSpacing(8)
        self._card_origin = TelemetryCard("Origin Time", "—", "s", accent="gold", badge="FROZEN")
        self._card_err_mm = TelemetryCard("Position Error ‖Δr2‖", "0.0", "mm", accent="red", badge="LIVE")
        self._card_ang_err = TelemetryCard("Angular Drift", "0.000", "rad", accent="magenta")
        self._card_horizon = TelemetryCard("Forecast Window", "2.0", "s", accent="cyan")
        for i, c in enumerate((self._card_origin, self._card_err_mm, self._card_ang_err, self._card_horizon)):
            kpis.addWidget(c, 0, i)
        root.addLayout(kpis)

        # Center canvas + live error plot
        body = QHBoxLayout()
        body.setSpacing(10)

        cf = QFrame()
        cf.setObjectName("surfaceCard")
        cl = QVBoxLayout(cf)
        cl.setContentsMargins(6, 6, 6, 6)
        self.canvas = PendulumCanvas(interactive=False, primary_color_key="cyan", primary_label="TWIN")
        cl.addWidget(self.canvas)
        body.addWidget(cf, 3)

        pf = QFrame()
        pf.setObjectName("surfaceCard")
        pl = QVBoxLayout(pf)
        pl.setContentsMargins(6, 6, 6, 6)
        self._err_plot, self._err_curve, self._tol_line = self._plot_factory.create_prediction_error_plot()
        self._tol_line.setValue(10.0)
        pl.addWidget(self._err_plot)
        body.addWidget(pf, 2)
        root.addLayout(body, 1)

        self._last_state = np.array([2.25, 0.0, 2.35, 0.0], dtype=np.float64)
        self._last_params = PendulumParameters()

    def _set_mode(self, mode: str) -> None:
        self._mode = mode
        self._btn_assim.setChecked(mode == "assimilated")
        self._btn_open.setChecked(mode == "open_loop")
        if mode == "assimilated":
            self._mode_pill.setText("MODE: ASSIMILATED TWIN")
            self._mode_pill.setStyleSheet(status_pill_style("cyan"))
            self.canvas.set_primary_style("cyan", "TWIN")
        else:
            self._mode_pill.setText("MODE: OPEN-LOOP FORECAST")
            self._mode_pill.setStyleSheet(status_pill_style("gold"))
            self.canvas.set_primary_style("gold", "FORECAST")
            if self._origin_state is None:
                self._lock_origin_now()

    def _on_horizon_changed(self, _idx: int) -> None:
        self._horizon_s = float(self._horizon_combo.currentData())
        self._card_horizon.set_value(f"{self._horizon_s:.1f}")
        if self._origin_state is not None:
            self._recompute_forecast(self._origin_state, self._last_params)

    def _lock_origin_now(self) -> None:
        self._origin_state = self._last_state.copy()
        self._origin_time = self._sim_time
        # Small realistic initial state estimation perturbation (1e-3 rad)
        self._forecast_state = self._origin_state + np.array([1.5e-3, 0.0, -1.5e-3, 0.0])
        self._err_t.clear()
        self._err_mm.clear()
        self._card_origin.set_value(f"{self._origin_time:.2f}")
        self._recompute_forecast(self._forecast_state, self._last_params)

    def _recompute_forecast(self, state0: np.ndarray, params: PendulumParameters) -> None:
        traj = integrate_trajectory(
            state0,
            (0.0, self._horizon_s),
            params,
            method=SolverMethod.RK45,
            dt=0.025,
            rtol=1e-6,
            atol=1e-8,
        )
        _, _, x2, y2 = traj.cartesian()
        self._forecast_xy2 = np.column_stack([x2, y2])
        self.canvas.set_forecast_xy2(self._forecast_xy2)

    def step_update(
        self,
        sim_time: float,
        dt: float,
        true_state: np.ndarray,
        params: PendulumParameters,
    ) -> None:
        """Advance Digital Twin display from real physics state."""
        self._sim_time = sim_time
        self._last_state = np.asarray(true_state, dtype=np.float64).reshape(4).copy()
        self._last_params = params
        self.canvas.set_params(params)

        if self._mode == "assimilated":
            self.canvas.set_measured_state(self._last_state)
            self.canvas.set_state(self._last_state, record_trail=True)
            self.canvas.set_perturbed_states(None)
            self.canvas.set_error_vector(None)
            if self._forecast_state is not None:
                self._forecast_state = step_state(self._forecast_state, dt, params, SolverMethod.RK4, substeps=4)
                self._update_error(self._last_state, self._forecast_state, params)
            else:
                self._card_err_mm.set_value("0.0")
                self._card_ang_err.set_value("0.000")
        else:
            if self._forecast_state is None:
                self._lock_origin_now()
            assert self._forecast_state is not None
            self._forecast_state = step_state(self._forecast_state, dt, params, SolverMethod.RK4, substeps=4)
            self.canvas.set_measured_state(self._last_state)
            self.canvas.set_state(self._forecast_state, record_trail=True)
            self._update_error(self._last_state, self._forecast_state, params)

    def _update_error(
        self, ref: np.ndarray, pred: np.ndarray, params: PendulumParameters
    ) -> None:
        _, (rx, ry) = state_to_positions(ref, params)
        _, (px, py) = state_to_positions(pred, params)
        dist_m = float(np.hypot(rx - px, ry - py))
        dist_mm = dist_m * 1000.0
        ang_err = float(np.hypot(ref[0] - pred[0], ref[2] - pred[2]))
        self._card_err_mm.set_value(f"{dist_mm:.2f}")
        self._card_ang_err.set_value(f"{ang_err:.3f}")
        self.canvas.set_error_vector(((rx, ry), (px, py)) if dist_mm > 1.0 else None)

        self._err_t.append(self._sim_time - self._origin_time)
        self._err_mm.append(dist_mm)
        if len(self._err_t) > 500:
            self._err_t = self._err_t[-500:]
            self._err_mm = self._err_mm[-500:]
        self._plot_factory.safe_set_data(
            self._err_curve,
            np.asarray(self._err_t),
            np.asarray(self._err_mm),
        )

"""Predictability Horizon & Forecast Error Lab wired to real Lagrangian forecasts."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from chaoscam.contracts.parameters import PendulumParameters, SolverMethod
from chaoscam.ui._compute import compute_predictability_horizon, integrate_trajectory
from chaoscam.ui.components.telemetry_card import TelemetryCard
from chaoscam.ui.themes.dark_lab import status_pill_style
from chaoscam.visualization.phase_plots import PhasePlotFactory


class PredictionLabView(QWidget):
    """Compare physics forecast vs constant-angle and linear-extrapolation baselines."""

    horizonComputed = Signal(object)  # float | None

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._plot_factory = PhasePlotFactory()
        self._last_params = PendulumParameters()
        self._last_state = np.array([2.25, 0.0, 2.35, 0.0], dtype=np.float64)
        self._last_ts: np.ndarray | None = None
        self._last_err_phys_m: np.ndarray | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        tc = QVBoxLayout()
        tc.setSpacing(2)
        t = QLabel("Predictability Horizon & Forecast Error Lab")
        t.setObjectName("sectionTitle")
        st = QLabel("Quantify how long an open-loop Lagrangian forecast stays within tolerance vs baselines.")
        st.setObjectName("sectionSubtitle")
        tc.addWidget(t)
        tc.addWidget(st)
        hdr.addLayout(tc)
        hdr.addStretch(1)
        self._btn_run = QPushButton("Run Horizon Analysis")
        self._btn_run.setObjectName("primaryButton")
        self._btn_run.clicked.connect(self.run_analysis)
        hdr.addWidget(self._btn_run)
        root.addLayout(hdr)

        # Controls bar
        ctrl = QFrame()
        ctrl.setObjectName("surfaceCard")
        cl = QHBoxLayout(ctrl)
        cl.setContentsMargins(12, 8, 12, 8)
        cl.setSpacing(12)

        cl.addWidget(QLabel("Error Tolerance:"))
        self._tol_slider = QSlider(Qt.Orientation.Horizontal)
        self._tol_slider.setRange(1, 150)
        self._tol_slider.setValue(15)
        self._tol_slider.setFixedWidth(180)
        self._tol_slider.valueChanged.connect(self._on_tol_changed)
        cl.addWidget(self._tol_slider)
        self._tol_lbl = QLabel("15 mm")
        self._tol_lbl.setStyleSheet(status_pill_style("gold"))
        cl.addWidget(self._tol_lbl)

        self._chk_sustained = QCheckBox("Sustained crossing (100 ms)")
        self._chk_sustained.toggled.connect(self._recompute_horizon_metrics)
        cl.addWidget(self._chk_sustained)

        cl.addStretch(1)
        cl.addWidget(QLabel("Initial Δθ₀:"))
        self._eps_combo = QComboBox()
        for lbl, val in [("1e-2 rad", 1e-2), ("1e-3 rad", 1e-3), ("1e-4 rad", 1e-4), ("1e-6 rad", 1e-6)]:
            self._eps_combo.addItem(lbl, val)
        self._eps_combo.setCurrentIndex(2)
        cl.addWidget(self._eps_combo)
        root.addWidget(ctrl)

        # KPI Row
        kpis = QGridLayout()
        kpis.setSpacing(8)
        self._card_hz_phys = TelemetryCard("Physics Horizon", "—", "s", accent="cyan", badge="DOP853")
        self._card_hz_lin = TelemetryCard("Linear Baseline", "—", "s", accent="gold", badge="EXTRAP")
        self._card_hz_const = TelemetryCard("Constant Angle", "—", "s", accent="text_secondary", badge="NAIVE")
        self._card_rmse = TelemetryCard("Physics RMSE", "—", "mm", accent="red", badge="0..4s")
        for i, c in enumerate((self._card_hz_phys, self._card_hz_lin, self._card_hz_const, self._card_rmse)):
            kpis.addWidget(c, 0, i)
        root.addLayout(kpis)

        # Plots
        plots = QHBoxLayout()
        plots.setSpacing(10)
        pf1 = QFrame()
        pf1.setObjectName("surfaceCard")
        pl1 = QVBoxLayout(pf1)
        pl1.setContentsMargins(6, 6, 6, 6)
        self._err_widget, self._err_curve, self._tol_line = self._plot_factory.create_prediction_error_plot()
        self._err_const_curve = self._err_widget.getPlotItem().plot(
            pen={"color": "#91A1B5", "width": 1.2, "style": Qt.PenStyle.DotLine},
            name="Constant",
        )
        self._err_lin_curve = self._err_widget.getPlotItem().plot(
            pen={"color": "#F8C555", "width": 1.2, "style": Qt.PenStyle.DashLine},
            name="Linear",
        )
        pl1.addWidget(self._err_widget)
        plots.addWidget(pf1, 1)

        pf2 = QFrame()
        pf2.setObjectName("surfaceCard")
        pl2 = QVBoxLayout(pf2)
        pl2.setContentsMargins(6, 6, 6, 6)
        self._div_widget, self._div_curve = self._plot_factory.create_log_divergence_plot()
        pl2.addWidget(self._div_widget)
        plots.addWidget(pf2, 1)
        root.addLayout(plots, 1)

        # Baseline comparison table
        self._table = QTableWidget(3, 5)
        self._table.setFixedHeight(114)
        self._table.setAlternatingRowColors(True)
        self._table.setHorizontalHeaderLabels(
            ["Model", "Horizon (s)", "MAE (mm)", "RMSE (mm)", "Max Error (mm)"]
        )
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._table.verticalHeader().setVisible(False)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        root.addWidget(self._table)

        # Populate with real initial analysis
        self.run_analysis()

    def sync_context(self, state: np.ndarray, params: PendulumParameters) -> None:
        self._last_state = np.asarray(state, dtype=np.float64).reshape(4).copy()
        self._last_params = params

    def _on_tol_changed(self, val: int) -> None:
        self._tol_lbl.setText(f"{val} mm")
        self._tol_line.setValue(float(val))
        self._recompute_horizon_metrics()

    def run_analysis(self) -> None:
        eps = float(self._eps_combo.currentData())
        horizon_max = 4.0
        t_eval = np.linspace(0.0, horizon_max, 241)

        traj_true = integrate_trajectory(
            self._last_state, (0.0, horizon_max), self._last_params,
            method=SolverMethod.DOP853, t_eval=t_eval,
        )
        pert_state = self._last_state + np.array([eps, 0.0, -eps, 0.0], dtype=np.float64)
        traj_pred = integrate_trajectory(
            pert_state, (0.0, horizon_max), self._last_params,
            method=SolverMethod.DOP853, t_eval=t_eval,
        )

        _, _, tx2, ty2 = traj_true.cartesian()
        _, _, px2, py2 = traj_pred.cartesian()
        err_phys_m = np.hypot(tx2 - px2, ty2 - py2)

        # Constant-angle baseline
        cx2 = np.full_like(tx2, tx2[0])
        cy2 = np.full_like(ty2, ty2[0])
        err_const_m = np.hypot(tx2 - cx2, ty2 - cy2)

        # Linear-extrapolation baseline (constant angular velocity)
        th1_l = self._last_state[0] + self._last_state[1] * t_eval
        th2_l = self._last_state[2] + self._last_state[3] * t_eval
        lx2 = self._last_params.L1 * np.sin(th1_l) + self._last_params.L2 * np.sin(th2_l)
        ly2 = -self._last_params.L1 * np.cos(th1_l) - self._last_params.L2 * np.cos(th2_l)
        err_lin_m = np.hypot(tx2 - lx2, ty2 - ly2)

        self._last_ts = t_eval
        self._last_err_phys_m = err_phys_m
        self._last_err_const_m = err_const_m
        self._last_err_lin_m = err_lin_m

        self._plot_factory.safe_set_data(self._err_curve, t_eval, err_phys_m * 1000.0)
        self._plot_factory.safe_set_data(self._err_const_curve, t_eval, err_const_m * 1000.0)
        self._plot_factory.safe_set_data(self._err_lin_curve, t_eval, err_lin_m * 1000.0)

        # Log divergence curve
        state_diff = np.linalg.norm(traj_pred.states - traj_true.states, axis=1)
        d0 = max(float(np.linalg.norm(pert_state - self._last_state)), 1e-12)
        log_div = np.log(np.maximum(state_diff, 1e-12) / d0)
        self._plot_factory.safe_set_data(self._div_curve, t_eval, log_div)

        self._recompute_horizon_metrics()

    def _recompute_horizon_metrics(self) -> None:
        if self._last_ts is None or self._last_err_phys_m is None:
            return
        tol_m = self._tol_slider.value() / 1000.0
        sust = 0.10 if self._chk_sustained.isChecked() else 0.0

        rows = [
            ("Open-Loop Physics", self._last_err_phys_m, self._card_hz_phys),
            ("Linear Extrapolation", self._last_err_lin_m, self._card_hz_lin),
            ("Constant Angle", self._last_err_const_m, self._card_hz_const),
        ]
        phys_hz = None
        for r_idx, (name, err_m, card) in enumerate(rows):
            hz = compute_predictability_horizon(self._last_ts, err_m, tol_m, sustained_s=sust)
            if r_idx == 0:
                phys_hz = hz
            hz_str = f">{self._last_ts[-1]:.1f}" if hz is None else f"{hz:.3f}"
            card.set_value(hz_str)
            mae = float(np.mean(err_m) * 1000.0)
            rmse = float(np.sqrt(np.mean(err_m**2)) * 1000.0)
            mx = float(np.max(err_m) * 1000.0)
            if r_idx == 0:
                self._card_rmse.set_value(f"{rmse:.2f}")
            for c_idx, txt in enumerate((name, hz_str, f"{mae:.2f}", f"{rmse:.2f}", f"{mx:.2f}")):
                self._table.setItem(r_idx, c_idx, QTableWidgetItem(txt))
        self.horizonComputed.emit(phys_hz)

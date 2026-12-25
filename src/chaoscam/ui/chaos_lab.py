"""Tabbed Chaos Lab hosting Butterfly Effect, Chaos Map, Lyapunov, Phase Space, Energy, and Reverse Time."""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from chaoscam.contracts.parameters import PendulumParameters, SolverMethod
from chaoscam.core.config import DEFAULT_PALETTE
from chaoscam.physics.energy import build_energy_report
from chaoscam.ui._compute import (
    compute_benettin_lyapunov,
    compute_ftle_grid,
    compute_poincare_section,
    compute_rosenstein_lyapunov,
    compute_variational_lyapunov,
    integrate_trajectory,
    rk4_step_batch,
)
from chaoscam.ui.components.pendulum_canvas import PendulumCanvas
from chaoscam.ui.components.telemetry_card import TelemetryCard
from chaoscam.ui.themes.dark_lab import status_pill_style
from chaoscam.visualization.heatmap import create_chaos_image_item, map_values_to_rgba
from chaoscam.visualization.phase_plots import PhasePlotFactory, style_plot_item
from chaoscam.visualization.uncertainty_cloud import (
    compute_confidence_ellipse,
    compute_ensemble_spread,
)


class _FTLEWorker(QThread):
    """Background worker computing a real FTLE heatmap without freezing the UI."""

    progress = Signal(int)
    finishedMap = Signal(object, object, object)  # th1, th2, ftle_2d

    def __init__(self, params: PendulumParameters, resolution: int, horizon_s: float) -> None:
        super().__init__()
        self._params = params
        self._resolution = resolution
        self._horizon_s = horizon_s
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        th1, th2, ftle = compute_ftle_grid(
            self._params,
            resolution=self._resolution,
            horizon_s=self._horizon_s,
            progress_cb=lambda frac: self.progress.emit(int(frac * 100)),
            cancel_flag=lambda: self._cancelled,
        )
        if not self._cancelled:
            self.finishedMap.emit(th1, th2, ftle)


class ButterflyTab(QWidget):
    """Ensemble sensitivity explorer showing diverging cloud & confidence ellipse."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._params = PendulumParameters()
        self._base_state = np.array([2.25, 0.0, 2.35, 0.0], dtype=np.float64)
        self._ensemble: np.ndarray | None = None
        self._elapsed = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._step_ensemble)
        self._build_ui()
        self.reset_ensemble()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(10)
        ctrl.addWidget(QLabel("Ensemble:"))
        self._sl_n = QSlider(Qt.Orientation.Horizontal)
        self._sl_n.setRange(2, 200)
        self._sl_n.setValue(48)
        self._sl_n.setFixedWidth(130)
        self._sl_n.valueChanged.connect(lambda v: self._lbl_n.setText(str(v)))
        ctrl.addWidget(self._sl_n)
        self._lbl_n = QLabel("48")
        self._lbl_n.setObjectName("monoReadout")
        ctrl.addWidget(self._lbl_n)

        ctrl.addSpacing(10)
        ctrl.addWidget(QLabel("Perturbation:"))
        self._eps_combo = QComboBox()
        for label, val in [
            ("1e-2 rad", 1e-2),
            ("1e-3 rad", 1e-3),
            ("1e-4 rad", 1e-4),
            ("1e-5 rad", 1e-5),
            ("1e-6 rad", 1e-6),
            ("1e-8 rad", 1e-8),
        ]:
            self._eps_combo.addItem(label, val)
        self._eps_combo.setCurrentIndex(2)
        ctrl.addWidget(self._eps_combo)

        ctrl.addStretch(1)
        self._btn_toggle = QPushButton("Start Divergence")
        self._btn_toggle.setObjectName("primaryButton")
        self._btn_toggle.clicked.connect(self._toggle)
        self._btn_reset = QPushButton("Respawn Cloud")
        self._btn_reset.clicked.connect(self.reset_ensemble)
        ctrl.addWidget(self._btn_toggle)
        ctrl.addWidget(self._btn_reset)
        root.addLayout(ctrl)

        kpis = QGridLayout()
        kpis.setSpacing(8)
        self._card_t = TelemetryCard("Elapsed Time", "0.00", "s", accent="cyan")
        self._card_rms = TelemetryCard("Cloud RMS Spread", "0.00", "mm", accent="magenta")
        self._card_max = TelemetryCard("Max Separation", "0.00", "mm", accent="gold")
        self._card_members = TelemetryCard("Members", "48", "", accent="green")
        for i, c in enumerate((self._card_t, self._card_rms, self._card_max, self._card_members)):
            kpis.addWidget(c, 0, i)
        root.addLayout(kpis)

        cf = QFrame()
        cf.setObjectName("surfaceCard")
        cl = QVBoxLayout(cf)
        cl.setContentsMargins(4, 4, 4, 4)
        self.canvas = PendulumCanvas(interactive=False, primary_label="NOMINAL")
        cl.addWidget(self.canvas)
        root.addWidget(cf, 1)

    def sync_context(self, state: np.ndarray, params: PendulumParameters) -> None:
        self._base_state = np.asarray(state, dtype=np.float64).reshape(4).copy()
        self._params = params
        self.canvas.set_params(params)

    def _toggle(self) -> None:
        if self._timer.isActive():
            self._timer.stop()
            self._btn_toggle.setText("Resume Divergence")
        else:
            self._timer.start()
            self._btn_toggle.setText("Pause")

    def reset_ensemble(self) -> None:
        n = self._sl_n.value()
        eps = float(self._eps_combo.currentData())
        rng = np.random.default_rng(42)
        ens = np.repeat(self._base_state[np.newaxis, :], n, axis=0)
        # Keep index 0 as exact nominal trajectory
        if n > 1:
            offsets = rng.normal(0.0, eps, size=(n - 1, 2))
            ens[1:, 0] += offsets[:, 0]
            ens[1:, 2] += offsets[:, 1]
        self._ensemble = ens
        self._elapsed = 0.0
        self.canvas.clear_trails()
        self.canvas.set_params(self._params)
        self._render_ensemble()

    def _step_ensemble(self) -> None:
        if self._ensemble is None:
            return
        dt = 0.025
        sub = 5
        h = dt / sub
        for _ in range(sub):
            self._ensemble = rk4_step_batch(self._ensemble, h, self._params)
        self._elapsed += dt
        self._render_ensemble()

    def _render_ensemble(self) -> None:
        if self._ensemble is None:
            return
        p = self._params
        x1 = p.L1 * np.sin(self._ensemble[:, 0])
        y1 = -p.L1 * np.cos(self._ensemble[:, 0])
        x2 = x1 + p.L2 * np.sin(self._ensemble[:, 2])
        y2 = y1 - p.L2 * np.cos(self._ensemble[:, 2])
        pts = np.column_stack([x2, y2])

        self.canvas.set_state(self._ensemble[0], record_trail=True)
        # Render up to 36 ghost arms for clarity, all endpoints in cloud scatter
        step = max(1, (len(self._ensemble) - 1) // 36)
        self.canvas.set_perturbed_states(self._ensemble[1::step], record_trail=False)
        ell = compute_confidence_ellipse(pts, sigma_scale=2.0)
        self.canvas.set_uncertainty_cloud(pts, ell)

        spread = compute_ensemble_spread(pts)
        self._card_t.set_value(f"{self._elapsed:.2f}")
        self._card_rms.set_value(f"{spread['rms_m'] * 1000.0:.2f}")
        self._card_max.set_value(f"{spread['max_m'] * 1000.0:.2f}")
        self._card_members.set_value(str(len(self._ensemble)))

    def stop_timer(self) -> None:
        self._timer.stop()


class ChaosMapTab(QWidget):
    """Interactive clickable FTLE Chaos Map computed via background QThread."""

    launchStateRequested = Signal(object, object)  # (state, params)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._params = PendulumParameters()
        self._worker: _FTLEWorker | None = None
        self._last_ftle: np.ndarray | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(10)
        ctrl.addWidget(QLabel("Resolution:"))
        self._res_combo = QComboBox()
        for r in (20, 32, 48, 64):
            self._res_combo.addItem(f"{r}×{r}", r)
        self._res_combo.setCurrentIndex(1)
        ctrl.addWidget(self._res_combo)

        ctrl.addWidget(QLabel("Horizon:"))
        self._hz_combo = QComboBox()
        for h in (1.5, 2.5, 4.0):
            self._hz_combo.addItem(f"{h:.1f} s", h)
        self._hz_combo.setCurrentIndex(1)
        ctrl.addWidget(self._hz_combo)

        self._btn_compute = QPushButton("Compute FTLE Map")
        self._btn_compute.setObjectName("goldButton")
        self._btn_compute.clicked.connect(self.compute_map)
        ctrl.addWidget(self._btn_compute)

        self._progress = QProgressBar()
        self._progress.setFixedWidth(130)
        self._progress.setValue(0)
        ctrl.addWidget(self._progress)
        ctrl.addStretch(1)

        hint = QLabel("CLICK ANY POINT (θ1, θ2) TO LAUNCH SIMULATION")
        hint.setStyleSheet(status_pill_style("cyan"))
        ctrl.addWidget(hint)
        root.addLayout(ctrl)

        frame = QFrame()
        frame.setObjectName("surfaceCard")
        fl = QVBoxLayout(frame)
        fl.setContentsMargins(6, 6, 6, 6)
        self._plot_widget = pg.PlotWidget()
        self._plot_widget.setBackground(DEFAULT_PALETTE["surface"])
        self._plot = self._plot_widget.getPlotItem()
        style_plot_item(
            self._plot,
            title="Finite-Time Lyapunov Exponent Map  λ(θ1, θ2)",
            xlabel="θ1 (rad)",
            ylabel="θ2 (rad)",
            show_grid=False,
        )
        self._img = create_chaos_image_item(
            bounds=(-math.pi, -math.pi, 2 * math.pi, 2 * math.pi)
        )
        self._plot.addItem(self._img)
        self._plot.setXRange(-math.pi, math.pi, padding=0.02)
        self._plot.setYRange(-math.pi, math.pi, padding=0.02)
        self._plot_widget.scene().sigMouseClicked.connect(self._on_map_clicked)
        fl.addWidget(self._plot_widget)
        root.addWidget(frame, 1)

        self._status_lbl = QLabel("Ready — click 'Compute FTLE Map' to integrate the grid.")
        self._status_lbl.setObjectName("secondaryText")
        root.addWidget(self._status_lbl)

    def sync_params(self, params: PendulumParameters) -> None:
        self._params = params

    def compute_map(self, *, synchronous: bool = False) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(2000)

        res = int(self._res_combo.currentData())
        hz = float(self._hz_combo.currentData())
        if synchronous:
            th1, th2, ftle = compute_ftle_grid(self._params, resolution=res, horizon_s=hz)
            self._apply_map(th1, th2, ftle)
            return

        self._btn_compute.setEnabled(False)
        self._progress.setValue(0)
        self._status_lbl.setText(f"Computing {res}×{res} FTLE grid over {hz:.1f}s (background thread)...")
        self._worker = _FTLEWorker(self._params, res, hz)
        self._worker.progress.connect(self._progress.setValue)
        self._worker.finishedMap.connect(self._apply_map)
        self._worker.start()

    def _apply_map(self, _th1: np.ndarray, _th2: np.ndarray, ftle: np.ndarray) -> None:
        from PySide6.QtCore import QRectF

        self._last_ftle = ftle
        lo = float(np.percentile(ftle, 2))
        hi = float(np.percentile(ftle, 98))
        rgba = map_values_to_rgba(ftle, vmin=lo, vmax=max(lo + 1e-6, hi), palette="chaos_lab")
        self._img.setImage(rgba, autoLevels=False)
        self._img.setRect(QRectF(-math.pi, -math.pi, 2.0 * math.pi, 2.0 * math.pi))
        self._btn_compute.setEnabled(True)
        self._progress.setValue(100)
        mx = float(np.max(ftle))
        med = float(np.median(ftle))
        self._status_lbl.setText(
            f"FTLE map complete ({ftle.shape[0]}×{ftle.shape[1]}) — median λ={med:.3f} s⁻¹, max λ={mx:.3f} s⁻¹."
        )

    def _on_map_clicked(self, event) -> None:
        scene_pos = event.scenePos()
        if not self._plot.sceneBoundingRect().contains(scene_pos):
            return
        pt = self._plot.vb.mapSceneToView(scene_pos)
        th1 = float(np.clip(pt.x(), -math.pi, math.pi))
        th2 = float(np.clip(pt.y(), -math.pi, math.pi))
        state = np.array([th1, 0.0, th2, 0.0], dtype=np.float64)
        self._status_lbl.setText(f"Launched simulation at θ1={th1:+.2f} rad, θ2={th2:+.2f} rad.")
        self.launchStateRequested.emit(state, self._params)

    def shutdown(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(1500)


class LyapunovTab(QWidget):
    """Benettin, Variational QR, and Rosenstein Lyapunov exponent estimators."""

    lyapunovUpdated = Signal(object)  # LyapunovResult

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._params = PendulumParameters()
        self._state = np.array([2.25, 0.0, 2.35, 0.0], dtype=np.float64)
        self._factory = PhasePlotFactory()
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(8)
        ctrl.addWidget(QLabel("Duration:"))
        self._dur_combo = QComboBox()
        for d in (8.0, 16.0, 25.0):
            self._dur_combo.addItem(f"{d:.0f} s", d)
        self._dur_combo.setCurrentIndex(1)
        ctrl.addWidget(self._dur_combo)

        self._btn_ben = QPushButton("Run Benettin")
        self._btn_ben.setObjectName("primaryButton")
        self._btn_ben.clicked.connect(lambda: self.run_method("benettin"))
        self._btn_var = QPushButton("Run Variational QR")
        self._btn_var.clicked.connect(lambda: self.run_method("variational_qr"))
        self._btn_ros = QPushButton("Run Rosenstein")
        self._btn_ros.clicked.connect(lambda: self.run_method("rosenstein"))
        for b in (self._btn_ben, self._btn_var, self._btn_ros):
            ctrl.addWidget(b)
        ctrl.addStretch(1)

        self._status_pill = QLabel("NOT COMPUTED")
        self._status_pill.setStyleSheet(status_pill_style("text_secondary"))
        ctrl.addWidget(self._status_pill)
        root.addLayout(ctrl)

        kpis = QGridLayout()
        kpis.setSpacing(8)
        self._card_lam = TelemetryCard("Largest λ₁", "—", "1/s", accent="green", badge="IDLE")
        self._card_ci = TelemetryCard("95% CI", "—", "1/s", accent="cyan")
        self._card_sum = TelemetryCard("Spectrum Sum", "—", "1/s", accent="gold")
        self._card_method = TelemetryCard("Active Method", "—", "", accent="magenta")
        for i, c in enumerate((self._card_lam, self._card_ci, self._card_sum, self._card_method)):
            kpis.addWidget(c, 0, i)
        root.addLayout(kpis)

        pf = QFrame()
        pf.setObjectName("surfaceCard")
        pl = QVBoxLayout(pf)
        pl.setContentsMargins(6, 6, 6, 6)
        self._plot_widget, self._curve, _ = self._factory.create_lyapunov_plot()
        pl.addWidget(self._plot_widget)
        root.addWidget(pf, 1)

        self._notes = QLabel(
            "Positive λ₁ indicates exponential sensitivity; regular or short signals honestly report 'inconclusive'."
        )
        self._notes.setObjectName("secondaryText")
        root.addWidget(self._notes)

    def sync_context(self, state: np.ndarray, params: PendulumParameters) -> None:
        self._state = np.asarray(state, dtype=np.float64).reshape(4).copy()
        self._params = params

    def run_method(self, method: str) -> None:
        dur = float(self._dur_combo.currentData())
        if method == "benettin":
            res = compute_benettin_lyapunov(self._state, self._params, duration_s=dur)
        elif method == "variational_qr":
            res = compute_variational_lyapunov(self._state, self._params, duration_s=dur)
        else:
            traj = integrate_trajectory(
                self._state, (0.0, dur), self._params, method=SolverMethod.RK45, dt=0.02
            )
            res = compute_rosenstein_lyapunov(traj.timestamps, traj.theta2)

        color = {"converged": "green", "inconclusive": "gold", "failed": "red"}.get(res.status, "text_secondary")
        self._status_pill.setText(res.status.upper())
        self._status_pill.setStyleSheet(status_pill_style(color))
        self._card_lam.set_value("—" if res.exponent is None else f"{res.exponent:+.3f}", accent=color)
        self._card_lam.set_badge(res.status.upper(), color)
        self._card_method.set_value(method.replace("_", " ").upper())

        if res.confidence_interval is not None:
            lo, hi = res.confidence_interval
            self._card_ci.set_value(f"[{lo:+.2f}, {hi:+.2f}]")
        else:
            self._card_ci.set_value("—")

        if res.spectrum is not None:
            self._card_sum.set_value(f"{sum(res.spectrum):+.4f}")
        else:
            self._card_sum.set_value("—")

        if res.time_series_t is not None and res.time_series_lambda is not None:
            self._factory.safe_set_data(self._curve, res.time_series_t, res.time_series_lambda)
        self._notes.setText(res.notes)
        self.lyapunovUpdated.emit(res)


class PhaseSpaceTab(QWidget):
    """Phase portraits and Poincaré section (θ1 = 0, ω1 > 0)."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._factory = PhasePlotFactory()
        self._params = PendulumParameters()
        self._state = np.array([2.25, 0.0, 2.35, 0.0], dtype=np.float64)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        ctrl = QHBoxLayout()
        lbl = QLabel("Integrate trajectory to populate phase portraits & Poincaré section:")
        lbl.setObjectName("secondaryText")
        ctrl.addWidget(lbl)
        ctrl.addStretch(1)
        btn = QPushButton("Compute 15 s Portrait")
        btn.setObjectName("primaryButton")
        btn.clicked.connect(self.compute_portrait)
        ctrl.addWidget(btn)
        root.addLayout(ctrl)

        grid = QGridLayout()
        grid.setSpacing(8)
        w1, self._c_th1w1 = self._factory.create_theta_omega_plot(1)
        w2, self._c_th2w2 = self._factory.create_theta_omega_plot(2)
        w3, self._c_th1th2 = self._factory.create_theta1_theta2_plot()
        w4, self._poincare_scatter = self._factory.create_poincare_plot()
        grid.addWidget(w1, 0, 0)
        grid.addWidget(w2, 0, 1)
        grid.addWidget(w3, 1, 0)
        grid.addWidget(w4, 1, 1)
        root.addLayout(grid, 1)

    def sync_context(self, state: np.ndarray, params: PendulumParameters) -> None:
        self._state = np.asarray(state, dtype=np.float64).reshape(4).copy()
        self._params = params

    def compute_portrait(self, *, duration_s: float = 15.0) -> None:
        traj = integrate_trajectory(
            self._state, (0.0, duration_s), self._params, method=SolverMethod.RK45, dt=0.015
        )
        th1_w = np.arctan2(np.sin(traj.theta1), np.cos(traj.theta1))
        th2_w = np.arctan2(np.sin(traj.theta2), np.cos(traj.theta2))
        self._factory.safe_set_data(self._c_th1w1, th1_w, traj.omega1)
        self._factory.safe_set_data(self._c_th2w2, th2_w, traj.omega2)
        self._factory.safe_set_data(self._c_th1th2, th1_w, th2_w)
        pts = compute_poincare_section(traj.states)
        if len(pts) > 0:
            self._poincare_scatter.setData(pts[:, 0], pts[:, 1])
        else:
            self._poincare_scatter.setData([], [])


class EnergyLabTab(QWidget):
    """Energy decomposition (T, V, E) and conservation / dissipation residual diagnostics."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._factory = PhasePlotFactory()
        self._params = PendulumParameters()
        self._state = np.array([2.25, 0.0, 2.35, 0.0], dtype=np.float64)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("Solver:"))
        self._solver_combo = QComboBox()
        for sm in SolverMethod:
            self._solver_combo.addItem(sm.value, sm)
        ctrl.addWidget(self._solver_combo)
        ctrl.addStretch(1)
        btn = QPushButton("Audit Energy (10 s)")
        btn.setObjectName("primaryButton")
        btn.clicked.connect(self.run_audit)
        ctrl.addWidget(btn)
        root.addLayout(ctrl)

        kpis = QGridLayout()
        kpis.setSpacing(8)
        self._card_e0 = TelemetryCard("Initial Energy E₀", "—", "J", accent="white")
        self._card_drift = TelemetryCard("Max |ΔE|", "—", "J", accent="cyan")
        self._card_rel = TelemetryCard("Relative Drift", "—", "%", accent="green")
        self._card_mode = TelemetryCard("Regime", "Conservative", "", accent="gold")
        for i, c in enumerate((self._card_e0, self._card_drift, self._card_rel, self._card_mode)):
            kpis.addWidget(c, 0, i)
        root.addLayout(kpis)

        self._e_widget, self._e_curves = self._factory.create_energy_plot()
        root.addWidget(self._e_widget, 1)

    def sync_context(self, state: np.ndarray, params: PendulumParameters) -> None:
        self._state = np.asarray(state, dtype=np.float64).reshape(4).copy()
        self._params = params

    def run_audit(self) -> None:
        method = self._solver_combo.currentData()
        traj = integrate_trajectory(self._state, (0.0, 10.0), self._params, method=method, dt=0.015)
        rep = build_energy_report(traj.timestamps, traj.states, self._params)
        self._factory.safe_set_data(self._e_curves["kinetic"], rep.timestamps, rep.kinetic_total)
        self._factory.safe_set_data(self._e_curves["potential"], rep.timestamps, rep.potential)
        self._factory.safe_set_data(self._e_curves["total"], rep.timestamps, rep.total)

        self._card_e0.set_value(f"{rep.initial_energy:+.4f}")
        self._card_drift.set_value(f"{rep.max_drift:.2e}")
        self._card_rel.set_value(f"{rep.relative_drift * 100.0:.4f}")
        self._card_mode.set_value("Conservative" if self._params.is_conservative else "Dissipative")


class ReverseTimeTab(QWidget):
    """Arrow of Time: forward integration then exact time reversal to initial state."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._factory = PhasePlotFactory()
        self._params = PendulumParameters()
        self._state = np.array([2.25, 0.0, 2.35, 0.0], dtype=np.float64)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        ctrl = QHBoxLayout()
        lbl = QLabel("Integrate forward +T, flip velocities (ω → −ω), integrate again +T to test reversibility.")
        lbl.setObjectName("secondaryText")
        ctrl.addWidget(lbl)
        ctrl.addStretch(1)
        self._t_combo = QComboBox()
        for t_s in (2.0, 4.0, 6.0):
            self._t_combo.addItem(f"T = {t_s:.0f} s", t_s)
        self._t_combo.setCurrentIndex(1)
        ctrl.addWidget(self._t_combo)
        btn = QPushButton("Run Arrow of Time")
        btn.setObjectName("goldButton")
        btn.clicked.connect(self.run_reversal)
        ctrl.addWidget(btn)
        root.addLayout(ctrl)

        kpis = QGridLayout()
        kpis.setSpacing(8)
        self._card_cons = TelemetryCard("Conservative Return Err", "—", "rad", accent="green")
        self._card_pert = TelemetryCard("Perturbed (1e-4) Return Err", "—", "rad", accent="magenta")
        self._card_damp = TelemetryCard("Damped (c=0.01) Return Err", "—", "rad", accent="red")
        for i, c in enumerate((self._card_cons, self._card_pert, self._card_damp)):
            kpis.addWidget(c, 0, i)
        root.addLayout(kpis)

        self._plot_widget, self._curve_cons, _ = self._factory.create_prediction_error_plot()
        self._plot_widget.getPlotItem().setTitle(
            "Reversal State Error vs Forward Path", color=DEFAULT_PALETTE["white"], size="10pt"
        )
        self._plot_widget.getPlotItem().setLabel("left", "‖x_rev(t) − x_fwd(T−t)‖ (rad)")
        self._curve_pert = self._plot_widget.getPlotItem().plot(
            pen=pg.mkPen(DEFAULT_PALETTE["magenta"], width=1.6), name="Perturbed"
        )
        root.addWidget(self._plot_widget, 1)

    def sync_context(self, state: np.ndarray, params: PendulumParameters) -> None:
        self._state = np.asarray(state, dtype=np.float64).reshape(4).copy()
        self._params = params

    def run_reversal(self) -> None:
        t_dur = float(self._t_combo.currentData())
        t_eval = np.linspace(0.0, t_dur, 181)
        # 1. Conservative exact reversal
        p_cons = PendulumParameters(
            m1=self._params.m1, m2=self._params.m2,
            L1=self._params.L1, L2=self._params.L2, g=self._params.g,
        )
        fwd = integrate_trajectory(self._state, (0.0, t_dur), p_cons, method=SolverMethod.DOP853, t_eval=t_eval)
        flip = fwd.states[-1].copy()
        flip[1] *= -1.0
        flip[3] *= -1.0
        bwd = integrate_trajectory(flip, (0.0, t_dur), p_cons, method=SolverMethod.DOP853, t_eval=t_eval)
        rev_matched = bwd.states.copy()
        rev_matched[:, 1] *= -1.0
        rev_matched[:, 3] *= -1.0
        err_cons = np.linalg.norm(rev_matched - fwd.states[::-1], axis=1)

        # 2. Tiny 1e-4 rad perturbation at reversal
        flip_p = flip + np.array([1e-4, 0.0, -1e-4, 0.0])
        bwd_p = integrate_trajectory(flip_p, (0.0, t_dur), p_cons, method=SolverMethod.DOP853, t_eval=t_eval)
        rev_p = bwd_p.states.copy()
        rev_p[:, 1] *= -1.0
        rev_p[:, 3] *= -1.0
        err_pert = np.linalg.norm(rev_p - fwd.states[::-1], axis=1)

        # 3. Damped irreversible case
        p_damp = PendulumParameters(
            m1=self._params.m1, m2=self._params.m2,
            L1=self._params.L1, L2=self._params.L2, g=self._params.g, c1=0.01, c2=0.01,
        )
        fwd_d = integrate_trajectory(self._state, (0.0, t_dur), p_damp, method=SolverMethod.DOP853, t_eval=t_eval)
        flip_d = fwd_d.states[-1].copy()
        flip_d[1] *= -1.0
        flip_d[3] *= -1.0
        bwd_d = integrate_trajectory(flip_d, (0.0, t_dur), p_damp, method=SolverMethod.DOP853, t_eval=t_eval)
        rev_d = bwd_d.states.copy()
        rev_d[:, 1] *= -1.0
        rev_d[:, 3] *= -1.0
        err_damp_final = float(np.linalg.norm(rev_d[-1] - fwd_d.states[0]))

        self._card_cons.set_value(f"{float(err_cons[-1]):.2e}")
        self._card_pert.set_value(f"{float(err_pert[-1]):.3f}")
        self._card_damp.set_value(f"{err_damp_final:.3f}")
        self._factory.safe_set_data(self._curve_cons, t_eval, err_cons)
        self._factory.safe_set_data(self._curve_pert, t_eval, err_pert)


class ChaosLabView(QWidget):
    """Unified tabbed Chaos Lab hosting all 6 nonlinear dynamics tools."""

    launchStateRequested = Signal(object, object)
    lyapunovUpdated = Signal(object)

    TAB_NAMES = [
        "Butterfly Effect",
        "Chaos Map",
        "Lyapunov Lab",
        "Phase Space",
        "Energy Lab",
        "Reverse Time",
    ]

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        hdr = QLabel("Nonlinear Dynamics & Chaos Lab")
        hdr.setObjectName("sectionTitle")
        root.addWidget(hdr)

        self.tabs = QTabWidget()
        self.butterfly_tab = ButterflyTab()
        self.chaos_map_tab = ChaosMapTab()
        self.lyapunov_tab = LyapunovTab()
        self.phase_tab = PhaseSpaceTab()
        self.energy_tab = EnergyLabTab()
        self.reverse_tab = ReverseTimeTab()

        self.chaos_map_tab.launchStateRequested.connect(self.launchStateRequested.emit)
        self.lyapunov_tab.lyapunovUpdated.connect(self.lyapunovUpdated.emit)

        for name, widget in zip(
            self.TAB_NAMES,
            (
                self.butterfly_tab,
                self.chaos_map_tab,
                self.lyapunov_tab,
                self.phase_tab,
                self.energy_tab,
                self.reverse_tab,
            ),
        ):
            self.tabs.addTab(widget, name)
        root.addWidget(self.tabs, 1)

    def select_tab(self, name: str) -> None:
        if name in self.TAB_NAMES:
            self.tabs.setCurrentIndex(self.TAB_NAMES.index(name))

    def sync_context(self, state: np.ndarray, params: PendulumParameters) -> None:
        self.butterfly_tab.sync_context(state, params)
        self.chaos_map_tab.sync_params(params)
        self.lyapunov_tab.sync_context(state, params)
        self.phase_tab.sync_context(state, params)
        self.energy_tab.sync_context(state, params)
        self.reverse_tab.sync_context(state, params)

    def shutdown(self) -> None:
        self.butterfly_tab.stop_timer()
        self.chaos_map_tab.shutdown()

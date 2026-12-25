"""Main desktop application window for ChaosCam."""

from __future__ import annotations

import json
import math
import time
from collections import deque
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QIcon, QKeySequence
from PySide6.QtWidgets import (
    QButtonGroup,
    QDockWidget,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from chaoscam.contracts.diagnostics import CalibrationData, LyapunovResult
from chaoscam.contracts.parameters import PendulumParameters, SolverMethod
from chaoscam.core.config import DEFAULT_PALETTE, AppConfig
from chaoscam.experiments.guided_experiments import list_experiments
from chaoscam.physics.energy import compute_energy
from chaoscam.ui._compute import SIMULATION_PRESETS, integrate_trajectory, step_state
from chaoscam.ui.calibration import CalibrationView
from chaoscam.ui.chaos_lab import ChaosLabView
from chaoscam.ui.components.telemetry_card import TelemetryCard
from chaoscam.ui.dashboard import DashboardView
from chaoscam.ui.digital_twin import DigitalTwinView
from chaoscam.ui.live_experiment import LiveExperimentView
from chaoscam.ui.prediction_lab import PredictionLabView
from chaoscam.ui.settings import SettingsView
from chaoscam.ui.simulation import SimulationView
from chaoscam.ui.themes.dark_lab import build_dark_lab_stylesheet, status_pill_style
from chaoscam.visualization.pendulum_renderer import state_to_positions
from chaoscam.visualization.phase_plots import PhasePlotFactory, configure_pyqtgraph

SIDEBAR_ITEMS: list[tuple[str, str]] = [
    ("Dashboard", "CORE LAB"),
    ("Live Experiment", "CORE LAB"),
    ("Simulation", "CORE LAB"),
    ("Digital Twin", "CORE LAB"),
    ("Predictions", "CORE LAB"),
    ("Butterfly Effect", "CHAOS LAB"),
    ("Chaos Map", "CHAOS LAB"),
    ("Lyapunov Lab", "CHAOS LAB"),
    ("Phase Space", "CHAOS LAB"),
    ("Energy Lab", "CHAOS LAB"),
    ("Reverse Time", "CHAOS LAB"),
    ("Experiments", "RECORDS"),
    ("Reports", "RECORDS"),
    ("Calibration", "SYSTEM"),
    ("Settings", "SYSTEM"),
]


class _ExperimentsView(QWidget):
    """Displays real guided experimental protocols from chaoscam.experiments."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        t = QLabel("Guided Experiments")
        t.setObjectName("sectionTitle")
        st = QLabel("Structured laboratory protocols with real scientific objectives and acceptance checks.")
        st.setObjectName("sectionSubtitle")
        root.addWidget(t)
        root.addWidget(st)

        table = QTableWidget()
        table.setAlternatingRowColors(True)
        table.setColumnCount(4)
        table.setHorizontalHeaderLabels(["ID", "Protocol", "Goal", "Notes"])
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)

        try:
            specs = list_experiments()
        except Exception:
            specs = []
        table.setRowCount(len(specs))
        for r, spec in enumerate(specs):
            exp_id = str(getattr(spec, "experiment_id", getattr(spec, "id", r + 1)))
            title = str(getattr(spec, "title", getattr(spec, "name", "")))
            goal = str(getattr(spec, "objective", getattr(spec, "description", "")))
            notes = str(getattr(spec, "expected_observation", getattr(spec, "notes", "")))
            for c, val in enumerate((exp_id, title, goal, notes)):
                table.setItem(r, c, QTableWidgetItem(val))
        root.addWidget(table, 1)


class _ReportsView(QWidget):
    """Export real simulation history & diagnostics to JSON/CSV."""

    def __init__(self, export_cb, parent=None) -> None:
        super().__init__(parent)
        self._export_cb = export_cb
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        t = QLabel("Scientific Reports & Data Export")
        t.setObjectName("sectionTitle")
        st = QLabel("Export live simulation trajectories, energy audits, and parameters with explicit provenance.")
        st.setObjectName("sectionSubtitle")
        root.addWidget(t)
        root.addWidget(st)

        row = QHBoxLayout()
        btn_csv = QPushButton("Export Trajectory CSV...")
        btn_csv.setObjectName("primaryButton")
        btn_csv.clicked.connect(lambda: self._export_cb("csv"))
        btn_json = QPushButton("Export Session JSON...")
        btn_json.clicked.connect(lambda: self._export_cb("json"))
        row.addWidget(btn_csv)
        row.addWidget(btn_json)
        row.addStretch(1)
        root.addLayout(row)

        self._log = QTextEdit()
        self._log.setReadOnly(True)
        self._log.setPlaceholderText("Export activity and report summaries appear here.")
        root.addWidget(self._log, 1)

    def append_log(self, msg: str) -> None:
        self._log.append(msg)


class ChaosCamMainWindow(QMainWindow):
    """Full cinematic dark scientific laboratory window for ChaosCam."""

    def __init__(self, config: AppConfig | None = None, *, start_timer: bool = True) -> None:
        super().__init__()
        configure_pyqtgraph()

        self._config = config or AppConfig()
        self.setWindowTitle("ChaosCam — How far into the future can physics see?")
        self.resize(1460, 900)
        self.setMinimumSize(1080, 680)

        icon_path = Path(__file__).resolve().parents[3] / "assets" / "icon.svg"
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))

        self.setStyleSheet(build_dark_lab_stylesheet())

        # Core real physics state
        preset = SIMULATION_PRESETS["High-Energy Chaotic Flip"]
        self._params: PendulumParameters = preset.params
        self._solver: SolverMethod = SolverMethod.DOP853
        self._state: np.ndarray = np.array(preset.state0, dtype=np.float64)
        self._twin_state: np.ndarray = self._state + np.array([1e-4, 0.0, -1e-4, 0.0], dtype=np.float64)
        self._initial_state: np.ndarray = self._state.copy()
        self._sim_time: float = 0.0
        self._time_scale: float = 1.0
        self._running: bool = True
        self._calibration: CalibrationData | None = None
        self._last_horizon_s: float | None = None
        self._last_lyapunov: LyapunovResult | None = None
        self._active_section: str = "Dashboard"

        # Rolling history buffers for live PyQtGraph scientific plots
        maxlen = 480
        self._hist_t: deque[float] = deque(maxlen=maxlen)
        self._hist_s: deque[np.ndarray] = deque(maxlen=maxlen)
        self._hist_e_k: deque[float] = deque(maxlen=maxlen)
        self._hist_e_v: deque[float] = deque(maxlen=maxlen)
        self._hist_e_tot: deque[float] = deque(maxlen=maxlen)
        self._hist_div: deque[float] = deque(maxlen=maxlen)
        self._hist_err_mm: deque[float] = deque(maxlen=maxlen)
        self._last_tick_wall = time.perf_counter()
        self._fps_ema = 0.0
        self._plot_tick = 0

        self._plot_factory = PhasePlotFactory()

        self._build_layout()
        self._setup_shortcuts()
        self._record_history_sample()
        self._refresh_telemetry()
        self._refresh_bottom_plots()

        # Real-time physics loop (~30 Hz smooth UI cadence)
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._on_physics_tick)
        if start_timer:
            self._timer.start()

    # ---- construction ----

    def _build_layout(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # 1. Top toolbar
        outer.addWidget(self._build_top_bar())

        # 2. Middle 3-column body: Sidebar | Stacked Views | Right Telemetry
        mid = QHBoxLayout()
        mid.setContentsMargins(0, 0, 0, 0)
        mid.setSpacing(0)

        mid.addWidget(self._build_sidebar())

        self._stack = QStackedWidget()
        self.dashboard_view = DashboardView()
        self.live_view = LiveExperimentView()
        self.simulation_view = SimulationView()
        self.twin_view = DigitalTwinView()
        self.prediction_view = PredictionLabView()
        self.chaos_lab_view = ChaosLabView()
        self.experiments_view = _ExperimentsView()
        self.reports_view = _ReportsView(self._export_session)
        self.calibration_view = CalibrationView()
        self.settings_view = SettingsView(self._config)

        for w in (
            self.dashboard_view,
            self.live_view,
            self.simulation_view,
            self.twin_view,
            self.prediction_view,
            self.chaos_lab_view,
            self.experiments_view,
            self.reports_view,
            self.calibration_view,
            self.settings_view,
        ):
            self._stack.addWidget(w)

        mid.addWidget(self._stack, 1)

        self._telemetry_panel = self._build_telemetry_panel()
        mid.addWidget(self._telemetry_panel)
        outer.addLayout(mid, 1)

        # 3. Bottom dockable PyQtGraph scientific plots
        self._bottom_dock = self._build_bottom_dock()
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self._bottom_dock)

        # Wire inter-view signals
        self.dashboard_view.navigateRequested.connect(self.navigate_to)
        self.simulation_view.paramsChanged.connect(self._on_params_changed)
        self.simulation_view.solverChanged.connect(self._on_solver_changed)
        self.simulation_view.timeScaleChanged.connect(self._on_time_scale_changed)
        self.simulation_view.stateChanged.connect(self._on_state_edited)
        self.simulation_view.playPauseToggled.connect(self.toggle_running)
        self.simulation_view.stepRequested.connect(self.step_once)
        self.simulation_view.resetRequested.connect(self.reset_simulation)
        self.prediction_view.horizonComputed.connect(self._on_horizon_computed)
        self.chaos_lab_view.launchStateRequested.connect(self._on_launch_from_map)
        self.chaos_lab_view.lyapunovUpdated.connect(self._on_lyapunov_updated)
        self.calibration_view.calibrationUpdated.connect(self._on_calibration_updated)
        self.live_view.cameraStatusChanged.connect(self._on_camera_status)
        self.live_view.recordingChanged.connect(self._on_recording_status)

        self.statusBar().showMessage("ChaosCam ready — real Lagrangian DOP853 solver active.")

        # Default start view: Simulation or Dashboard (let's show Dashboard first)
        self.navigate_to("Dashboard")

    def _build_top_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("topBar")
        bar.setFixedHeight(48)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(14, 6, 14, 6)
        lay.setSpacing(8)

        # Compact status indicators
        self._pill_cam = QLabel("CAM: OFFLINE")
        self._pill_cam.setStyleSheet(status_pill_style("text_secondary"))
        self._pill_fps = QLabel("FPS: —")
        self._pill_fps.setStyleSheet(status_pill_style("cyan"))
        self._pill_model = QLabel("MODEL: POINT MASS")
        self._pill_model.setStyleSheet(status_pill_style("white"))
        self._pill_solver = QLabel("SOLVER: DOP853")
        self._pill_solver.setStyleSheet(status_pill_style("gold"))
        self._pill_rec = QLabel("REC: IDLE")
        self._pill_rec.setStyleSheet(status_pill_style("text_secondary"))
        self._pill_qual = QLabel("TRACK: —")
        self._pill_qual.setStyleSheet(status_pill_style("text_secondary"))

        for pill in (
            self._pill_cam,
            self._pill_fps,
            self._pill_model,
            self._pill_solver,
            self._pill_rec,
            self._pill_qual,
        ):
            lay.addWidget(pill)

        lay.addStretch(1)

        self._btn_top_run = QPushButton("Pause")
        self._btn_top_run.setObjectName("primaryButton")
        self._btn_top_run.clicked.connect(self.toggle_running)
        btn_reset = QPushButton("Reset")
        btn_reset.clicked.connect(self.reset_simulation)
        btn_export = QPushButton("Export")
        btn_export.clicked.connect(lambda: self.navigate_to("Reports"))
        btn_full = QPushButton("Fullscreen (F11)")
        btn_full.clicked.connect(self.toggle_fullscreen_presentation)

        for b in (self._btn_top_run, btn_reset, btn_export, btn_full):
            lay.addWidget(b)
        return bar

    def _build_sidebar(self) -> QFrame:
        sb = QFrame()
        sb.setObjectName("sidebar")
        sb.setFixedWidth(188)
        lay = QVBoxLayout(sb)
        lay.setContentsMargins(0, 12, 0, 10)
        lay.setSpacing(2)

        # Brand mark
        brand_box = QVBoxLayout()
        brand_box.setContentsMargins(14, 0, 12, 10)
        brand_box.setSpacing(1)
        b_title = QLabel("CHAOSCAM")
        b_title.setObjectName("brandTitle")
        b_sub = QLabel("PHYSICS PREDICTION LAB")
        b_sub.setObjectName("brandSubtitle")
        brand_box.addWidget(b_title)
        brand_box.addWidget(b_sub)
        lay.addLayout(brand_box)

        self._nav_group = QButtonGroup(self)
        self._nav_group.setExclusive(True)
        self._nav_buttons: dict[str, QPushButton] = {}

        last_cat = ""
        for name, cat in SIDEBAR_ITEMS:
            if cat != last_cat:
                cat_lbl = QLabel(cat)
                cat_lbl.setStyleSheet(
                    f"color: {DEFAULT_PALETTE['text_secondary']}; font-size: 9px; font-weight: 700;"
                    "letter-spacing: 1.0px; padding: 8px 14px 2px 14px; background: transparent;"
                )
                lay.addWidget(cat_lbl)
                last_cat = cat
            btn = QPushButton(name)
            btn.setObjectName("navButton")
            btn.setCheckable(True)
            btn.clicked.connect(lambda _c=False, n=name: self.navigate_to(n))
            self._nav_group.addButton(btn)
            self._nav_buttons[name] = btn
            lay.addWidget(btn)

        lay.addStretch(1)
        return sb

    def _build_telemetry_panel(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("telemetryPanel")
        panel.setFixedWidth(220)
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(6)

        hdr = QLabel("LIVE TELEMETRY")
        hdr.setObjectName("panelHeader")
        lay.addWidget(hdr)

        self._t_th1 = TelemetryCard("θ₁ (upper)", "+0.000", "rad", accent="cyan")
        self._t_th2 = TelemetryCard("θ₂ (lower)", "+0.000", "rad", accent="gold")
        self._t_w1 = TelemetryCard("ω₁", "+0.000", "rad/s", accent="cyan")
        self._t_w2 = TelemetryCard("ω₂", "+0.000", "rad/s", accent="magenta")
        self._t_energy = TelemetryCard("ENERGY E", "+0.0000", "J", accent="white")
        self._t_error = TelemetryCard("TWIN Δr₂", "0.00", "mm", accent="red")
        self._t_horizon = TelemetryCard("HORIZON", "—", "s", accent="gold")
        self._t_lambda = TelemetryCard("λ₁ EST.", "—", "1/s", accent="green")
        self._t_unc = TelemetryCard("UNCERTAINTY", "1e-4", "rad", accent="magenta")
        self._t_calib = TelemetryCard("CALIBRATION", "Uncalib.", "", accent="text_secondary")

        for c in (
            self._t_th1,
            self._t_th2,
            self._t_w1,
            self._t_w2,
            self._t_energy,
            self._t_error,
            self._t_horizon,
            self._t_lambda,
            self._t_unc,
            self._t_calib,
        ):
            lay.addWidget(c)
        lay.addStretch(1)
        scroll.setWidget(inner)
        outer.addWidget(scroll)
        return panel

    def _build_bottom_dock(self) -> QDockWidget:
        dock = QDockWidget("SCIENTIFIC DIAGNOSTICS", self)
        dock.setObjectName("scientificPlotsDock")
        dock.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea | Qt.DockWidgetArea.TopDockWidgetArea)
        dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetClosable
        )

        tabs = QTabWidget()
        tabs.setMinimumHeight(185)
        tabs.setMaximumHeight(240)

        w_ang, self._d_ang = self._plot_factory.create_angle_time_plot()
        w_vel, self._d_vel = self._plot_factory.create_velocity_time_plot()
        w_err, self._d_err, self._d_err_tol = self._plot_factory.create_prediction_error_plot()
        self._d_err_tol.setValue(10.0)
        w_eng, self._d_eng = self._plot_factory.create_energy_plot()
        w_div, self._d_div = self._plot_factory.create_log_divergence_plot()
        w_phs, self._d_phs = self._plot_factory.create_theta_omega_plot(2)

        tabs.addTab(w_ang, "Angles")
        tabs.addTab(w_vel, "Velocities")
        tabs.addTab(w_err, "Error")
        tabs.addTab(w_eng, "Energy")
        tabs.addTab(w_div, "Divergence")
        tabs.addTab(w_phs, "Phase Space")

        dock.setWidget(tabs)
        return dock

    def _setup_shortcuts(self) -> None:
        fs_act = QAction("Fullscreen", self)
        fs_act.setShortcut(QKeySequence("F11"))
        fs_act.triggered.connect(self.toggle_fullscreen_presentation)
        self.addAction(fs_act)

        space_act = QAction("Play/Pause", self)
        space_act.setShortcut(QKeySequence("Space"))
        space_act.triggered.connect(self.toggle_running)
        self.addAction(space_act)

    # ---- navigation ----

    def navigate_to(self, section: str) -> None:
        """Switch main workspace to any of the 15 sidebar sections."""
        self._active_section = section
        if section in self._nav_buttons:
            self._nav_buttons[section].setChecked(True)

        mapping = {
            "Dashboard": self.dashboard_view,
            "Live Experiment": self.live_view,
            "Simulation": self.simulation_view,
            "Digital Twin": self.twin_view,
            "Predictions": self.prediction_view,
            "Experiments": self.experiments_view,
            "Reports": self.reports_view,
            "Calibration": self.calibration_view,
            "Settings": self.settings_view,
        }
        if section in ChaosLabView.TAB_NAMES:
            self.chaos_lab_view.sync_context(self._state, self._params)
            self.chaos_lab_view.select_tab(section)
            self._stack.setCurrentWidget(self.chaos_lab_view)
        elif section in mapping:
            if section == "Predictions":
                self.prediction_view.sync_context(self._state, self._params)
            self._stack.setCurrentWidget(mapping[section])
        self.statusBar().showMessage(f"View: {section}  |  t = {self._sim_time:.2f} s")

    @property
    def active_section(self) -> str:
        return self._active_section

    @property
    def state(self) -> np.ndarray:
        return self._state.copy()

    @property
    def params(self) -> PendulumParameters:
        return self._params

    # ---- simulation loop ----

    def _on_physics_tick(self) -> None:
        now = time.perf_counter()
        wall_dt = max(1e-4, min(0.1, now - self._last_tick_wall))
        self._last_tick_wall = now
        inst_fps = 1.0 / wall_dt
        self._fps_ema = inst_fps if self._fps_ema == 0.0 else 0.85 * self._fps_ema + 0.15 * inst_fps
        self._pill_fps.setText(f"FPS: {self._fps_ema:.0f}")

        if not self._running:
            return
        self.step_simulation(0.020 * self._time_scale)

    def step_simulation(self, dt: float) -> None:
        """Advance live state and perturbed twin using genuine Lagrangian ODE integration."""
        self._state = step_state(self._state, dt, self._params, self._solver, substeps=6)
        self._twin_state = step_state(self._twin_state, dt, self._params, self._solver, substeps=6)
        self._sim_time += dt

        self._record_history_sample()

        # Update visible canvases
        self.simulation_view.canvas.set_state(self._state, record_trail=True)
        if self.simulation_view.show_perturbed_twin:
            self.simulation_view.canvas.set_perturbed_states([self._twin_state], record_trail=True)
        else:
            self.simulation_view.canvas.set_perturbed_states(None)

        if self._stack.currentWidget() is self.dashboard_view:
            self.dashboard_view.update_live_state(
                self._state, self._params, self._solver, calibration=self._calibration
            )
        elif self._stack.currentWidget() is self.twin_view:
            self.twin_view.step_update(self._sim_time, dt, self._state, self._params)

        self._refresh_telemetry()
        self._plot_tick += 1
        if self._plot_tick % 2 == 0:
            self._refresh_bottom_plots()

    def _record_history_sample(self) -> None:
        e = compute_energy(self._state, self._params)
        _, (x2, y2) = state_to_positions(self._state, self._params)
        _, (tx2, ty2) = state_to_positions(self._twin_state, self._params)
        err_mm = math.hypot(x2 - tx2, y2 - ty2) * 1000.0
        d_state = float(np.linalg.norm(self._twin_state - self._state))
        d0 = math.sqrt(2.0) * 1e-4
        log_div = math.log(max(d_state, 1e-12) / d0)

        self._hist_t.append(self._sim_time)
        self._hist_s.append(self._state.copy())
        self._hist_e_k.append(float(e["kinetic_total"]))
        self._hist_e_v.append(float(e["potential"]))
        self._hist_e_tot.append(float(e["total"]))
        self._hist_div.append(log_div)
        self._hist_err_mm.append(err_mm)

    def _refresh_telemetry(self) -> None:
        self._t_th1.set_value(f"{self._state[0]:+.3f}")
        self._t_th2.set_value(f"{self._state[2]:+.3f}")
        self._t_w1.set_value(f"{self._state[1]:+.3f}")
        self._t_w2.set_value(f"{self._state[3]:+.3f}")
        if self._hist_e_tot:
            self._t_energy.set_value(f"{self._hist_e_tot[-1]:+.4f}")
        if self._hist_err_mm:
            self._t_error.set_value(f"{self._hist_err_mm[-1]:.2f}")

    def _refresh_bottom_plots(self) -> None:
        if len(self._hist_t) < 2:
            return
        ts = np.asarray(self._hist_t, dtype=np.float64)
        states = np.asarray(self._hist_s, dtype=np.float64)
        self._plot_factory.safe_set_data(self._d_ang["theta1"], ts, states[:, 0])
        self._plot_factory.safe_set_data(self._d_ang["theta2"], ts, states[:, 2])
        self._plot_factory.safe_set_data(self._d_vel["omega1"], ts, states[:, 1])
        self._plot_factory.safe_set_data(self._d_vel["omega2"], ts, states[:, 3])
        self._plot_factory.safe_set_data(self._d_err, ts, np.asarray(self._hist_err_mm))
        self._plot_factory.safe_set_data(self._d_eng["kinetic"], ts, np.asarray(self._hist_e_k))
        self._plot_factory.safe_set_data(self._d_eng["potential"], ts, np.asarray(self._hist_e_v))
        self._plot_factory.safe_set_data(self._d_eng["total"], ts, np.asarray(self._hist_e_tot))
        self._plot_factory.safe_set_data(self._d_div, ts, np.asarray(self._hist_div))
        th2_w = np.arctan2(np.sin(states[:, 2]), np.cos(states[:, 2]))
        self._plot_factory.safe_set_data(self._d_phs, th2_w, states[:, 3])

    # ---- control callbacks ----

    def toggle_running(self) -> None:
        self._running = not self._running
        self._btn_top_run.setText("Pause" if self._running else "Play")
        self.simulation_view.set_running(self._running)

    def step_once(self) -> None:
        was = self._running
        self._running = False
        self._btn_top_run.setText("Play")
        self.simulation_view.set_running(False)
        self.step_simulation(0.020 * self._time_scale)
        _ = was

    def reset_simulation(self) -> None:
        self._state = self._initial_state.copy()
        self._twin_state = self._state + np.array([1e-4, 0.0, -1e-4, 0.0], dtype=np.float64)
        self._sim_time = 0.0
        for buf in (
            self._hist_t,
            self._hist_s,
            self._hist_e_k,
            self._hist_e_v,
            self._hist_e_tot,
            self._hist_div,
            self._hist_err_mm,
        ):
            buf.clear()
        self.simulation_view.canvas.clear_trails()
        self.dashboard_view.clear_preview_trail()
        self.simulation_view.canvas.set_state(self._state, record_trail=False)
        self.simulation_view.refresh_forecast_overlay()
        self._record_history_sample()
        self._refresh_telemetry()
        self._refresh_bottom_plots()

    def _on_params_changed(self, params: PendulumParameters) -> None:
        self._params = params
        model_txt = "POINT MASS" if params.model_type.value == "point_mass" else "RIGID BODY"
        self._pill_model.setText(f"MODEL: {model_txt}")
        self.dashboard_view.update_live_state(
            self._state, self._params, self._solver, calibration=self._calibration
        )
        self.chaos_lab_view.sync_context(self._state, self._params)
        self.prediction_view.sync_context(self._state, self._params)

    def _on_solver_changed(self, solver: SolverMethod) -> None:
        self._solver = solver
        self._pill_solver.setText(f"SOLVER: {solver.value}")

    def _on_time_scale_changed(self, scale: float) -> None:
        self._time_scale = float(scale)

    def _on_state_edited(self, state: np.ndarray) -> None:
        self._state = np.asarray(state, dtype=np.float64).reshape(4).copy()
        self._initial_state = self._state.copy()
        self._twin_state = self._state + np.array([1e-4, 0.0, -1e-4, 0.0], dtype=np.float64)
        self._refresh_telemetry()
        self.dashboard_view.update_live_state(
            self._state, self._params, self._solver, calibration=self._calibration
        )

    def _on_horizon_computed(self, horizon_s: float | None) -> None:
        self._last_horizon_s = horizon_s
        if horizon_s is None:
            self._t_horizon.set_value(">4.0")
        else:
            self._t_horizon.set_value(f"{horizon_s:.3f}")
        self.dashboard_view.set_predictability_horizon(horizon_s)

    def _on_launch_from_map(self, state: np.ndarray, params: PendulumParameters) -> None:
        self._on_state_edited(state)
        self.simulation_view.apply_external_state(state, params)
        self.navigate_to("Simulation")

    def _on_lyapunov_updated(self, result: LyapunovResult) -> None:
        self._last_lyapunov = result
        if result.exponent is None:
            self._t_lambda.set_value("—", accent="gold")
        else:
            color = "green" if result.status == "converged" else "gold"
            self._t_lambda.set_value(f"{result.exponent:+.3f}", accent=color)
        self._t_lambda.set_badge(result.status.upper(), "green" if result.status == "converged" else "gold")

    def _on_calibration_updated(self, calib: CalibrationData) -> None:
        self._calibration = calib
        self.live_view.set_calibration(calib)
        self._t_calib.set_value(f"{calib.pixels_per_meter:.0f}", accent="green")
        self._t_calib.set_unit("px/m")
        self._t_calib.set_badge("VALID", "green")
        self.dashboard_view.update_live_state(
            self._state, self._params, self._solver, calibration=calib
        )

    def _on_camera_status(self, text: str, is_live: bool) -> None:
        self._pill_cam.setText(f"CAM: {text.upper()}")
        self._pill_cam.setStyleSheet(status_pill_style("green" if is_live else "text_secondary"))
        self._pill_qual.setText("TRACK: LIVE" if is_live else "TRACK: —")

    def _on_recording_status(self, recording: bool) -> None:
        self._pill_rec.setText("REC: ACTIVE" if recording else "REC: IDLE")
        self._pill_rec.setStyleSheet(status_pill_style("red" if recording else "text_secondary"))
        self.dashboard_view.set_experiment_status(
            "Recording active" if recording else "Awaiting recording", active=recording
        )

    def _export_session(self, fmt: str) -> None:
        if fmt == "csv":
            path, _ = QFileDialog.getSaveFileName(self, "Export Trajectory CSV", "trajectory.csv", "CSV (*.csv)")
            if not path:
                return
            lines = ["t_s,theta1_rad,omega1_rad_s,theta2_rad,omega2_rad_s,E_J,twin_err_mm"]
            for t, s, e, err in zip(self._hist_t, self._hist_s, self._hist_e_tot, self._hist_err_mm):
                lines.append(f"{t:.6f},{s[0]:.8f},{s[1]:.8f},{s[2]:.8f},{s[3]:.8f},{e:.8f},{err:.6f}")
            Path(path).write_text("\n".join(lines), encoding="utf-8")
            self.reports_view.append_log(f"Exported {len(self._hist_t)} samples to {path}")
        else:
            path, _ = QFileDialog.getSaveFileName(self, "Export Session JSON", "chaoscam_session.json", "JSON (*.json)")
            if not path:
                return
            payload = {
                "params": self._params.to_dict(),
                "solver": self._solver.value,
                "current_state": self._state.tolist(),
                "sim_time_s": self._sim_time,
                "predictability_horizon_s": self._last_horizon_s,
                "lyapunov": None if self._last_lyapunov is None else self._last_lyapunov.to_dict(),
                "calibration": None if self._calibration is None else self._calibration.to_dict(),
                "samples": len(self._hist_t),
            }
            Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
            self.reports_view.append_log(f"Exported session JSON to {path}")

    def toggle_fullscreen_presentation(self) -> None:
        if self.isFullScreen():
            self.showNormal()
            self._telemetry_panel.setVisible(True)
            self._bottom_dock.setVisible(True)
        else:
            self.showFullScreen()

    def closeEvent(self, event) -> None:
        self._timer.stop()
        self.live_view.stop_capture()
        self.chaos_lab_view.shutdown()
        super().closeEvent(event)

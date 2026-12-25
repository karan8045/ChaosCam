"""Interactive double-pendulum Simulation view with real Lagrangian integration."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from chaoscam.contracts.parameters import (
    GRAVITY_PRESETS,
    ModelType,
    PendulumParameters,
    SolverMethod,
)
from chaoscam.ui._compute import SIMULATION_PRESETS, integrate_trajectory
from chaoscam.ui.components.pendulum_canvas import PendulumCanvas
from chaoscam.ui.themes.dark_lab import status_pill_style


class _ParamSlider(QWidget):
    """Compact labeled slider + value readout row."""

    valueChanged = Signal(float)

    def __init__(
        self,
        label: str,
        minimum: float,
        maximum: float,
        value: float,
        *,
        step: float = 0.01,
        unit: str = "",
        decimals: int = 3,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._min = minimum
        self._max = maximum
        self._unit = unit
        self._decimals = decimals
        self._scale = 1000

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        self._lbl = QLabel(label)
        self._lbl.setObjectName("secondaryText")
        self._val = QLabel()
        self._val.setObjectName("monoReadout")
        self._val.setStyleSheet(
            "font-family: 'JetBrains Mono', Menlo, Consolas, monospace; font-size: 11px;"
        )
        top.addWidget(self._lbl)
        top.addStretch(1)
        top.addWidget(self._val)
        lay.addLayout(top)

        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(0, self._scale)
        self._slider.valueChanged.connect(self._on_slider)
        lay.addWidget(self._slider)
        self.set_value(value, emit=False)

    def value(self) -> float:
        return self._min + (self._slider.value() / self._scale) * (self._max - self._min)

    def set_value(self, val: float, *, emit: bool = False) -> None:
        v = max(self._min, min(self._max, float(val)))
        pos = int(round(((v - self._min) / max(1e-12, self._max - self._min)) * self._scale))
        self._slider.blockSignals(not emit)
        self._slider.setValue(pos)
        self._slider.blockSignals(False)
        suffix = f" {self._unit}" if self._unit else ""
        self._val.setText(f"{v:.{self._decimals}f}{suffix}")

    def _on_slider(self, _pos: int) -> None:
        v = self.value()
        suffix = f" {self._unit}" if self._unit else ""
        self._val.setText(f"{v:.{self._decimals}f}{suffix}")
        self.valueChanged.emit(v)


class SimulationView(QWidget):
    """Interactive double-pendulum lab view driven by real ODE solvers."""

    paramsChanged = Signal(object)  # PendulumParameters
    solverChanged = Signal(object)  # SolverMethod
    timeScaleChanged = Signal(float)
    stateChanged = Signal(object)  # np.ndarray
    playPauseToggled = Signal()
    stepRequested = Signal()
    resetRequested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._params = SIMULATION_PRESETS["High-Energy Chaotic Flip"].params
        self._solver = SolverMethod.DOP853
        self._running = True
        self._build_ui()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        # Left/Center: Large interactive canvas
        canvas_col = QVBoxLayout()
        canvas_col.setSpacing(8)

        bar = QHBoxLayout()
        title = QLabel("Interactive Physics Simulation")
        title.setObjectName("sectionTitle")
        bar.addWidget(title)
        bar.addStretch(1)
        hint = QLabel("DRAG m₁ OR m₂ DIRECTLY TO SET INITIAL STATE")
        hint.setStyleSheet(status_pill_style("cyan"))
        bar.addWidget(hint)
        canvas_col.addLayout(bar)

        canvas_frame = QFrame()
        canvas_frame.setObjectName("surfaceCard")
        cf_lay = QVBoxLayout(canvas_frame)
        cf_lay.setContentsMargins(4, 4, 4, 4)
        self.canvas = PendulumCanvas(
            params=self._params,
            state=np.array(SIMULATION_PRESETS["High-Energy Chaotic Flip"].state0, dtype=np.float64),
            primary_color_key="cyan",
            primary_label="ESTIMATE",
        )
        self.canvas.stateDragged.connect(self._on_canvas_dragged)
        cf_lay.addWidget(self.canvas)
        canvas_col.addWidget(canvas_frame, 1)

        # Playback bar (2 crisp rows so labels never clip)
        pb = QHBoxLayout()
        pb.setSpacing(6)
        self._btn_play = QPushButton("Pause")
        self._btn_play.setObjectName("primaryButton")
        self._btn_play.clicked.connect(self.playPauseToggled.emit)
        self._btn_step = QPushButton("Step +dt")
        self._btn_step.clicked.connect(self.stepRequested.emit)
        self._btn_reset = QPushButton("Reset")
        self._btn_reset.clicked.connect(self.resetRequested.emit)
        self._btn_clear = QPushButton("Clear Trail")
        self._btn_clear.clicked.connect(self.canvas.clear_trails)
        self._btn_forecast = QPushButton("Refresh Forecast")
        self._btn_forecast.setObjectName("goldButton")
        self._btn_forecast.clicked.connect(self.refresh_forecast_overlay)

        for b in (self._btn_play, self._btn_step, self._btn_reset, self._btn_clear, self._btn_forecast):
            pb.addWidget(b)
        pb.addStretch(1)
        canvas_col.addLayout(pb)

        ov = QHBoxLayout()
        ov.setSpacing(14)
        self._chk_twin = QCheckBox("Perturbed Twin (Δθ = 1e-4 rad)")
        self._chk_twin.setChecked(True)
        self._chk_twin.toggled.connect(self._on_overlay_toggle)
        self._chk_forecast = QCheckBox("Gold Open-Loop Forecast (1.5 s)")
        self._chk_forecast.setChecked(True)
        self._chk_forecast.toggled.connect(self._on_overlay_toggle)
        self._chk_vel = QCheckBox("Velocity Vector")
        self._chk_vel.toggled.connect(self.canvas.set_show_velocity)
        ov.addWidget(self._chk_twin)
        ov.addWidget(self._chk_forecast)
        ov.addWidget(self._chk_vel)
        ov.addStretch(1)
        canvas_col.addLayout(ov)
        root.addLayout(canvas_col, 1)

        # Right-hand compact parameter rack inside a scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(268)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        ctrl = QFrame()
        ctrl.setObjectName("surfaceCard")
        cl = QVBoxLayout(ctrl)
        cl.setContentsMargins(12, 10, 12, 12)
        cl.setSpacing(10)

        # Presets
        hdr_preset = QLabel("PHYSICS PRESETS")
        hdr_preset.setObjectName("panelHeader")
        cl.addWidget(hdr_preset)
        self._preset_combo = QComboBox()
        for name in SIMULATION_PRESETS:
            self._preset_combo.addItem(name)
        self._preset_combo.currentTextChanged.connect(self._apply_preset)
        cl.addWidget(self._preset_combo)

        self._preset_desc = QLabel(SIMULATION_PRESETS["High-Energy Chaotic Flip"].description)
        self._preset_desc.setObjectName("secondaryText")
        self._preset_desc.setWordWrap(True)
        cl.addWidget(self._preset_desc)

        cl.addWidget(self._sep())

        # Geometry & Mass
        hdr_phys = QLabel("PHYSICAL PARAMETERS (SI)")
        hdr_phys.setObjectName("panelHeader")
        cl.addWidget(hdr_phys)

        self._sl_L1 = _ParamSlider("L1 (upper arm)", 0.10, 1.00, self._params.L1, unit="m", decimals=2)
        self._sl_L2 = _ParamSlider("L2 (lower arm)", 0.10, 1.00, self._params.L2, unit="m", decimals=2)
        self._sl_m1 = _ParamSlider("m1 (upper mass)", 0.02, 1.00, self._params.m1, unit="kg", decimals=2)
        self._sl_m2 = _ParamSlider("m2 (lower mass)", 0.02, 1.00, self._params.m2, unit="kg", decimals=2)
        self._sl_c1 = _ParamSlider("c1 (pivot damping)", 0.0, 0.10, self._params.c1, unit="N·m·s", decimals=3)
        self._sl_c2 = _ParamSlider("c2 (joint damping)", 0.0, 0.10, self._params.c2, unit="N·m·s", decimals=3)

        for sl in (self._sl_L1, self._sl_L2, self._sl_m1, self._sl_m2, self._sl_c1, self._sl_c2):
            sl.valueChanged.connect(self._emit_params)
            cl.addWidget(sl)

        # Gravity + Earth/Moon/Mars/Custom
        g_row = QHBoxLayout()
        g_lbl = QLabel("Gravity g (m/s²)")
        g_lbl.setObjectName("secondaryText")
        g_row.addWidget(g_lbl)
        g_row.addStretch(1)
        self._g_spin = QDoubleSpinBox()
        self._g_spin.setRange(0.0, 40.0)
        self._g_spin.setSingleStep(0.1)
        self._g_spin.setDecimals(3)
        self._g_spin.setValue(self._params.g)
        self._g_spin.valueChanged.connect(self._emit_params)
        g_row.addWidget(self._g_spin)
        cl.addLayout(g_row)

        g_btns = QGridLayout()
        g_btns.setSpacing(4)
        for idx, (planet, g_val) in enumerate([("Earth", 9.80665), ("Moon", 1.62), ("Mars", 3.72076), ("Jupiter", 24.79)]):
            btn = QPushButton(planet)
            btn.setStyleSheet("padding: 3px 4px; font-size: 10px;")
            btn.clicked.connect(lambda _c=False, gv=g_val: self._g_spin.setValue(gv))
            g_btns.addWidget(btn, idx // 2, idx % 2)
        cl.addLayout(g_btns)

        cl.addWidget(self._sep())

        # Model & Solver
        hdr_mod = QLabel("MODEL & INTEGRATOR")
        hdr_mod.setObjectName("panelHeader")
        cl.addWidget(hdr_mod)

        m_row = QHBoxLayout()
        self._btn_pm = QPushButton("Point Mass")
        self._btn_pm.setCheckable(True)
        self._btn_pm.setChecked(True)
        self._btn_rb = QPushButton("Rigid Body")
        self._btn_rb.setCheckable(True)
        self._btn_pm.clicked.connect(lambda: self._set_model(ModelType.POINT_MASS))
        self._btn_rb.clicked.connect(lambda: self._set_model(ModelType.RIGID_BODY))
        m_row.addWidget(self._btn_pm)
        m_row.addWidget(self._btn_rb)
        cl.addLayout(m_row)

        self._solver_combo = QComboBox()
        for sm in SolverMethod:
            self._solver_combo.addItem(sm.value, sm)
        self._solver_combo.setCurrentText(SolverMethod.DOP853.value)
        self._solver_combo.currentIndexChanged.connect(self._on_solver_changed)
        cl.addWidget(self._solver_combo)

        self._sl_speed = _ParamSlider("Time Scale", 0.1, 2.5, 1.0, unit="×", decimals=2)
        self._sl_speed.valueChanged.connect(self.timeScaleChanged.emit)
        cl.addWidget(self._sl_speed)

        cl.addStretch(1)
        scroll.setWidget(ctrl)
        root.addWidget(scroll)

        self.refresh_forecast_overlay()

    @staticmethod
    def _sep() -> QFrame:
        s = QFrame()
        s.setObjectName("separator")
        return s

    @property
    def show_perturbed_twin(self) -> bool:
        return self._chk_twin.isChecked()

    @property
    def show_forecast(self) -> bool:
        return self._chk_forecast.isChecked()

    @property
    def time_scale(self) -> float:
        return self._sl_speed.value()

    def set_running(self, running: bool) -> None:
        self._running = running
        self._btn_play.setText("Pause" if running else "Play")

    def apply_external_state(self, state: np.ndarray, params: PendulumParameters | None = None) -> None:
        if params is not None:
            self._params = params
            self._sync_controls_to_params(params)
            self.canvas.set_params(params)
        self.canvas.set_state(state, record_trail=True)
        self.refresh_forecast_overlay()

    def _sync_controls_to_params(self, p: PendulumParameters) -> None:
        self._sl_L1.set_value(p.L1)
        self._sl_L2.set_value(p.L2)
        self._sl_m1.set_value(p.m1)
        self._sl_m2.set_value(p.m2)
        self._sl_c1.set_value(p.c1)
        self._sl_c2.set_value(p.c2)
        self._g_spin.blockSignals(True)
        self._g_spin.setValue(p.g)
        self._g_spin.blockSignals(False)
        is_pm = p.model_type == ModelType.POINT_MASS
        self._btn_pm.setChecked(is_pm)
        self._btn_rb.setChecked(not is_pm)

    def _set_model(self, model: ModelType) -> None:
        self._btn_pm.setChecked(model == ModelType.POINT_MASS)
        self._btn_rb.setChecked(model == ModelType.RIGID_BODY)
        self._emit_params()

    def _emit_params(self, *_args) -> None:
        model = ModelType.POINT_MASS if self._btn_pm.isChecked() else ModelType.RIGID_BODY
        self._params = PendulumParameters(
            m1=self._sl_m1.value(),
            m2=self._sl_m2.value(),
            L1=self._sl_L1.value(),
            L2=self._sl_L2.value(),
            g=self._g_spin.value(),
            c1=self._sl_c1.value(),
            c2=self._sl_c2.value(),
            model_type=model,
        )
        self.canvas.set_params(self._params)
        self.paramsChanged.emit(self._params)
        if self._chk_forecast.isChecked():
            self.refresh_forecast_overlay()

    def _on_solver_changed(self, _idx: int) -> None:
        self._solver = self._solver_combo.currentData()
        self.solverChanged.emit(self._solver)

    def _on_canvas_dragged(self, state: np.ndarray) -> None:
        self.stateChanged.emit(state)
        if self._chk_forecast.isChecked():
            self.refresh_forecast_overlay()

    def _on_overlay_toggle(self) -> None:
        self.canvas.set_show_shadow(self._chk_twin.isChecked())
        if self._chk_forecast.isChecked():
            self.refresh_forecast_overlay()
        else:
            self.canvas.set_forecast_xy2(None)

    def _apply_preset(self, name: str) -> None:
        preset = SIMULATION_PRESETS.get(name)
        if preset is None:
            return
        self._preset_desc.setText(preset.description)
        self._params = preset.params
        self._sync_controls_to_params(preset.params)
        self.canvas.set_params(preset.params)
        s0 = np.array(preset.state0, dtype=np.float64)
        self.canvas.clear_trails()
        self.canvas.set_state(s0, record_trail=False)
        self.paramsChanged.emit(preset.params)
        self.stateChanged.emit(s0)
        self.refresh_forecast_overlay()

    def refresh_forecast_overlay(self) -> None:
        if not self._chk_forecast.isChecked():
            self.canvas.set_forecast_xy2(None)
            return
        try:
            traj = integrate_trajectory(
                self.canvas.state,
                (0.0, 1.5),
                self._params,
                method=SolverMethod.RK45,
                dt=0.025,
                rtol=1e-6,
                atol=1e-8,
            )
            _x1, _y1, x2, y2 = traj.cartesian()
            self.canvas.set_forecast_xy2(np.column_stack([x2, y2]))
        except Exception:
            self.canvas.set_forecast_xy2(None)

    def select_preset(self, name: str) -> None:
        if name in SIMULATION_PRESETS:
            self._preset_combo.setCurrentText(name)

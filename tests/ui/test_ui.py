"""UI and scientific visualization test suite for ChaosCam (offscreen-safe)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from chaoscam.contracts.diagnostics import CalibrationData
from chaoscam.contracts.observation import FrameObservation, MarkerDetection, MarkerID, SampleStatus
from chaoscam.contracts.parameters import ModelType, PendulumParameters, SolverMethod
from chaoscam.physics.energy import compute_energy
from chaoscam.ui._compute import (
    compute_benettin_lyapunov,
    compute_ftle_grid,
    compute_poincare_section,
    compute_predictability_horizon,
    compute_variational_lyapunov,
    integrate_trajectory,
)
from chaoscam.ui.main_window import SIDEBAR_ITEMS, ChaosCamMainWindow
from chaoscam.visualization.camera_overlay import CameraOverlayRenderer
from chaoscam.visualization.heatmap import build_chaos_lut, map_values_to_rgba
from chaoscam.visualization.trajectory import TrajectoryTrail
from chaoscam.visualization.uncertainty_cloud import (
    compute_confidence_ellipse,
    compute_ensemble_spread,
)

SCREENSHOT_DIR = Path(__file__).resolve().parent / "screenshots"


def test_visualization_helpers() -> None:
    # TrajectoryTrail ring buffer & alpha-graded segments
    trail = TrajectoryTrail(maxlen=50)
    for i in range(65):
        trail.append(math.cos(i * 0.1), math.sin(i * 0.1))
    assert len(trail) == 50
    chunks = trail.build_segments(bins=10)
    assert len(chunks) >= 5
    assert chunks[0][1] < chunks[-1][1]  # monotonic alpha fade

    # Uncertainty cloud & confidence ellipse
    rng = np.random.default_rng(7)
    pts = rng.normal(loc=(0.1, -0.2), scale=(0.04, 0.02), size=(60, 2))
    ell = compute_confidence_ellipse(pts, sigma_scale=2.0)
    assert ell is not None
    assert ell.semi_major > ell.semi_minor > 0.0
    spread = compute_ensemble_spread(pts)
    assert spread["count"] == 60.0
    assert spread["rms_m"] > 0.0

    # Heatmap LUT & RGBA mapping
    lut = build_chaos_lut(256)
    assert lut.shape == (256, 4)
    assert lut.dtype == np.uint8
    rgba = map_values_to_rgba(np.linspace(0.0, 2.0, 16).reshape(4, 4))
    assert rgba.shape == (4, 4, 4)

    # Camera overlay with explicit MEASURED + MISSING markers
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    obs = FrameObservation(
        frame_index=1,
        timestamp=0.0,
        markers={
            MarkerID.P0: MarkerDetection(MarkerID.P0, 320.0, 100.0, 0.98, SampleStatus.MEASURED, radius_px=8.0),
            MarkerID.P1: MarkerDetection(MarkerID.P1, 360.0, 190.0, 0.92, SampleStatus.MEASURED, radius_px=8.0),
            MarkerID.P2: MarkerDetection.missing(MarkerID.P2),
        },
        quality_score=0.66,
    )
    calib = CalibrationData(pixels_per_meter=400.0, pivot_px=(320.0, 100.0))
    renderer = CameraOverlayRenderer()
    out = renderer.render(
        frame,
        observation=obs,
        calibration=calib,
        estimate_xy=((0.1, -0.2), (0.15, -0.35)),
        forecast_xy2=np.array([[0.15, -0.35], [0.22, -0.30], [0.28, -0.20]]),
    )
    assert out.shape == frame.shape
    assert not np.array_equal(out, frame)


def test_real_chaos_and_physics_compute() -> None:
    params = PendulumParameters(m1=0.12, m2=0.12, L1=0.25, L2=0.25)
    s0 = np.array([2.25, 0.0, 2.35, 0.0], dtype=np.float64)

    # Conservative trajectory conserves energy
    traj = integrate_trajectory(s0, (0.0, 3.0), params, method=SolverMethod.DOP853, dt=0.02)
    e = compute_energy(traj.states, params)["total"]
    assert float(np.max(np.abs(e - e[0]))) < 1e-6

    # FTLE map returns valid finite array
    th1, th2, ftle = compute_ftle_grid(params, resolution=12, horizon_s=1.0, dt=0.03)
    assert ftle.shape == (12, 12)
    assert np.all(np.isfinite(ftle))
    assert float(np.max(ftle)) > 0.0

    # Benettin & Variational QR Lyapunov return real results
    res_b = compute_benettin_lyapunov(s0, params, duration_s=4.0, renorm_dt=0.25)
    assert res_b.exponent is not None and math.isfinite(res_b.exponent)
    res_v = compute_variational_lyapunov(s0, params, duration_s=4.0, renorm_dt=0.25)
    assert res_v.spectrum is not None and len(res_v.spectrum) == 4

    # Poincaré & predictability horizon
    _ = compute_poincare_section(traj.states)
    err = np.linspace(0.0, 0.05, 51)
    hz = compute_predictability_horizon(np.linspace(0.0, 2.0, 51), err, 0.02)
    assert hz is not None and 0.7 < hz < 0.9


def test_main_window_navigation_simulation_and_screenshots(qtbot) -> None:
    win = ChaosCamMainWindow(start_timer=False)
    qtbot.addWidget(win)
    win.show()
    qtbot.wait(50)

    # 1. Verify all 15 sidebar items switch cleanly
    assert len(SIDEBAR_ITEMS) == 15
    for name, _cat in SIDEBAR_ITEMS:
        win.navigate_to(name)
        assert win.active_section == name
        assert win._stack.currentWidget() is not None

    # 2. Switch to Simulation view, advance real integration, verify energy conservation & telemetry
    win.navigate_to("Simulation")
    s_init = win.state.copy()
    e_init = float(compute_energy(s_init, win.params)["total"])
    for _ in range(30):
        win.step_simulation(0.02)
    s_after = win.state.copy()
    e_after = float(compute_energy(s_after, win.params)["total"])
    assert not np.allclose(s_init, s_after)
    assert abs(e_after - e_init) < 1e-5
    assert win._t_th1.value_text != "+0.000"

    # Capture crisp Simulation screenshot
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    qtbot.wait(40)
    sim_png = SCREENSHOT_DIR / "main_simulation.png"
    win.grab().save(str(sim_png))
    assert sim_png.exists() and sim_png.stat().st_size > 15_000

    # 3. Interactive drag updates initial state and emits signal
    dragged = []
    win.simulation_view.canvas.stateDragged.connect(lambda st: dragged.append(st))
    new_state = win.simulation_view.canvas.drag_bob_to_physical(1, 0.20, -0.15)
    assert len(dragged) == 1
    assert math.isclose(new_state[0], math.atan2(0.20, 0.15), abs_tol=1e-6)

    # 4. Model toggle & parameter update propagates cleanly
    win.simulation_view._set_model(ModelType.RIGID_BODY)
    assert win.params.model_type == ModelType.RIGID_BODY

    # 5. Butterfly Effect divergence & screenshot
    win.navigate_to("Butterfly Effect")
    bt = win.chaos_lab_view.butterfly_tab
    bt.sync_context(np.array([2.25, 0.0, 2.35, 0.0]), PendulumParameters(m1=0.12, m2=0.12))
    bt._eps_combo.setCurrentIndex(1)  # 1e-3 rad so cloud blooms clearly within 2.5s
    bt.reset_ensemble()
    for _ in range(100):
        bt._step_ensemble()
    spread_end = float(bt._card_rms.value_text)
    assert spread_end > 0.0
    qtbot.wait(40)
    bf_png = SCREENSHOT_DIR / "butterfly_effect.png"
    win.grab().save(str(bf_png))
    assert bf_png.exists() and bf_png.stat().st_size > 15_000

    # 6. Chaos Map synchronous compute & screenshot
    win.navigate_to("Chaos Map")
    cm = win.chaos_lab_view.chaos_map_tab
    cm._res_combo.setCurrentIndex(1)  # 32x32 crisp scientific map
    cm._hz_combo.setCurrentIndex(1)   # 2.5s
    cm.compute_map(synchronous=True)
    assert cm._last_ftle is not None and cm._last_ftle.shape == (32, 32)
    qtbot.wait(40)
    cm_png = SCREENSHOT_DIR / "chaos_map.png"
    win.grab().save(str(cm_png))
    assert cm_png.exists() and cm_png.stat().st_size > 15_000

    # 7. Calibration view produces valid CalibrationData
    win.navigate_to("Calibration")
    win.calibration_view._apply_manual_ruler()
    assert win._calibration is not None and win._calibration.is_valid

    # 8. Dashboard overview screenshot
    win.navigate_to("Dashboard")
    qtbot.wait(40)
    dash_png = SCREENSHOT_DIR / "dashboard.png"
    win.grab().save(str(dash_png))
    assert dash_png.exists() and dash_png.stat().st_size > 15_000

    win.close()

"""Wave C/D end-to-end integration test across all 10 ChaosCam agents."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from chaoscam.application.controller import ChaosCamController
from chaoscam.contracts.diagnostics import CalibrationData
from chaoscam.contracts.parameters import ModelType, PendulumParameters, SolverConfig, SolverMethod
from chaoscam.physics.energy import build_energy_report
from chaoscam.storage.database import ExperimentDatabase
from chaoscam.storage.experiment import ExperimentRecord
from chaoscam.validation.synthetic_video import SyntheticVideoConfig, generate_synthetic_video


def test_full_pipeline_synthetic_video_to_pdf_report(tmp_path: Path) -> None:
    """Acceptance test: synthetic video -> CV tracking -> EKF -> forecast -> energy -> Lyapunov -> bundle -> PDF."""
    params = PendulumParameters(m1=0.12, m2=0.12, L1=0.25, L2=0.25, g=9.80665, model_type=ModelType.POINT_MASS)
    state0 = np.array([1.2, 0.0, 1.5, 0.0], dtype=np.float64)

    video_path = tmp_path / "synth_double_pendulum.avi"
    cfg = SyntheticVideoConfig(
        width=640,
        height=480,
        fps=60.0,
        duration_s=1.5,
        pixels_per_meter=600.0,
        pivot_px=(320.0, 180.0),
        marker_radius_px=12,
        sensor_noise_std=0.5,
        occlusion_frames=(45, 46),  # test real occlusion handling
    )
    meta = generate_synthetic_video(
        output_path=video_path,
        params=params,
        state0=state0,
        config=cfg,
    )
    assert meta["is_synthetic"] is True
    assert video_path.exists()

    calib = CalibrationData(
        pixels_per_meter=cfg.pixels_per_meter,
        pivot_px=cfg.pivot_px,
        image_size=(cfg.width, cfg.height),
        method="synthetic_ground_truth",
        arm1_m=params.L1,
        arm2_m=params.L2,
        is_valid=True,
    )
    db_path = tmp_path / "chaoscam.sqlite"
    ctrl = ChaosCamController(db_path=db_path)
    out_dir = tmp_path / "analysis_out"
    res = ctrl.analyze_video(
        video_path=video_path,
        calibration=calib,
        params=params,
        solver_config=SolverConfig(method=SolverMethod.DOP853),
        output_dir=out_dir,
        forecast_horizon_s=0.6,
        tolerance_m=0.02,
        is_synthetic=True,
        export_pdf=True,
        save_to_db=True,
    )

    # Provenance & tracking checks (Acceptance Tests 08, 14)
    observations = res["observations"]
    assert len(observations) == int(round(cfg.fps * cfg.duration_s))
    assert all(obs.is_synthetic for obs in observations)

    # Forecast immutability (Acceptance Test 10)
    fc = res["forecast"]
    assert fc.is_retrospective is True
    with pytest.raises((ValueError, TypeError)):
        fc.predicted_states[0, 0] = 999.0

    # Exports & PDF check (Acceptance Test 17)
    artifacts = res["artifacts"]
    for key in ("bundle", "observations_csv", "trajectory_csv", "error_csv", "energy_png", "phase_png", "error_png", "report_pdf"):
        assert Path(artifacts[key]).exists(), f"Missing artifact: {key}"

    pdf_bytes = Path(artifacts["report_pdf"]).read_bytes()
    assert pdf_bytes.startswith(b"%PDF-") and len(pdf_bytes) > 5_000

    # SQLite registry round-trip
    with ExperimentDatabase(db_path) as db:
        assert db.count() == 1
        loaded = ExperimentRecord.load_bundle(artifacts["bundle"])
        assert loaded.is_synthetic is True
        assert len(loaded.forecasts) == 1

    # Short-horizon forecast RMSE should be physically reasonable (not exploding)
    assert math.isfinite(res["error_summary"].rmse_m)
    assert res["error_summary"].rmse_m < 0.25


def test_controller_simulation_energy_conservation() -> None:
    """Acceptance Test 03 via controller API."""
    ctrl = ChaosCamController()
    params = PendulumParameters(m1=0.1, m2=0.1, L1=0.25, L2=0.25, model_type=ModelType.POINT_MASS)
    traj = ctrl.run_simulation(
        state0=np.array([1.8, 0.0, 2.0, 0.0]),
        duration_s=5.0,
        params=params,
        solver_config=SolverConfig(method=SolverMethod.DOP853, rtol=1e-10, atol=1e-12),
    )
    report = build_energy_report(traj.timestamps, traj.states, params)
    assert report.max_drift < 1e-8

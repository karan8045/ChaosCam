"""Tests for chaoscam.export (CSV/TSV, figures, MP4 video, 22-section PDF report)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from chaoscam.contracts import (
    CalibrationData,
    EnergyReport,
    Forecast,
    ForecastErrorSummary,
    FrameObservation,
    LyapunovResult,
    MarkerDetection,
    MarkerID,
    PendulumParameters,
    PhysicalState,
    SampleStatus,
    SolverConfig,
    SolverMethod,
    Trajectory,
)
from chaoscam.export import (
    SECTION_TITLES,
    export_chaos_map_figure,
    export_energy_figure,
    export_energy_report_csv,
    export_error_series_csv,
    export_estimated_states_csv,
    export_forecasts_csv,
    export_lyapunov_csv,
    export_lyapunov_figure,
    export_observations_csv,
    export_phase_space_figure,
    export_prediction_error_figure,
    export_side_by_side_video,
    export_trajectory_csv,
    export_trajectory_figure,
    generate_pdf_report,
)
from chaoscam.storage import ExperimentRecord


def _fixtures() -> tuple[
    ExperimentRecord,
    Trajectory,
    Forecast,
    ForecastErrorSummary,
    EnergyReport,
    LyapunovResult,
]:
    params = PendulumParameters(m1=0.1, m2=0.1, L1=0.25, L2=0.25, g=9.80665, c1=0.001, c2=0.0)
    t = np.linspace(0.0, 0.5, 16, dtype=np.float64)
    states = np.column_stack(
        [
            0.5 * np.cos(3.0 * t),
            -1.5 * np.sin(3.0 * t),
            0.8 * np.cos(4.2 * t),
            -3.36 * np.sin(4.2 * t),
        ]
    )
    traj = Trajectory(
        timestamps=t,
        states=states,
        params=params,
        solver="DOP853",
        is_synthetic=True,
        label="test_traj",
        energies=np.full_like(t, 0.35) - 0.001 * t,
    )
    x1, y1, x2, y2 = traj.cartesian()
    fc = Forecast(
        forecast_id="fc_exp_01",
        origin_time=0.0,
        origin_state=PhysicalState.from_array(0.0, states[0], SampleStatus.ESTIMATED),
        params=params,
        solver_config=SolverConfig(method=SolverMethod.DOP853),
        timestamps=t,
        predicted_states=states,
        predicted_xy1=np.column_stack([x1, y1]),
        predicted_xy2=np.column_stack([x2, y2]),
        uncertainty_xy2=np.linspace(0.001, 0.009, len(t)),
        horizon_seconds=0.5,
    )
    err = ForecastErrorSummary(
        forecast_id=fc.forecast_id,
        horizon_s=0.5,
        mae_m=0.003,
        rmse_m=0.004,
        max_error_m=0.011,
        angular_rmse_rad=0.015,
        observed_horizon_s=0.42,
        tolerance_m=0.01,
        timestamps=t,
        error_series_m=np.linspace(0.0, 0.011, len(t)),
        is_reliable=True,
    )
    er = EnergyReport(
        timestamps=t,
        kinetic_trans=0.15 + 0.03 * np.sin(t),
        kinetic_rot=np.zeros_like(t),
        kinetic_total=0.15 + 0.03 * np.sin(t),
        potential=0.20 - 0.03 * np.sin(t),
        total=np.full_like(t, 0.35) - 0.001 * t,
        initial_energy=0.35,
        max_drift=0.0005,
        relative_drift=0.0005 / 0.35,
        expected_dissipation=-0.001 * t,
        residual_discrepancy=np.zeros_like(t),
        reference_scale=0.35,
    )
    ly = LyapunovResult(
        method="benettin",
        exponent=0.95,
        time_series_t=t[1:],
        time_series_lambda=0.95 + 0.1 * np.exp(-t[1:]),
        status="converged",
        confidence_interval=(0.82, 1.08),
    )
    cal = CalibrationData(pixels_per_meter=1000.0, pivot_px=(320.0, 200.0), image_size=(640, 480))
    obs = [
        FrameObservation(
            frame_index=i,
            timestamp=float(t[i]),
            markers={
                MarkerID.P0: MarkerDetection(MarkerID.P0, 320.0, 200.0, 0.99, SampleStatus.MEASURED),
                MarkerID.P1: MarkerDetection(
                    MarkerID.P1,
                    320.0 + float(x1[i]) * 1000.0,
                    200.0 - float(y1[i]) * 1000.0,
                    0.95,
                    SampleStatus.MEASURED,
                ),
                MarkerID.P2: MarkerDetection.missing(MarkerID.P2)
                if i == 3
                else MarkerDetection(
                    MarkerID.P2,
                    320.0 + float(x2[i]) * 1000.0,
                    200.0 - float(y2[i]) * 1000.0,
                    0.93,
                    SampleStatus.MEASURED,
                ),
            },
            quality_score=0.9 if i != 3 else 0.5,
            is_synthetic=True,
        )
        for i in range(len(t))
    ]
    rec = ExperimentRecord(
        id="exp_export_01",
        title="Export Integration Test",
        is_synthetic=True,
        calibration=cal,
        params=params,
        solver_config=SolverConfig(method=SolverMethod.DOP853),
        observations=obs,
        estimated_states=[
            PhysicalState.from_array(float(t[i]), states[i], SampleStatus.ESTIMATED, np.eye(4) * 1e-4)
            for i in range(len(t))
        ],
        forecasts=[fc],
        lyapunov_result=ly,
        energy_report=er,
        random_seed=7,
        notes="Testing PDF & export pipeline",
        reference_trajectory=traj,
        forecast_errors=[err],
        tags=["export", "synthetic"],
    )
    return rec, traj, fc, err, er, ly


def test_csv_and_tsv_exports_have_explicit_units(tmp_path: Path) -> None:
    rec, traj, fc, err, er, ly = _fixtures()

    traj_csv = export_trajectory_csv(traj, tmp_path / "traj.csv")
    df_traj = pd.read_csv(traj_csv)
    for col in ("t_s", "theta1_rad", "omega1_rad_s", "theta2_rad", "omega2_rad_s", "x2_m", "y2_m", "energy_J"):
        assert col in df_traj.columns
    assert len(df_traj) == len(traj)

    # Excel-compatible CSV (UTF-8 BOM)
    traj_excel = export_trajectory_csv(traj, tmp_path / "traj_excel.csv", fmt="excel_csv")
    assert traj_excel.read_bytes().startswith(b"\xef\xbb\xbf")

    # TSV
    obs_tsv = export_observations_csv(
        rec.observations,
        tmp_path / "obs.tsv",
        calibration=rec.calibration,
        fmt="tsv",
    )
    df_obs = pd.read_csv(obs_tsv, sep="\t")
    assert "P2_status" in df_obs.columns
    assert df_obs.loc[3, "P2_status"] == SampleStatus.MISSING.value
    assert "P2_x_m" in df_obs.columns

    st_csv = export_estimated_states_csv(rec.estimated_states, tmp_path / "states.csv", params=rec.params)
    df_st = pd.read_csv(st_csv)
    assert "std_theta1_rad" in df_st.columns
    assert "x2_m" in df_st.columns

    fc_csv = export_forecasts_csv(fc, tmp_path / "fc.csv")
    df_fc = pd.read_csv(fc_csv)
    assert "origin_time_s" in df_fc.columns
    assert "uncertainty_xy2_m" in df_fc.columns

    err_csv = export_error_series_csv(err, tmp_path / "err.csv")
    df_err = pd.read_csv(err_csv)
    assert "error_m" in df_err.columns
    assert "within_tolerance" in df_err.columns

    er_csv = export_energy_report_csv(er, tmp_path / "energy.csv")
    df_er = pd.read_csv(er_csv)
    assert "total_energy_J" in df_er.columns
    assert "expected_dissipation_J" in df_er.columns

    ly_csv = export_lyapunov_csv(ly, tmp_path / "lyap.csv")
    df_ly = pd.read_csv(ly_csv)
    assert "lambda_1_per_s" in df_ly.columns


def test_figure_exports_png_and_svg(tmp_path: Path) -> None:
    rec, traj, _, err, er, ly = _fixtures()

    for paths in (
        export_trajectory_figure(
            traj,
            tmp_path / "trajectory",
            observations=rec.observations,
            calibration=rec.calibration,
        ),
        export_phase_space_figure(traj, tmp_path / "phase"),
        export_energy_figure(er, tmp_path / "energy"),
        export_prediction_error_figure(err, tmp_path / "pred_err"),
        export_lyapunov_figure(ly, tmp_path / "lyap"),
        export_chaos_map_figure(
            np.linspace(-1.0, 1.0, 5),
            np.linspace(-1.0, 1.0, 5),
            np.random.default_rng(0).random((5, 5)),
            tmp_path / "chaos_map",
        ),
    ):
        assert len(paths) == 2
        png_path, svg_path = paths
        assert png_path.suffix == ".png" and png_path.stat().st_size > 1000
        assert png_path.read_bytes().startswith(b"\x89PNG")
        assert svg_path.suffix == ".svg" and svg_path.stat().st_size > 1000
        assert b"<svg" in svg_path.read_bytes()

    # Honest empty-series Lyapunov figure should still export cleanly
    empty_ly = LyapunovResult(method="rosenstein", exponent=None, status="inconclusive")
    p_empty = export_lyapunov_figure(empty_ly, tmp_path / "lyap_empty", formats=("png",))
    assert p_empty[0].stat().st_size > 1000


def test_side_by_side_video_export(tmp_path: Path) -> None:
    rec, traj, fc, err, er, ly = _fixtures()
    synthetic_frames = [
        np.full((240, 320, 3), (20, 30, 40), dtype=np.uint8) for _ in range(len(traj))
    ]
    out_mp4 = tmp_path / "side_by_side.mp4"
    info = export_side_by_side_video(
        out_mp4,
        traj,
        frames=synthetic_frames,
        observations=rec.observations,
        calibration=rec.calibration,
        forecast=fc,
        error_summary=err,
        energy_report=er,
        lyapunov_result=ly,
        panel_size=(320, 240),
    )
    assert out_mp4.is_file() and out_mp4.stat().st_size > 1000
    assert info["frame_count"] == len(traj)
    assert info["width"] == 642
    assert info["height"] == 340
    assert len(info["timestamps_s"]) == len(traj)

    cap = cv2.VideoCapture(str(out_mp4))
    try:
        assert cap.isOpened()
        ok, frame = cap.read()
        assert ok and frame is not None
        assert frame.shape[:2] == (340, 642)
    finally:
        cap.release()


def test_pdf_report_22_sections_and_minimal_record(tmp_path: Path) -> None:
    assert len(SECTION_TITLES) == 22

    # Rich record with embedded figures
    rec, *_ = _fixtures()
    pdf_full = tmp_path / "full_report.pdf"
    generate_pdf_report(rec, pdf_full, include_figures=True)
    raw = pdf_full.read_bytes()
    assert raw.startswith(b"%PDF-")
    assert len(raw) > 20_000

    # Minimal physical record (must succeed cleanly without fabricating missing data)
    minimal = ExperimentRecord(id="exp_min_phys", is_synthetic=False)
    pdf_min = tmp_path / "minimal_report.pdf"
    generate_pdf_report(minimal, pdf_min, include_figures=True)
    raw_min = pdf_min.read_bytes()
    assert raw_min.startswith(b"%PDF-")
    assert len(raw_min) > 2_000

"""Round-trip and integrity tests for chaoscam.storage."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

import chaoscam
from chaoscam.contracts import (
    CalibrationData,
    EnergyReport,
    Forecast,
    ForecastErrorSummary,
    FrameObservation,
    LyapunovResult,
    MarkerDetection,
    MarkerID,
    ModelType,
    PendulumParameters,
    PhysicalState,
    SampleStatus,
    SolverConfig,
    SolverMethod,
    Trajectory,
)
from chaoscam.core.exceptions import StorageError
from chaoscam.storage import (
    ExperimentDatabase,
    ExperimentRecord,
    load_archive,
    load_calibration,
    load_energy_report,
    load_forecast,
    load_json,
    load_lyapunov_result,
    load_observations,
    load_trajectory,
    save_archive,
    save_calibration,
    save_energy_report,
    save_forecast,
    save_json,
    save_lyapunov_result,
    save_observations,
    save_trajectory,
    verify_bundle,
)


def _sample_params() -> PendulumParameters:
    return PendulumParameters(
        m1=0.15,
        m2=0.12,
        L1=0.30,
        L2=0.22,
        g=9.80665,
        c1=0.002,
        c2=0.001,
        model_type=ModelType.RIGID_BODY,
    )


def _sample_calibration() -> CalibrationData:
    return CalibrationData(
        pixels_per_meter=1200.5,
        pivot_px=(640.0, 180.0),
        homography=np.eye(3, dtype=np.float64),
        camera_matrix=np.array([[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]]),
        dist_coeffs=np.array([0.01, -0.02, 0.0, 0.0, 0.0]),
        reprojection_error_px=0.24,
        scale_uncertainty_pct=0.45,
        is_valid=True,
        method="checkerboard_homography",
        image_size=(1280, 720),
        arm1_m=0.30,
        arm2_m=0.22,
        notes="Test calibration",
    )


def _sample_observations() -> list[FrameObservation]:
    obs0 = FrameObservation(
        frame_index=0,
        timestamp=0.0,
        markers={
            MarkerID.P0: MarkerDetection(MarkerID.P0, 640.0, 180.0, 0.99, SampleStatus.MEASURED),
            MarkerID.P1: MarkerDetection(MarkerID.P1, 740.25, 420.5, 0.95, SampleStatus.MEASURED),
            MarkerID.P2: MarkerDetection(MarkerID.P2, 820.75, 590.1, 0.92, SampleStatus.MEASURED),
        },
        quality_score=0.95,
        arm1_px=260.6,
        arm2_px=187.8,
        blur_score=112.4,
        is_synthetic=False,
        warnings=[],
    )
    obs1 = FrameObservation(
        frame_index=1,
        timestamp=1.0 / 60.0,
        markers={
            MarkerID.P0: MarkerDetection(MarkerID.P0, 640.0, 180.0, 0.98, SampleStatus.MEASURED),
            MarkerID.P1: MarkerDetection(MarkerID.P1, 742.0, 419.0, 0.88, SampleStatus.ESTIMATED),
            MarkerID.P2: MarkerDetection.missing(MarkerID.P2),
        },
        quality_score=0.61,
        arm1_px=259.9,
        arm2_px=None,
        is_synthetic=False,
        warnings=["P2 occluded"],
    )
    return [obs0, obs1]


def _sample_trajectory(params: PendulumParameters) -> Trajectory:
    t = np.linspace(0.0, 1.0, 25, dtype=np.float64)
    states = np.column_stack(
        [
            0.6 * np.cos(2.0 * t),
            -1.2 * np.sin(2.0 * t),
            1.1 * np.cos(3.1 * t),
            -3.41 * np.sin(3.1 * t),
        ]
    )
    energies = np.full_like(t, 0.42) - 0.005 * t
    return Trajectory(
        timestamps=t,
        states=states,
        params=params,
        solver="DOP853",
        is_synthetic=True,
        label="unit_test_traj",
        energies=energies,
        metadata={"note": "roundtrip"},
    )


def _sample_forecast(params: PendulumParameters, traj: Trajectory) -> Forecast:
    x1, y1, x2, y2 = traj.cartesian()
    cov = np.diag([1e-4, 2e-4, 1.5e-4, 3e-4])
    return Forecast(
        forecast_id="fc_test_001",
        origin_time=float(traj.timestamps[0]),
        origin_state=PhysicalState.from_array(
            float(traj.timestamps[0]), traj.states[0], SampleStatus.ESTIMATED, cov
        ),
        origin_covariance=cov,
        params=params,
        solver_config=SolverConfig(method=SolverMethod.DOP853, rtol=1e-9, atol=1e-11),
        timestamps=traj.timestamps,
        predicted_states=traj.states,
        predicted_xy1=np.column_stack([x1, y1]),
        predicted_xy2=np.column_stack([x2, y2]),
        uncertainty_xy2=np.linspace(0.001, 0.015, len(traj)),
        horizon_seconds=1.0,
        is_retrospective=False,
        label="open_loop_physics",
        metadata={"source": "unit_test"},
    )


def _sample_energy(traj: Trajectory) -> EnergyReport:
    t = traj.timestamps
    kt = 0.2 + 0.05 * np.sin(t)
    kr = 0.02 + 0.005 * np.cos(t)
    kin = kt + kr
    pot = 0.2 - 0.05 * np.sin(t)
    tot = kin + pot
    return EnergyReport(
        timestamps=t,
        kinetic_trans=kt,
        kinetic_rot=kr,
        kinetic_total=kin,
        potential=pot,
        total=tot,
        initial_energy=float(tot[0]),
        max_drift=float(np.max(np.abs(tot - tot[0]))),
        relative_drift=float(np.max(np.abs(tot - tot[0])) / max(abs(tot[0]), 1e-9)),
        expected_dissipation=-0.002 * t,
        residual_discrepancy=tot - tot[0] + 0.002 * t,
        reference_scale=float(abs(tot[0])),
    )


def _sample_lyapunov() -> LyapunovResult:
    t = np.linspace(0.5, 5.0, 20, dtype=np.float64)
    lam = 1.2 + 0.3 * np.exp(-t)
    return LyapunovResult(
        method="variational_qr",
        exponent=1.21,
        spectrum=[1.21, 0.01, -0.01, -1.21],
        time_series_t=t,
        time_series_lambda=lam,
        status="converged",
        confidence_interval=(1.12, 1.30),
        units="1/s",
        notes="Unit test series",
        metadata={"renorm_steps": 20},
    )


def _make_record() -> ExperimentRecord:
    params = _sample_params()
    traj = _sample_trajectory(params)
    fc = _sample_forecast(params, traj)
    err = ForecastErrorSummary(
        forecast_id=fc.forecast_id,
        horizon_s=1.0,
        mae_m=0.004,
        rmse_m=0.005,
        max_error_m=0.012,
        angular_rmse_rad=0.02,
        observed_horizon_s=0.75,
        tolerance_m=0.01,
        timestamps=traj.timestamps,
        error_series_m=np.linspace(0.0, 0.012, len(traj)),
        is_reliable=True,
    )
    return ExperimentRecord(
        id="exp_roundtrip_01",
        title="Double Pendulum Test Run",
        is_synthetic=True,
        video_path="/tmp/fake_input.mp4",
        calibration=_sample_calibration(),
        params=params,
        solver_config=SolverConfig(method=SolverMethod.DOP853),
        observations=_sample_observations(),
        estimated_states=[
            PhysicalState.from_array(
                float(traj.timestamps[i]),
                traj.states[i],
                SampleStatus.ESTIMATED,
                np.eye(4) * 1e-4,
            )
            for i in range(5)
        ],
        forecasts=[fc],
        lyapunov_result=_sample_lyapunov(),
        energy_report=_sample_energy(traj),
        random_seed=42,
        notes="Notes with <special> & characters",
        reference_trajectory=traj,
        forecast_errors=[err],
        tags=["synthetic", "validation"],
        metadata={"research_question": "Test horizon?"},
    )


@pytest.mark.parametrize("ext", ["json", "npz", "h5"])
def test_trajectory_round_trip(tmp_path: Path, ext: str) -> None:
    params = _sample_params()
    traj = _sample_trajectory(params)
    out = tmp_path / f"traj.{ext}"
    save_trajectory(traj, out, random_seed=123, metadata={"env": "test"})
    loaded = load_trajectory(out, read_only=True)

    np.testing.assert_array_equal(loaded.timestamps, traj.timestamps)
    np.testing.assert_array_equal(loaded.states, traj.states)
    assert loaded.energies is not None and traj.energies is not None
    np.testing.assert_array_equal(loaded.energies, traj.energies)
    assert loaded.params == traj.params
    assert loaded.solver == traj.solver
    assert loaded.is_synthetic == traj.is_synthetic
    assert loaded.label == traj.label
    assert not loaded.states.flags.writeable
    assert not loaded.timestamps.flags.writeable


@pytest.mark.parametrize("ext", ["json", "npz", "h5"])
def test_forecast_round_trip_preserves_readonly(tmp_path: Path, ext: str) -> None:
    params = _sample_params()
    traj = _sample_trajectory(params)
    fc = _sample_forecast(params, traj)
    out = tmp_path / f"forecast.{ext}"
    save_forecast(fc, out, random_seed=7)
    loaded = load_forecast(out)

    assert loaded.forecast_id == fc.forecast_id
    assert loaded.origin_time == fc.origin_time
    np.testing.assert_array_equal(loaded.timestamps, fc.timestamps)
    np.testing.assert_array_equal(loaded.predicted_states, fc.predicted_states)
    np.testing.assert_array_equal(loaded.predicted_xy1, fc.predicted_xy1)
    np.testing.assert_array_equal(loaded.predicted_xy2, fc.predicted_xy2)
    assert loaded.uncertainty_xy2 is not None and fc.uncertainty_xy2 is not None
    np.testing.assert_array_equal(loaded.uncertainty_xy2, fc.uncertainty_xy2)
    assert not loaded.predicted_states.flags.writeable
    assert not loaded.timestamps.flags.writeable
    with pytest.raises(ValueError):
        loaded.predicted_states[0, 0] = 999.0


@pytest.mark.parametrize("ext", ["json", "npz", "h5"])
def test_observations_round_trip_preserves_missing_nan_and_status(tmp_path: Path, ext: str) -> None:
    obs = _sample_observations()
    out = tmp_path / f"obs.{ext}"
    save_observations(obs, out)
    loaded = load_observations(out)

    assert len(loaded) == 2
    assert loaded[0].get(MarkerID.P0).status == SampleStatus.MEASURED
    assert loaded[1].get(MarkerID.P1).status == SampleStatus.ESTIMATED
    p2_missing = loaded[1].get(MarkerID.P2)
    assert p2_missing.status == SampleStatus.MISSING
    assert math.isnan(p2_missing.x_px)
    assert math.isnan(p2_missing.y_px)
    assert loaded[1].warnings == ["P2 occluded"]

    if ext == "json":
        # Confirm strictly valid RFC-8259 JSON (no bare NaN token)
        raw_text = out.read_text(encoding="utf-8")
        json.loads(raw_text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


@pytest.mark.parametrize("ext", ["json", "npz", "h5"])
def test_calibration_energy_lyapunov_archive_round_trip(tmp_path: Path, ext: str) -> None:
    cal = _sample_calibration()
    cal_p = tmp_path / f"cal.{ext}"
    save_calibration(cal, cal_p)
    cal2 = load_calibration(cal_p)
    assert cal2.pixels_per_meter == cal.pixels_per_meter
    assert cal2.pivot_px == cal.pivot_px
    assert cal2.homography is not None and cal.homography is not None
    np.testing.assert_array_equal(cal2.homography, cal.homography)

    params = _sample_params()
    er = _sample_energy(_sample_trajectory(params))
    er_p = tmp_path / f"energy.{ext}"
    save_energy_report(er, er_p)
    er2 = load_energy_report(er_p, read_only=True)
    np.testing.assert_array_equal(er2.total, er.total)
    assert er2.relative_drift == er.relative_drift
    assert not er2.total.flags.writeable

    ly = _sample_lyapunov()
    ly_p = tmp_path / f"lyap.{ext}"
    save_lyapunov_result(ly, ly_p)
    ly2 = load_lyapunov_result(ly_p)
    assert ly2.exponent == ly.exponent
    assert ly2.status == "converged"
    assert ly2.confidence_interval == (1.12, 1.30)
    assert ly2.time_series_lambda is not None and ly.time_series_lambda is not None
    np.testing.assert_array_equal(ly2.time_series_lambda, ly.time_series_lambda)

    ar_p = tmp_path / f"archive.{ext}"
    save_archive(
        ar_p,
        arrays={"vec": np.array([1.0, 2.0, np.nan])},
        metadata={"seed": 99},
        random_seed=99,
    )
    ar = load_archive(ar_p, read_only=True)
    assert ar["header"]["software_version"] == chaoscam.__version__
    assert ar["header"]["random_seed"] == 99
    assert math.isnan(float(ar["arrays"]["vec"][2]))
    assert not ar["arrays"]["vec"].flags.writeable


def test_json_checksum_detects_tampering(tmp_path: Path) -> None:
    p = tmp_path / "env.json"
    save_json({"x": 1.0}, p, random_seed=11)
    env = load_json(p)
    assert env["header"]["software_version"] == chaoscam.__version__
    assert env["header"]["random_seed"] == 11

    data = json.loads(p.read_text(encoding="utf-8"))
    data["payload"]["x"] = 2.0
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(StorageError, match="Checksum mismatch"):
        load_json(p, verify_checksum=True)


@pytest.mark.parametrize("array_format", ["npz", "h5", "json"])
def test_experiment_record_bundle_round_trip(tmp_path: Path, array_format: str) -> None:
    rec = _make_record()
    bundle_dir = tmp_path / f"bundle_{array_format}"
    rec.save_bundle(bundle_dir, array_format=array_format)
    assert verify_bundle(bundle_dir) == []

    loaded = ExperimentRecord.load_bundle(bundle_dir, verify_checksums=True)
    assert loaded.id == rec.id
    assert loaded.title == rec.title
    assert loaded.is_synthetic == rec.is_synthetic
    assert loaded.random_seed == 42
    assert loaded.software_version == chaoscam.__version__
    assert loaded.notes == rec.notes
    assert loaded.tags == rec.tags
    assert loaded.params == rec.params
    assert loaded.solver_config == rec.solver_config
    assert len(loaded.observations) == 2
    assert len(loaded.estimated_states) == 5
    assert len(loaded.forecasts) == 1
    assert not loaded.forecasts[0].predicted_states.flags.writeable
    assert loaded.lyapunov_result is not None and loaded.lyapunov_result.exponent == pytest.approx(1.21)
    assert loaded.energy_report is not None
    assert loaded.reference_trajectory is not None
    assert len(loaded.forecast_errors) == 1

    # Tamper a file inside the bundle and ensure verify_bundle catches it
    (bundle_dir / "params.json").write_text('{"tampered": true}', encoding="utf-8")
    issues = verify_bundle(bundle_dir)
    assert len(issues) >= 1
    with pytest.raises(StorageError, match="integrity check failed"):
        ExperimentRecord.load_bundle(bundle_dir, verify_checksums=True)


def test_sqlite_registry_crud_and_safe_queries(tmp_path: Path) -> None:
    db_path = tmp_path / "registry.sqlite"
    bundles_root = tmp_path / "bundles"
    rec1 = _make_record()
    rec2 = ExperimentRecord(
        id="exp_physical_02",
        title="Lab Camera Run",
        is_synthetic=False,
        notes="Measured with 60 fps USB camera",
        tags=["physical", "camera"],
        random_seed=None,
    )

    with ExperimentDatabase(db_path) as db:
        db.save_and_register(rec1, bundles_root, array_format="npz")
        db.insert(rec2)
        assert db.count() == 2
        assert db.count(is_synthetic=True) == 1
        assert db.count(is_synthetic=False) == 1

        got = db.get(rec1.id)
        assert got is not None
        assert got["title"] == rec1.title
        assert got["lyapunov_status"] == "converged"
        assert got["forecast_count"] == 1

        fcs = db.get_forecasts(rec1.id)
        assert len(fcs) == 1
        assert fcs[0]["mae_m"] == pytest.approx(0.004)

        # Parameterized search (including SQL-injection-like input)
        assert len(db.search("Camera")) == 1
        assert len(db.search(tag="validation")) == 1
        assert len(db.search(lyapunov_status="converged", min_forecasts=1)) == 1
        assert db.search("'; DROP TABLE experiments; --") == []
        assert db.count() == 2

        # Invalid order_by rejected
        with pytest.raises(StorageError):
            db.list_experiments(order_by="id; DROP TABLE experiments")

        # Update
        rec2.notes = "Updated lab notes"
        assert db.update(rec2) is True
        assert db.get(rec2.id)["notes"] == "Updated lab notes"  # type: ignore[index]

        # Full load via registered bundle
        full = db.load_record(rec1.id)
        assert full.id == rec1.id
        assert len(full.forecasts) == 1

        # Delete
        assert db.delete(rec2.id) is True
        assert db.get(rec2.id) is None
        assert db.count() == 1

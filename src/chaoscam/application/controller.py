"""End-to-end ChaosCam experimental analysis & research controller."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from chaoscam import __version__
from chaoscam.calibration.physical_scale import calibrate_from_arm_lengths
from chaoscam.capture.video_reader import VideoReader
from chaoscam.chaos.butterfly import analyze_butterfly_effect
from chaoscam.chaos.chaos_map import ChaosMapConfig, generate_chaos_map
from chaoscam.chaos.lyapunov import benettin_largest_lyapunov
from chaoscam.chaos.rosenstein import rosenstein_lyapunov
from chaoscam.chaos.variational import variational_lyapunov_spectrum
from chaoscam.contracts.diagnostics import CalibrationData, LyapunovResult
from chaoscam.contracts.observation import MarkerID
from chaoscam.contracts.parameters import PendulumParameters, SolverConfig, SolverMethod
from chaoscam.contracts.physical_state import PhysicalState, Trajectory
from chaoscam.estimation.angle_reconstruction import observations_to_angles
from chaoscam.estimation.kalman import DoublePendulumEKF
from chaoscam.estimation.velocity import estimate_angular_velocities
from chaoscam.export.csv_export import export_error_series_csv, export_observations_csv, export_trajectory_csv
from chaoscam.export.figures import (
    export_energy_figure,
    export_phase_space_figure,
    export_prediction_error_figure,
)
from chaoscam.export.pdf_report import generate_pdf_report
from chaoscam.physics.energy import build_energy_report
from chaoscam.prediction.error_metrics import evaluate_forecast
from chaoscam.prediction.forecaster import Forecaster
from chaoscam.prediction.horizon import estimate_predictability_horizon
from chaoscam.simulation.ensemble import EnsembleConfig, EnsembleSimulator, PerturbationKind
from chaoscam.solvers.adaptive import solve_trajectory
from chaoscam.storage.database import ExperimentDatabase
from chaoscam.storage.experiment import ExperimentRecord
from chaoscam.tracking.marker_tracker import MarkerTracker, TrackerConfig


class ChaosCamController:
    """High-level orchestration API connecting capture, tracking, physics, chaos, storage, and export."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else None

    def run_simulation(
        self,
        state0: PhysicalState | np.ndarray,
        duration_s: float,
        params: PendulumParameters | None = None,
        solver_config: SolverConfig | None = None,
        fps: float = 120.0,
    ) -> Trajectory:
        p = params or PendulumParameters()
        cfg = solver_config or SolverConfig(method=SolverMethod.DOP853)
        n_steps = max(2, int(round(duration_s * fps)) + 1)
        t_eval = np.linspace(0.0, float(duration_s), n_steps)
        s0 = state0.as_array() if isinstance(state0, PhysicalState) else np.asarray(state0, dtype=np.float64)
        return solve_trajectory(s0, (0.0, float(duration_s)), p, config=cfg, t_eval=t_eval)

    def analyze_video(
        self,
        video_path: str | Path,
        calibration: CalibrationData | None = None,
        params: PendulumParameters | None = None,
        solver_config: SolverConfig | None = None,
        output_dir: str | Path | None = None,
        forecast_horizon_s: float = 2.0,
        tolerance_m: float = 0.01,
        is_synthetic: bool = False,
        tracker_config: TrackerConfig | None = None,
        capture_fps: float | None = None,
        slow_motion_factor: float | None = None,
        export_pdf: bool = True,
        save_to_db: bool = False,
        notes: str = "",
        timestamps_override: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Run the full real CV → calibration → estimation → forecast → chaos → report pipeline."""
        vpath = Path(video_path)
        p = params or PendulumParameters()
        scfg = solver_config or SolverConfig(method=SolverMethod.DOP853)

        # 1. Acquire frames & track physical markers
        with VideoReader(
            vpath,
            capture_fps=capture_fps,
            slow_motion_factor=slow_motion_factor,
            is_synthetic=is_synthetic,
        ) as reader:
            tracker = MarkerTracker(config=tracker_config or TrackerConfig())
            observations = []
            for frame in reader:
                if timestamps_override is not None and frame.frame_index < len(timestamps_override):
                    frame.timestamp = float(timestamps_override[frame.frame_index])
                obs = tracker.process_frame(frame)
                observations.append(obs)

        if not observations:
            raise ValueError(f"No frames read from video: {vpath}")

        # 2. Calibration (supplied or estimated from known arm lengths)
        if calibration is None:
            scale_res = calibrate_from_arm_lengths(observations, p.L1, p.L2)
            calibration = scale_res.calibration

        # 3. Angle reconstruction & causal velocity estimation
        angles = observations_to_angles(observations, calibration)
        ts = np.asarray(angles["timestamps"], dtype=np.float64)
        t1_unw = np.asarray(angles["theta1_unwrapped"], dtype=np.float64)
        t2_unw = np.asarray(angles["theta2_unwrapped"], dtype=np.float64)

        w1_est, w2_est = estimate_angular_velocities(ts, t1_unw, t2_unw, method="backward_diff")
        w1 = np.asarray(w1_est.velocity, dtype=np.float64)
        w2 = np.asarray(w2_est.velocity, dtype=np.float64)

        # 4. Causal Extended Kalman Filter assimilation
        valid_idx = np.flatnonzero(np.isfinite(t1_unw) & np.isfinite(t2_unw))
        if len(valid_idx) < 4:
            raise ValueError("Insufficient valid marker observations to reconstruct dynamical state")

        first = int(valid_idx[0])
        init_state = np.array([t1_unw[first], 0.0, t2_unw[first], 0.0], dtype=np.float64)
        ekf = DoublePendulumEKF(params=p, initial_state=init_state)

        measurements: list[np.ndarray | None] = [
            np.array([t1_unw[i], t2_unw[i]], dtype=np.float64)
            if (np.isfinite(t1_unw[i]) and np.isfinite(t2_unw[i]))
            else None
            for i in range(first, len(ts))
        ]
        filt = ekf.filter_sequence(ts[first:], measurements)
        ekf_states = np.full((len(ts), 4), np.nan, dtype=np.float64)
        ekf_covs = np.full((len(ts), 4, 4), np.nan, dtype=np.float64)
        ekf_states[first:] = filt.states
        ekf_covs[first:] = filt.covariances

        # 5. Open-loop immutable forecast anchored strictly at a causal origin
        origin_pos = min(first + min(10, len(valid_idx) // 3), len(ts) - 2)
        while origin_pos < len(ts) - 2 and not np.all(np.isfinite(ekf_states[origin_pos])):
            origin_pos += 1
        origin_t = float(ts[origin_pos])
        origin_state = PhysicalState.from_array(
            origin_t, ekf_states[origin_pos], covariance=ekf_covs[origin_pos]
        )
        max_h = float(ts[-1] - origin_t)
        effective_horizon = min(float(forecast_horizon_s), max(0.05, max_h))
        forecaster = Forecaster(params=p, solver_config=scfg)
        forecast = forecaster.issue_forecast(
            origin_state=origin_state,
            horizon_s=effective_horizon,
            dt=max(0.005, float(np.median(np.diff(ts))) if len(ts) > 1 else 0.02),
            max_observation_time=origin_t,
            is_retrospective=True,
            label="open_loop_ekf_origin",
        )

        # Evaluate immutable forecast strictly against later observations
        future_mask = ts >= origin_t
        obs_xy2_x = np.full(len(ts), np.nan, dtype=np.float64)
        obs_xy2_y = np.full(len(ts), np.nan, dtype=np.float64)
        for i, obs in enumerate(observations):
            d2 = obs.get(MarkerID.P2)
            if d2.is_valid():
                xm, ym = calibration.pixel_to_meters(d2.x_px, d2.y_px)
                obs_xy2_x[i] = float(xm)
                obs_xy2_y[i] = float(ym)

        obs_t_fut = ts[future_mask]
        obs_states_fut = np.column_stack(
            [t1_unw[future_mask], w1[future_mask], t2_unw[future_mask], w2[future_mask]]
        )
        obs_xy2_fut = np.column_stack([obs_xy2_x[future_mask], obs_xy2_y[future_mask]])

        error_summary = evaluate_forecast(
            forecast=forecast,
            obs_timestamps=obs_t_fut,
            obs_xy2=obs_xy2_fut,
            obs_states=obs_states_fut,
            tolerance_m=tolerance_m,
        )
        horizon_est = estimate_predictability_horizon(
            timestamps=error_summary.timestamps,
            error_series=error_summary.error_series_m,
            origin_time=forecast.origin_time,
            tolerance=tolerance_m,
            unit="m",
        )

        # 6. Energy diagnostics on reconstructed state
        finite_ekf = np.all(np.isfinite(ekf_states), axis=1)
        energy_report = build_energy_report(ts[finite_ekf], ekf_states[finite_ekf], p)

        # 7. Experimental Rosenstein Lyapunov estimate (honest inconclusive allowed)
        try:
            lyap_result = rosenstein_lyapunov(
                series=ekf_states[finite_ekf, 0],
                timestamps=ts[finite_ekf],
            )
        except Exception as exc:
            lyap_result = LyapunovResult(
                method="rosenstein",
                exponent=None,
                status="inconclusive",
                notes=f"Insufficient/unsuitable series: {exc}",
            )

        # 8. Build reproducible ExperimentRecord
        est_traj = Trajectory(
            timestamps=ts[finite_ekf],
            states=ekf_states[finite_ekf],
            params=p,
            solver="EKF+DOP853",
            is_synthetic=is_synthetic,
            label="ekf_reconstructed",
            energies=energy_report.total,
        )
        record = ExperimentRecord(
            title=f"ChaosCam Analysis — {vpath.name}",
            is_synthetic=is_synthetic,
            video_path=str(vpath),
            calibration=calibration,
            params=p,
            solver_config=scfg,
            observations=observations,
            estimated_states=[
                PhysicalState.from_array(ts[i], ekf_states[i], covariance=ekf_covs[i])
                for i in np.flatnonzero(finite_ekf)
            ],
            forecasts=[forecast],
            forecast_errors=[error_summary],
            lyapunov_result=lyap_result,
            energy_report=energy_report,
            notes=notes or "Processed via ChaosCam end-to-end pipeline.",
            software_version=__version__,
        )

        artifacts: dict[str, str] = {}
        if output_dir is not None:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            bundle_dir = record.save_bundle(out / "bundle")
            artifacts["bundle"] = str(bundle_dir)
            artifacts["observations_csv"] = str(
                export_observations_csv(observations, out / "observations.csv", calibration=calibration)
            )
            artifacts["trajectory_csv"] = str(export_trajectory_csv(est_traj, out / "estimated_trajectory.csv"))
            artifacts["error_csv"] = str(export_error_series_csv(error_summary, out / "forecast_error.csv"))
            energy_paths = export_energy_figure(energy_report, out / "energy", formats=("png",))
            phase_paths = export_phase_space_figure(est_traj, out / "phase_space", formats=("png",))
            error_paths = export_prediction_error_figure(error_summary, out / "forecast_error", formats=("png",))
            artifacts["energy_png"] = str(energy_paths[0])
            artifacts["phase_png"] = str(phase_paths[0])
            artifacts["error_png"] = str(error_paths[0])
            if export_pdf:
                artifacts["report_pdf"] = str(generate_pdf_report(record, out / "report.pdf"))

        if save_to_db and self.db_path is not None:
            with ExperimentDatabase(self.db_path) as db:
                db.upsert(record)

        return {
            "record": record,
            "calibration": calibration,
            "observations": observations,
            "angles": angles,
            "ekf_trajectory": est_traj,
            "forecast": forecast,
            "error_summary": error_summary,
            "horizon": horizon_est,
            "energy_report": energy_report,
            "lyapunov_result": lyap_result,
            "artifacts": artifacts,
        }

    def run_butterfly(
        self,
        state0: np.ndarray,
        params: PendulumParameters,
        perturbation: float = 1e-6,
        count: int = 100,
        duration_s: float = 15.0,
        fps: float = 60.0,
    ) -> dict[str, Any]:
        sim = EnsembleSimulator()
        cfg = EnsembleConfig(
            n_members=count,
            perturbation_kind=PerturbationKind.DELIBERATE,
            state_std=(perturbation, 0.0, perturbation, 0.0),
            dt=1.0 / max(fps, 1.0),
        )
        t_eval = np.linspace(0.0, float(duration_s), max(2, int(round(duration_s * fps)) + 1))
        ens_res = sim.run(np.asarray(state0, dtype=np.float64), t_eval, params, cfg)
        div_res = analyze_butterfly_effect(
            state0=np.asarray(state0, dtype=np.float64),
            params=params,
            perturbation_scales=(max(perturbation, 1e-8),),
            total_time=duration_s,
        )
        return {"ensemble": ens_res, "divergence": div_res}

    def run_lyapunov(
        self,
        method: str,
        state0: np.ndarray,
        params: PendulumParameters,
        duration_s: float = 120.0,
    ) -> LyapunovResult:
        if method == "variational":
            return variational_lyapunov_spectrum(
                state0=np.asarray(state0, dtype=np.float64),
                params=params,
                total_time=duration_s,
            )
        return benettin_largest_lyapunov(
            state0=np.asarray(state0, dtype=np.float64),
            params=params,
            total_time=duration_s,
        )

    def run_chaos_map(
        self,
        resolution: int = 64,
        duration_s: float = 20.0,
        params: PendulumParameters | None = None,
    ) -> Any:
        cfg = ChaosMapConfig(
            nx=resolution,
            ny=resolution,
            total_time=duration_s,
            params=params or PendulumParameters(),
        )
        return generate_chaos_map(cfg)

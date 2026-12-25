"""CSV, Excel-compatible CSV (UTF-8 BOM), and TSV exporters with explicit units."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from chaoscam.contracts.diagnostics import CalibrationData, EnergyReport, LyapunovResult
from chaoscam.contracts.forecast import Forecast, ForecastErrorSummary
from chaoscam.contracts.observation import FrameObservation, MarkerID
from chaoscam.contracts.parameters import PendulumParameters
from chaoscam.contracts.physical_state import PhysicalState, Trajectory
from chaoscam.core.exceptions import StorageError


def _resolve_writer_options(path: str | Path, fmt: str | None) -> tuple[str, str]:
    """Return ``(separator, encoding)`` for csv, excel_csv, or tsv."""
    if fmt is None:
        ext = Path(path).suffix.lower()
        key = "tsv" if ext == ".tsv" else "csv"
    else:
        key = fmt.lower().strip()
    if key == "csv":
        return ",", "utf-8"
    if key in {"excel_csv", "excel", "csv_bom"}:
        return ",", "utf-8-sig"
    if key == "tsv":
        return "\t", "utf-8"
    raise StorageError(f"Unsupported tabular export format {fmt!r}; use csv, excel_csv, or tsv")


def _write_dataframe(df: pd.DataFrame, path: str | Path, fmt: str | None = None) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sep, encoding = _resolve_writer_options(dest, fmt)
    try:
        df.to_csv(dest, index=False, sep=sep, encoding=encoding)
    except OSError as exc:
        raise StorageError(f"Failed writing tabular export to {dest}: {exc}") from exc
    return dest


def trajectory_to_dataframe(trajectory: Trajectory) -> pd.DataFrame:
    """Convert a `Trajectory` to a DataFrame with explicit SI unit columns."""
    x1, y1, x2, y2 = trajectory.cartesian()
    data: dict[str, object] = {
        "t_s": trajectory.timestamps,
        "theta1_rad": trajectory.theta1,
        "omega1_rad_s": trajectory.omega1,
        "theta2_rad": trajectory.theta2,
        "omega2_rad_s": trajectory.omega2,
        "x1_m": x1,
        "y1_m": y1,
        "x2_m": x2,
        "y2_m": y2,
    }
    if trajectory.energies is not None:
        data["energy_J"] = trajectory.energies
    return pd.DataFrame(data)


def export_trajectory_csv(
    trajectory: Trajectory,
    output_path: str | Path,
    *,
    fmt: str | None = None,
) -> Path:
    """Export a `Trajectory` to CSV / Excel-compatible CSV / TSV."""
    return _write_dataframe(trajectory_to_dataframe(trajectory), output_path, fmt)


def observations_to_dataframe(
    observations: Sequence[FrameObservation],
    *,
    calibration: CalibrationData | None = None,
) -> pd.DataFrame:
    """Convert frame observations to a DataFrame preserving `SampleStatus` explicitly."""
    rows: list[dict[str, object]] = []
    for obs in observations:
        row: dict[str, object] = {
            "frame_index": obs.frame_index,
            "t_s": obs.timestamp,
            "quality_score": obs.quality_score,
            "arm1_px": obs.arm1_px,
            "arm2_px": obs.arm2_px,
            "blur_score": obs.blur_score,
            "is_synthetic": obs.is_synthetic,
        }
        for mid in (MarkerID.P0, MarkerID.P1, MarkerID.P2):
            det = obs.get(mid)
            prefix = mid.value
            row[f"{prefix}_x_px"] = det.x_px
            row[f"{prefix}_y_px"] = det.y_px
            row[f"{prefix}_confidence"] = det.confidence
            row[f"{prefix}_status"] = det.status.value
            row[f"{prefix}_radius_px"] = det.radius_px
            row[f"{prefix}_area_px"] = det.area_px
            row[f"{prefix}_circularity"] = det.circularity
            row[f"{prefix}_method"] = det.method
            if calibration is not None and mid in (MarkerID.P1, MarkerID.P2):
                if det.is_valid() and np.isfinite(det.x_px) and np.isfinite(det.y_px):
                    xm, ym = calibration.pixel_to_meters(det.x_px, det.y_px)
                    row[f"{prefix}_x_m"] = float(xm)
                    row[f"{prefix}_y_m"] = float(ym)
                else:
                    row[f"{prefix}_x_m"] = float("nan")
                    row[f"{prefix}_y_m"] = float("nan")
        row["warnings"] = "; ".join(obs.warnings)
        rows.append(row)
    return pd.DataFrame(rows)


def export_observations_csv(
    observations: Sequence[FrameObservation],
    output_path: str | Path,
    *,
    calibration: CalibrationData | None = None,
    fmt: str | None = None,
) -> Path:
    """Export frame observations (with `SampleStatus` columns) to CSV/TSV."""
    return _write_dataframe(
        observations_to_dataframe(observations, calibration=calibration),
        output_path,
        fmt,
    )


def estimated_states_to_dataframe(
    states: Sequence[PhysicalState],
    *,
    params: PendulumParameters | None = None,
) -> pd.DataFrame:
    """Convert estimated `PhysicalState` records to a DataFrame with SI unit columns."""
    rows: list[dict[str, object]] = []
    for st in states:
        row: dict[str, object] = {
            "t_s": st.timestamp,
            "theta1_rad": st.theta1,
            "omega1_rad_s": st.omega1,
            "theta2_rad": st.theta2,
            "omega2_rad_s": st.omega2,
            "status": st.status.value,
        }
        if params is not None:
            (x1, y1), (x2, y2) = st.cartesian(params)
            row["x1_m"] = x1
            row["y1_m"] = y1
            row["x2_m"] = x2
            row["y2_m"] = y2
        if st.covariance is not None and st.covariance.shape == (4, 4):
            diag = np.diag(st.covariance)
            stds = np.sqrt(np.maximum(diag, 0.0))
            row["std_theta1_rad"] = float(stds[0])
            row["std_omega1_rad_s"] = float(stds[1])
            row["std_theta2_rad"] = float(stds[2])
            row["std_omega2_rad_s"] = float(stds[3])
        rows.append(row)
    return pd.DataFrame(rows)


def export_estimated_states_csv(
    states: Sequence[PhysicalState],
    output_path: str | Path,
    *,
    params: PendulumParameters | None = None,
    fmt: str | None = None,
) -> Path:
    """Export estimated states to CSV/TSV."""
    return _write_dataframe(estimated_states_to_dataframe(states, params=params), output_path, fmt)


def forecasts_to_dataframe(forecasts: Forecast | Iterable[Forecast]) -> pd.DataFrame:
    """Convert one or more `Forecast` objects into a unit-annotated DataFrame."""
    fc_list = [forecasts] if isinstance(forecasts, Forecast) else list(forecasts)
    frames: list[pd.DataFrame] = []
    for fc in fc_list:
        n = fc.timestamps.shape[0]
        data: dict[str, object] = {
            "forecast_id": [fc.forecast_id] * n,
            "origin_time_s": np.full(n, fc.origin_time, dtype=np.float64),
            "t_s": fc.timestamps,
            "dt_from_origin_s": fc.timestamps - fc.origin_time,
            "theta1_rad": fc.predicted_states[:, 0],
            "omega1_rad_s": fc.predicted_states[:, 1],
            "theta2_rad": fc.predicted_states[:, 2],
            "omega2_rad_s": fc.predicted_states[:, 3],
            "x1_m": fc.predicted_xy1[:, 0],
            "y1_m": fc.predicted_xy1[:, 1],
            "x2_m": fc.predicted_xy2[:, 0],
            "y2_m": fc.predicted_xy2[:, 1],
            "uncertainty_xy2_m": (
                fc.uncertainty_xy2
                if fc.uncertainty_xy2 is not None
                else np.full(n, np.nan, dtype=np.float64)
            ),
            "is_retrospective": [fc.is_retrospective] * n,
            "label": [fc.label] * n,
        }
        frames.append(pd.DataFrame(data))
    if not frames:
        return pd.DataFrame(
            columns=[
                "forecast_id",
                "origin_time_s",
                "t_s",
                "dt_from_origin_s",
                "theta1_rad",
                "omega1_rad_s",
                "theta2_rad",
                "omega2_rad_s",
                "x1_m",
                "y1_m",
                "x2_m",
                "y2_m",
                "uncertainty_xy2_m",
                "is_retrospective",
                "label",
            ]
        )
    return pd.concat(frames, ignore_index=True)


def export_forecasts_csv(
    forecasts: Forecast | Iterable[Forecast],
    output_path: str | Path,
    *,
    fmt: str | None = None,
) -> Path:
    """Export one or more immutable `Forecast` objects to CSV/TSV."""
    return _write_dataframe(forecasts_to_dataframe(forecasts), output_path, fmt)


def error_series_to_dataframe(
    errors: ForecastErrorSummary | Iterable[ForecastErrorSummary],
) -> pd.DataFrame:
    """Convert one or more `ForecastErrorSummary` series to a DataFrame with SI units."""
    err_list = [errors] if isinstance(errors, ForecastErrorSummary) else list(errors)
    frames: list[pd.DataFrame] = []
    for err in err_list:
        t = np.asarray(err.timestamps, dtype=np.float64)
        e = np.asarray(err.error_series_m, dtype=np.float64)
        n = t.shape[0]
        t0 = float(t[0]) if n > 0 else 0.0
        frames.append(
            pd.DataFrame(
                {
                    "forecast_id": [err.forecast_id] * n,
                    "t_s": t,
                    "dt_from_origin_s": t - t0,
                    "error_m": e,
                    "tolerance_m": np.full(n, err.tolerance_m, dtype=np.float64),
                    "within_tolerance": e <= err.tolerance_m,
                    "mae_m": np.full(n, err.mae_m, dtype=np.float64),
                    "rmse_m": np.full(n, err.rmse_m, dtype=np.float64),
                    "max_error_m": np.full(n, err.max_error_m, dtype=np.float64),
                    "angular_rmse_rad": np.full(n, err.angular_rmse_rad, dtype=np.float64),
                    "observed_horizon_s": np.full(
                        n,
                        np.nan if err.observed_horizon_s is None else err.observed_horizon_s,
                        dtype=np.float64,
                    ),
                    "is_reliable": [err.is_reliable] * n,
                }
            )
        )
    if not frames:
        return pd.DataFrame(
            columns=[
                "forecast_id",
                "t_s",
                "dt_from_origin_s",
                "error_m",
                "tolerance_m",
                "within_tolerance",
                "mae_m",
                "rmse_m",
                "max_error_m",
                "angular_rmse_rad",
                "observed_horizon_s",
                "is_reliable",
            ]
        )
    return pd.concat(frames, ignore_index=True)


def export_error_series_csv(
    errors: ForecastErrorSummary | Iterable[ForecastErrorSummary],
    output_path: str | Path,
    *,
    fmt: str | None = None,
) -> Path:
    """Export forecast error series to CSV/TSV."""
    return _write_dataframe(error_series_to_dataframe(errors), output_path, fmt)


def energy_report_to_dataframe(report: EnergyReport) -> pd.DataFrame:
    """Convert an `EnergyReport` to a DataFrame with explicit joule units."""
    scale = report.reference_scale if report.reference_scale != 0.0 else 1.0
    drift = report.total - report.initial_energy
    data: dict[str, object] = {
        "t_s": report.timestamps,
        "kinetic_trans_J": report.kinetic_trans,
        "kinetic_rot_J": report.kinetic_rot,
        "kinetic_total_J": report.kinetic_total,
        "potential_J": report.potential,
        "total_energy_J": report.total,
        "energy_drift_J": drift,
        "relative_drift": drift / scale,
    }
    if report.expected_dissipation is not None:
        data["expected_dissipation_J"] = report.expected_dissipation
    if report.residual_discrepancy is not None:
        data["residual_discrepancy_J"] = report.residual_discrepancy
    return pd.DataFrame(data)


def export_energy_report_csv(
    report: EnergyReport,
    output_path: str | Path,
    *,
    fmt: str | None = None,
) -> Path:
    """Export an `EnergyReport` to CSV/TSV."""
    return _write_dataframe(energy_report_to_dataframe(report), output_path, fmt)


def lyapunov_to_dataframe(result: LyapunovResult) -> pd.DataFrame:
    """Convert a `LyapunovResult` finite-time convergence series to a DataFrame."""
    if result.time_series_t is None or result.time_series_lambda is None:
        return pd.DataFrame(
            [
                {
                    "t_s": np.nan,
                    "lambda_1_per_s": np.nan if result.exponent is None else result.exponent,
                    "method": result.method,
                    "status": result.status,
                    "units": result.units,
                }
            ]
        )
    n = len(result.time_series_t)
    return pd.DataFrame(
        {
            "t_s": result.time_series_t,
            "lambda_1_per_s": result.time_series_lambda,
            "method": [result.method] * n,
            "status": [result.status] * n,
            "units": [result.units] * n,
        }
    )


def export_lyapunov_csv(
    result: LyapunovResult,
    output_path: str | Path,
    *,
    fmt: str | None = None,
) -> Path:
    """Export Lyapunov convergence series (or summary row) to CSV/TSV."""
    return _write_dataframe(lyapunov_to_dataframe(result), output_path, fmt)

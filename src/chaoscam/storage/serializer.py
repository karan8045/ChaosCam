"""Serialization utilities for ChaosCam experiment artifacts (JSON, HDF5, NPZ).

Preserves exact float64 timestamps, random seeds, software version, sample
provenance statuses, read-only integrity on frozen forecasts, and SHA-256
checksums. Never uses unsafe pickle deserialization.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import h5py
import numpy as np

import chaoscam
from chaoscam.contracts.diagnostics import CalibrationData, EnergyReport, LyapunovResult
from chaoscam.contracts.forecast import Forecast, ForecastErrorSummary
from chaoscam.contracts.observation import FrameObservation
from chaoscam.contracts.parameters import PendulumParameters, SolverConfig
from chaoscam.contracts.physical_state import PhysicalState, Trajectory
from chaoscam.core.exceptions import StorageError

SCHEMA_VERSION = "1.0.0"

_SPECIAL_FLOAT_KEY = "__chaoscam_float__"
_VALID_FORMATS = {"json", "hdf5", "h5", "npz"}


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def normalize_format(fmt: str | None, path: str | Path) -> str:
    """Resolve and validate serialization format from explicit arg or file suffix."""
    if fmt is not None:
        key = fmt.lower().lstrip(".")
    else:
        key = Path(path).suffix.lower().lstrip(".")
    if key == "h5":
        key = "hdf5"
    if key not in {"json", "hdf5", "npz"}:
        raise StorageError(f"Unsupported serialization format {key!r}; expected one of json, hdf5, h5, npz")
    return key


def compute_sha256_bytes(data: bytes) -> str:
    """Compute hexadecimal SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_file_sha256(path: str | Path) -> str:
    """Compute hexadecimal SHA-256 digest of a file on disk."""
    p = Path(path)
    if not p.is_file():
        raise StorageError(f"Cannot hash missing file: {p}")
    digest = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _encode_json_safe(obj: Any) -> Any:
    """Recursively convert Python/NumPy values to RFC-8259-strict JSON structures.

    Non-finite floats (NaN, Inf, -Inf) are encoded reversibly so missing marker
    coordinates and diagnostics round-trip without producing invalid JSON tokens.
    """
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj):
            return {_SPECIAL_FLOAT_KEY: "nan"}
        if math.isinf(obj):
            return {_SPECIAL_FLOAT_KEY: "inf" if obj > 0 else "-inf"}
        return obj
    if isinstance(obj, np.floating):
        return _encode_json_safe(float(obj))
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _encode_json_safe(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _encode_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_encode_json_safe(v) for v in obj]
    raise StorageError(f"Object of type {type(obj).__name__} is not JSON-serializable")


def _decode_json_safe(obj: Any) -> Any:
    """Reverse RFC-8259 special-float encoding produced by `_encode_json_safe`."""
    if isinstance(obj, dict):
        if len(obj) == 1 and _SPECIAL_FLOAT_KEY in obj:
            token = obj[_SPECIAL_FLOAT_KEY]
            if token == "nan":
                return float("nan")
            if token == "inf":
                return float("inf")
            if token == "-inf":
                return float("-inf")
            raise StorageError(f"Unknown special float token: {token!r}")
        return {k: _decode_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode_json_safe(v) for v in obj]
    return obj


def _dumps_canonical(payload: Any) -> str:
    safe = _encode_json_safe(payload)
    return json.dumps(safe, indent=2, sort_keys=True, allow_nan=False)


def _dumps_compact(payload: Any) -> str:
    safe = _encode_json_safe(payload)
    return json.dumps(safe, separators=(",", ":"), sort_keys=True, allow_nan=False)


def _loads_safe(text: str) -> Any:
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise StorageError(f"Invalid JSON content: {exc}") from exc
    return _decode_json_safe(raw)


def _make_header(
    artifact_type: str,
    *,
    random_seed: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": artifact_type,
        "software_version": chaoscam.__version__,
        "saved_at_utc": _utc_now_iso(),
        "random_seed": random_seed,
        "metadata": dict(metadata) if metadata else {},
    }


def _payload_checksum(payload: Any) -> str:
    return compute_sha256_bytes(_dumps_compact(payload).encode("utf-8"))


def _arrays_checksum(arrays: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for name in sorted(arrays):
        arr = np.ascontiguousarray(arrays[name])
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(arr.dtype).encode("utf-8"))
        digest.update(str(arr.shape).encode("utf-8"))
        digest.update(b"\0")
        digest.update(arr.tobytes())
    return digest.hexdigest()


def _maybe_readonly(arr: np.ndarray, read_only: bool) -> np.ndarray:
    out = np.array(arr, copy=True)
    if read_only:
        out.setflags(write=False)
    return out


# ---------------------------------------------------------------------------
# Generic JSON envelope
# ---------------------------------------------------------------------------


def save_json(
    payload: Any,
    path: str | Path,
    *,
    artifact_type: str = "generic",
    random_seed: int | None = None,
    metadata: dict[str, Any] | None = None,
    checksum: bool = True,
) -> Path:
    """Save a JSON-serializable object inside a versioned, checksummed envelope."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    header = _make_header(artifact_type, random_seed=random_seed, metadata=metadata)
    envelope: dict[str, Any] = {
        "header": header,
        "payload": payload,
    }
    if checksum:
        envelope["sha256"] = _payload_checksum(payload)
    try:
        dest.write_text(_dumps_canonical(envelope), encoding="utf-8")
    except OSError as exc:
        raise StorageError(f"Failed writing JSON to {dest}: {exc}") from exc
    return dest


def load_json(path: str | Path, *, verify_checksum: bool = True) -> dict[str, Any]:
    """Load a versioned JSON envelope and optionally verify its SHA-256 checksum."""
    src = Path(path)
    if not src.is_file():
        raise StorageError(f"JSON file not found: {src}")
    try:
        text = src.read_text(encoding="utf-8")
    except OSError as exc:
        raise StorageError(f"Failed reading JSON from {src}: {exc}") from exc
    envelope = _loads_safe(text)
    if not isinstance(envelope, dict) or "payload" not in envelope:
        raise StorageError(f"Malformed ChaosCam JSON envelope in {src}")
    if verify_checksum and "sha256" in envelope:
        expected = envelope["sha256"]
        actual = _payload_checksum(envelope["payload"])
        if actual != expected:
            raise StorageError(
                f"Checksum mismatch in {src}: expected {expected}, computed {actual}"
            )
    return envelope


# ---------------------------------------------------------------------------
# Artifact dict helpers (for EnergyReport, LyapunovResult, ForecastErrorSummary)
# ---------------------------------------------------------------------------


def energy_report_to_dict(report: EnergyReport) -> dict[str, Any]:
    return {
        "timestamps": report.timestamps.tolist(),
        "kinetic_trans": report.kinetic_trans.tolist(),
        "kinetic_rot": report.kinetic_rot.tolist(),
        "kinetic_total": report.kinetic_total.tolist(),
        "potential": report.potential.tolist(),
        "total": report.total.tolist(),
        "initial_energy": float(report.initial_energy),
        "max_drift": float(report.max_drift),
        "relative_drift": float(report.relative_drift),
        "expected_dissipation": None
        if report.expected_dissipation is None
        else report.expected_dissipation.tolist(),
        "residual_discrepancy": None
        if report.residual_discrepancy is None
        else report.residual_discrepancy.tolist(),
        "reference_scale": float(report.reference_scale),
    }


def energy_report_from_dict(data: dict[str, Any], *, read_only: bool = False) -> EnergyReport:
    def _arr(key: str) -> np.ndarray:
        return _maybe_readonly(np.asarray(data[key], dtype=np.float64), read_only)

    def _opt_arr(key: str) -> np.ndarray | None:
        val = data.get(key)
        return None if val is None else _maybe_readonly(np.asarray(val, dtype=np.float64), read_only)

    return EnergyReport(
        timestamps=_arr("timestamps"),
        kinetic_trans=_arr("kinetic_trans"),
        kinetic_rot=_arr("kinetic_rot"),
        kinetic_total=_arr("kinetic_total"),
        potential=_arr("potential"),
        total=_arr("total"),
        initial_energy=float(data["initial_energy"]),
        max_drift=float(data["max_drift"]),
        relative_drift=float(data["relative_drift"]),
        expected_dissipation=_opt_arr("expected_dissipation"),
        residual_discrepancy=_opt_arr("residual_discrepancy"),
        reference_scale=float(data.get("reference_scale", 1.0)),
    )


def lyapunov_result_to_dict(result: LyapunovResult) -> dict[str, Any]:
    out = result.to_dict()
    out["time_series_t"] = None if result.time_series_t is None else result.time_series_t.tolist()
    out["time_series_lambda"] = (
        None if result.time_series_lambda is None else result.time_series_lambda.tolist()
    )
    return out


def lyapunov_result_from_dict(data: dict[str, Any], *, read_only: bool = False) -> LyapunovResult:
    ci_raw = data.get("confidence_interval")
    ci = None if ci_raw is None else (float(ci_raw[0]), float(ci_raw[1]))
    ts_t = data.get("time_series_t")
    ts_l = data.get("time_series_lambda")
    return LyapunovResult(
        method=str(data["method"]),
        exponent=None if data.get("exponent") is None else float(data["exponent"]),
        spectrum=None if data.get("spectrum") is None else [float(v) for v in data["spectrum"]],
        time_series_t=None
        if ts_t is None
        else _maybe_readonly(np.asarray(ts_t, dtype=np.float64), read_only),
        time_series_lambda=None
        if ts_l is None
        else _maybe_readonly(np.asarray(ts_l, dtype=np.float64), read_only),
        status=str(data.get("status", "inconclusive")),
        confidence_interval=ci,
        units=str(data.get("units", "1/s")),
        notes=str(data.get("notes", "")),
        metadata=dict(data.get("metadata", {})),
    )


def forecast_error_to_dict(err: ForecastErrorSummary) -> dict[str, Any]:
    return {
        "forecast_id": err.forecast_id,
        "horizon_s": float(err.horizon_s),
        "mae_m": float(err.mae_m),
        "rmse_m": float(err.rmse_m),
        "max_error_m": float(err.max_error_m),
        "angular_rmse_rad": float(err.angular_rmse_rad),
        "observed_horizon_s": None if err.observed_horizon_s is None else float(err.observed_horizon_s),
        "tolerance_m": float(err.tolerance_m),
        "timestamps": err.timestamps.tolist(),
        "error_series_m": err.error_series_m.tolist(),
        "is_reliable": bool(err.is_reliable),
        "metadata": dict(err.metadata),
    }


def forecast_error_from_dict(data: dict[str, Any], *, read_only: bool = False) -> ForecastErrorSummary:
    return ForecastErrorSummary(
        forecast_id=str(data["forecast_id"]),
        horizon_s=float(data["horizon_s"]),
        mae_m=float(data["mae_m"]),
        rmse_m=float(data["rmse_m"]),
        max_error_m=float(data["max_error_m"]),
        angular_rmse_rad=float(data["angular_rmse_rad"]),
        observed_horizon_s=None
        if data.get("observed_horizon_s") is None
        else float(data["observed_horizon_s"]),
        tolerance_m=float(data["tolerance_m"]),
        timestamps=_maybe_readonly(np.asarray(data["timestamps"], dtype=np.float64), read_only),
        error_series_m=_maybe_readonly(np.asarray(data["error_series_m"], dtype=np.float64), read_only),
        is_reliable=bool(data["is_reliable"]),
        metadata=dict(data.get("metadata", {})),
    )


def trajectory_to_dict(traj: Trajectory) -> dict[str, Any]:
    return {
        "timestamps": traj.timestamps.tolist(),
        "states": traj.states.tolist(),
        "params": traj.params.to_dict(),
        "solver": traj.solver,
        "is_synthetic": bool(traj.is_synthetic),
        "label": traj.label,
        "energies": None if traj.energies is None else traj.energies.tolist(),
        "metadata": dict(traj.metadata),
    }


def trajectory_from_dict(data: dict[str, Any], *, read_only: bool = False) -> Trajectory:
    energies = data.get("energies")
    traj = Trajectory(
        timestamps=_maybe_readonly(np.asarray(data["timestamps"], dtype=np.float64), read_only),
        states=_maybe_readonly(np.asarray(data["states"], dtype=np.float64), read_only),
        params=PendulumParameters.from_dict(data["params"]),
        solver=str(data.get("solver", "DOP853")),
        is_synthetic=bool(data.get("is_synthetic", False)),
        label=str(data.get("label", "")),
        energies=None
        if energies is None
        else _maybe_readonly(np.asarray(energies, dtype=np.float64), read_only),
        metadata=dict(data.get("metadata", {})),
    )
    if read_only:
        traj.timestamps.setflags(write=False)
        traj.states.setflags(write=False)
        if traj.energies is not None:
            traj.energies.setflags(write=False)
    return traj


# ---------------------------------------------------------------------------
# NPZ & HDF5 low-level helpers
# ---------------------------------------------------------------------------


def _write_npz(
    path: Path,
    header: dict[str, Any],
    arrays: dict[str, np.ndarray],
    meta_payload: dict[str, Any],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean_arrays = {k: np.asarray(v) for k, v in arrays.items()}
    checksum = _arrays_checksum(clean_arrays)
    meta_json = _dumps_compact(meta_payload)
    header_json = _dumps_compact(header)
    meta_checksum = compute_sha256_bytes(meta_json.encode("utf-8"))
    store: dict[str, np.ndarray] = dict(clean_arrays)
    store["__header_json__"] = np.array(header_json, dtype=str)
    store["__meta_json__"] = np.array(meta_json, dtype=str)
    store["__arrays_sha256__"] = np.array(checksum, dtype=str)
    store["__meta_sha256__"] = np.array(meta_checksum, dtype=str)
    try:
        # Ensure numpy writes with exact .npz suffix without appending another .npz
        with path.open("wb") as fh:
            np.savez_compressed(fh, **store)
    except OSError as exc:
        raise StorageError(f"Failed writing NPZ to {path}: {exc}") from exc
    return path


def _read_npz(
    path: Path,
    *,
    verify_checksum: bool = True,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    if not path.is_file():
        raise StorageError(f"NPZ file not found: {path}")
    try:
        with np.load(path, allow_pickle=False) as archive:
            keys = set(archive.files)
            if "__header_json__" not in keys or "__meta_json__" not in keys:
                raise StorageError(f"Malformed ChaosCam NPZ archive: {path}")
            header = _loads_safe(str(archive["__header_json__"].item()))
            meta_str = str(archive["__meta_json__"].item())
            meta = _loads_safe(meta_str)
            arrays = {
                k: np.array(archive[k], copy=True)
                for k in sorted(keys)
                if not k.startswith("__")
            }
            if verify_checksum and "__arrays_sha256__" in keys:
                expected_arr = str(archive["__arrays_sha256__"].item())
                actual_arr = _arrays_checksum(arrays)
                if actual_arr != expected_arr:
                    raise StorageError(
                        f"Array checksum mismatch in {path}: expected {expected_arr}, got {actual_arr}"
                    )
            if verify_checksum and "__meta_sha256__" in keys:
                expected_meta = str(archive["__meta_sha256__"].item())
                actual_meta = compute_sha256_bytes(meta_str.encode("utf-8"))
                if actual_meta != expected_meta:
                    raise StorageError(
                        f"Metadata checksum mismatch in {path}: expected {expected_meta}, got {actual_meta}"
                    )
    except StorageError:
        raise
    except Exception as exc:
        raise StorageError(f"Failed reading NPZ from {path}: {exc}") from exc
    return header, arrays, meta


def _write_hdf5(
    path: Path,
    header: dict[str, Any],
    arrays: dict[str, np.ndarray],
    meta_payload: dict[str, Any],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean_arrays = {k: np.asarray(v) for k, v in arrays.items()}
    checksum = _arrays_checksum(clean_arrays)
    meta_json = _dumps_compact(meta_payload)
    header_json = _dumps_compact(header)
    meta_checksum = compute_sha256_bytes(meta_json.encode("utf-8"))
    try:
        with h5py.File(path, "w") as h5:
            h5.attrs["header_json"] = header_json
            h5.attrs["meta_json"] = meta_json
            h5.attrs["arrays_sha256"] = checksum
            h5.attrs["meta_sha256"] = meta_checksum
            h5.attrs["schema_version"] = header["schema_version"]
            h5.attrs["artifact_type"] = header["artifact_type"]
            h5.attrs["software_version"] = header["software_version"]
            h5.attrs["saved_at_utc"] = header["saved_at_utc"]
            if header.get("random_seed") is not None:
                h5.attrs["random_seed"] = int(header["random_seed"])
            grp = h5.create_group("data")
            for k, arr in clean_arrays.items():
                if arr.ndim == 0:
                    grp.create_dataset(k, data=arr)
                else:
                    grp.create_dataset(k, data=arr, compression="gzip", compression_opts=4)
    except OSError as exc:
        raise StorageError(f"Failed writing HDF5 to {path}: {exc}") from exc
    return path


def _read_hdf5(
    path: Path,
    *,
    verify_checksum: bool = True,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    if not path.is_file():
        raise StorageError(f"HDF5 file not found: {path}")
    try:
        with h5py.File(path, "r") as h5:
            if "header_json" not in h5.attrs or "meta_json" not in h5.attrs:
                raise StorageError(f"Malformed ChaosCam HDF5 archive: {path}")
            header = _loads_safe(str(h5.attrs["header_json"]))
            meta_str = str(h5.attrs["meta_json"])
            meta = _loads_safe(meta_str)
            arrays: dict[str, np.ndarray] = {}
            if "data" in h5:
                grp = h5["data"]
                for k in sorted(grp.keys()):
                    arrays[k] = np.array(grp[k][...], copy=True)
            if verify_checksum and "arrays_sha256" in h5.attrs:
                expected_arr = str(h5.attrs["arrays_sha256"])
                actual_arr = _arrays_checksum(arrays)
                if actual_arr != expected_arr:
                    raise StorageError(
                        f"Array checksum mismatch in {path}: expected {expected_arr}, got {actual_arr}"
                    )
            if verify_checksum and "meta_sha256" in h5.attrs:
                expected_meta = str(h5.attrs["meta_sha256"])
                actual_meta = compute_sha256_bytes(meta_str.encode("utf-8"))
                if actual_meta != expected_meta:
                    raise StorageError(
                        f"Metadata checksum mismatch in {path}: expected {expected_meta}, got {actual_meta}"
                    )
    except StorageError:
        raise
    except Exception as exc:
        raise StorageError(f"Failed reading HDF5 from {path}: {exc}") from exc
    return header, arrays, meta


# ---------------------------------------------------------------------------
# Trajectory
# ---------------------------------------------------------------------------


def _trajectory_arrays(traj: Trajectory) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    arrays: dict[str, np.ndarray] = {
        "timestamps": np.asarray(traj.timestamps, dtype=np.float64),
        "states": np.asarray(traj.states, dtype=np.float64),
    }
    if traj.energies is not None:
        arrays["energies"] = np.asarray(traj.energies, dtype=np.float64)
    meta = {
        "params": traj.params.to_dict(),
        "solver": traj.solver,
        "is_synthetic": bool(traj.is_synthetic),
        "label": traj.label,
        "has_energies": traj.energies is not None,
        "metadata": dict(traj.metadata),
    }
    return arrays, meta


def _trajectory_from_arrays(
    arrays: dict[str, np.ndarray],
    meta: dict[str, Any],
    *,
    read_only: bool = False,
) -> Trajectory:
    ts = _maybe_readonly(np.asarray(arrays["timestamps"], dtype=np.float64), read_only)
    st = _maybe_readonly(np.asarray(arrays["states"], dtype=np.float64), read_only)
    en = None
    if meta.get("has_energies") and "energies" in arrays:
        en = _maybe_readonly(np.asarray(arrays["energies"], dtype=np.float64), read_only)
    traj = Trajectory(
        timestamps=ts,
        states=st,
        params=PendulumParameters.from_dict(meta["params"]),
        solver=str(meta.get("solver", "DOP853")),
        is_synthetic=bool(meta.get("is_synthetic", False)),
        label=str(meta.get("label", "")),
        energies=en,
        metadata=dict(meta.get("metadata", {})),
    )
    if read_only:
        traj.timestamps.setflags(write=False)
        traj.states.setflags(write=False)
        if traj.energies is not None:
            traj.energies.setflags(write=False)
    return traj


def save_trajectory(
    traj: Trajectory,
    path: str | Path,
    fmt: str | None = None,
    *,
    random_seed: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a `Trajectory` to JSON, HDF5, or NPZ."""
    resolved = normalize_format(fmt, path)
    dest = Path(path)
    if resolved == "json":
        return save_json(
            trajectory_to_dict(traj),
            dest,
            artifact_type="trajectory",
            random_seed=random_seed,
            metadata=metadata,
        )
    header = _make_header("trajectory", random_seed=random_seed, metadata=metadata)
    arrays, meta = _trajectory_arrays(traj)
    if resolved == "npz":
        return _write_npz(dest, header, arrays, meta)
    return _write_hdf5(dest, header, arrays, meta)


def load_trajectory(
    path: str | Path,
    fmt: str | None = None,
    *,
    read_only: bool = False,
    verify_checksum: bool = True,
) -> Trajectory:
    """Load a `Trajectory` from JSON, HDF5, or NPZ."""
    resolved = normalize_format(fmt, path)
    src = Path(path)
    if resolved == "json":
        env = load_json(src, verify_checksum=verify_checksum)
        return trajectory_from_dict(env["payload"], read_only=read_only)
    if resolved == "npz":
        _, arrays, meta = _read_npz(src, verify_checksum=verify_checksum)
    else:
        _, arrays, meta = _read_hdf5(src, verify_checksum=verify_checksum)
    return _trajectory_from_arrays(arrays, meta, read_only=read_only)


# ---------------------------------------------------------------------------
# Forecast (always read-only on load for scientific integrity)
# ---------------------------------------------------------------------------


def _forecast_arrays(fc: Forecast) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    arrays: dict[str, np.ndarray] = {
        "timestamps": np.asarray(fc.timestamps, dtype=np.float64),
        "predicted_states": np.asarray(fc.predicted_states, dtype=np.float64),
        "predicted_xy1": np.asarray(fc.predicted_xy1, dtype=np.float64),
        "predicted_xy2": np.asarray(fc.predicted_xy2, dtype=np.float64),
    }
    if fc.origin_covariance is not None:
        arrays["origin_covariance"] = np.asarray(fc.origin_covariance, dtype=np.float64)
    if fc.uncertainty_xy2 is not None:
        arrays["uncertainty_xy2"] = np.asarray(fc.uncertainty_xy2, dtype=np.float64)
    meta = {
        "forecast_id": fc.forecast_id,
        "origin_time": float(fc.origin_time),
        "origin_state": fc.origin_state.to_dict(),
        "params": fc.params.to_dict(),
        "solver_config": fc.solver_config.to_dict(),
        "horizon_seconds": float(fc.horizon_seconds),
        "created_wall_time": float(fc.created_wall_time),
        "is_retrospective": bool(fc.is_retrospective),
        "label": fc.label,
        "has_origin_covariance": fc.origin_covariance is not None,
        "has_uncertainty_xy2": fc.uncertainty_xy2 is not None,
        "metadata": dict(fc.metadata),
    }
    return arrays, meta


def _forecast_from_arrays(arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> Forecast:
    return Forecast(
        forecast_id=str(meta["forecast_id"]),
        origin_time=float(meta["origin_time"]),
        origin_state=PhysicalState.from_dict(meta["origin_state"]),
        origin_covariance=arrays.get("origin_covariance")
        if meta.get("has_origin_covariance")
        else None,
        params=PendulumParameters.from_dict(meta["params"]),
        solver_config=SolverConfig.from_dict(meta["solver_config"]),
        timestamps=arrays["timestamps"],
        predicted_states=arrays["predicted_states"],
        predicted_xy1=arrays["predicted_xy1"],
        predicted_xy2=arrays["predicted_xy2"],
        uncertainty_xy2=arrays.get("uncertainty_xy2") if meta.get("has_uncertainty_xy2") else None,
        horizon_seconds=float(meta["horizon_seconds"]),
        created_wall_time=float(meta["created_wall_time"]),
        is_retrospective=bool(meta.get("is_retrospective", False)),
        label=str(meta.get("label", "open_loop_physics")),
        metadata=dict(meta.get("metadata", {})),
    )


def save_forecast(
    forecast: Forecast,
    path: str | Path,
    fmt: str | None = None,
    *,
    random_seed: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save an immutable `Forecast` to JSON, HDF5, or NPZ."""
    resolved = normalize_format(fmt, path)
    dest = Path(path)
    if resolved == "json":
        return save_json(
            forecast.to_dict(),
            dest,
            artifact_type="forecast",
            random_seed=random_seed,
            metadata=metadata,
        )
    header = _make_header("forecast", random_seed=random_seed, metadata=metadata)
    arrays, meta = _forecast_arrays(forecast)
    if resolved == "npz":
        return _write_npz(dest, header, arrays, meta)
    return _write_hdf5(dest, header, arrays, meta)


def load_forecast(
    path: str | Path,
    fmt: str | None = None,
    *,
    verify_checksum: bool = True,
) -> Forecast:
    """Load an immutable `Forecast` (numpy arrays enforced read-only)."""
    resolved = normalize_format(fmt, path)
    src = Path(path)
    if resolved == "json":
        env = load_json(src, verify_checksum=verify_checksum)
        return Forecast.from_dict(env["payload"])
    if resolved == "npz":
        _, arrays, meta = _read_npz(src, verify_checksum=verify_checksum)
    else:
        _, arrays, meta = _read_hdf5(src, verify_checksum=verify_checksum)
    return _forecast_from_arrays(arrays, meta)


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------


def save_observations(
    observations: list[FrameObservation],
    path: str | Path,
    fmt: str | None = None,
    *,
    random_seed: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save frame observations (preserving exact SampleStatus and NaN coords)."""
    resolved = normalize_format(fmt, path)
    dest = Path(path)
    serialized = [obs.to_dict() for obs in observations]
    if resolved == "json":
        return save_json(
            serialized,
            dest,
            artifact_type="observations",
            random_seed=random_seed,
            metadata=metadata,
        )
    header = _make_header("observations", random_seed=random_seed, metadata=metadata)
    timestamps = np.array([obs.timestamp for obs in observations], dtype=np.float64)
    frame_indices = np.array([obs.frame_index for obs in observations], dtype=np.int64)
    quality = np.array([obs.quality_score for obs in observations], dtype=np.float64)
    arrays = {
        "frame_indices": frame_indices,
        "timestamps": timestamps,
        "quality_scores": quality,
    }
    meta = {"observations": serialized, "count": len(serialized)}
    if resolved == "npz":
        return _write_npz(dest, header, arrays, meta)
    return _write_hdf5(dest, header, arrays, meta)


def load_observations(
    path: str | Path,
    fmt: str | None = None,
    *,
    verify_checksum: bool = True,
) -> list[FrameObservation]:
    """Load a list of `FrameObservation` records from JSON, HDF5, or NPZ."""
    resolved = normalize_format(fmt, path)
    src = Path(path)
    if resolved == "json":
        env = load_json(src, verify_checksum=verify_checksum)
        return [FrameObservation.from_dict(item) for item in env["payload"]]
    if resolved == "npz":
        _, _, meta = _read_npz(src, verify_checksum=verify_checksum)
    else:
        _, _, meta = _read_hdf5(src, verify_checksum=verify_checksum)
    return [FrameObservation.from_dict(item) for item in meta["observations"]]


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def save_calibration(
    calibration: CalibrationData,
    path: str | Path,
    fmt: str | None = None,
    *,
    random_seed: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save `CalibrationData` to JSON, HDF5, or NPZ."""
    resolved = normalize_format(fmt, path)
    dest = Path(path)
    if resolved == "json":
        return save_json(
            calibration.to_dict(),
            dest,
            artifact_type="calibration",
            random_seed=random_seed,
            metadata=metadata,
        )
    header = _make_header("calibration", random_seed=random_seed, metadata=metadata)
    arrays: dict[str, np.ndarray] = {}
    if calibration.homography is not None:
        arrays["homography"] = np.asarray(calibration.homography, dtype=np.float64)
    if calibration.camera_matrix is not None:
        arrays["camera_matrix"] = np.asarray(calibration.camera_matrix, dtype=np.float64)
    if calibration.dist_coeffs is not None:
        arrays["dist_coeffs"] = np.asarray(calibration.dist_coeffs, dtype=np.float64)
    meta = {"calibration": calibration.to_dict()}
    if resolved == "npz":
        return _write_npz(dest, header, arrays, meta)
    return _write_hdf5(dest, header, arrays, meta)


def load_calibration(
    path: str | Path,
    fmt: str | None = None,
    *,
    verify_checksum: bool = True,
) -> CalibrationData:
    """Load `CalibrationData` from JSON, HDF5, or NPZ."""
    resolved = normalize_format(fmt, path)
    src = Path(path)
    if resolved == "json":
        env = load_json(src, verify_checksum=verify_checksum)
        return CalibrationData.from_dict(env["payload"])
    if resolved == "npz":
        _, arrays, meta = _read_npz(src, verify_checksum=verify_checksum)
    else:
        _, arrays, meta = _read_hdf5(src, verify_checksum=verify_checksum)
    cal_dict = dict(meta["calibration"])
    for key in ("homography", "camera_matrix", "dist_coeffs"):
        if key in arrays:
            cal_dict[key] = arrays[key]
    return CalibrationData.from_dict(cal_dict)


# ---------------------------------------------------------------------------
# EnergyReport & LyapunovResult
# ---------------------------------------------------------------------------


def save_energy_report(
    report: EnergyReport,
    path: str | Path,
    fmt: str | None = None,
    *,
    random_seed: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save `EnergyReport` to JSON, HDF5, or NPZ."""
    resolved = normalize_format(fmt, path)
    dest = Path(path)
    if resolved == "json":
        return save_json(
            energy_report_to_dict(report),
            dest,
            artifact_type="energy_report",
            random_seed=random_seed,
            metadata=metadata,
        )
    header = _make_header("energy_report", random_seed=random_seed, metadata=metadata)
    arrays: dict[str, np.ndarray] = {
        "timestamps": np.asarray(report.timestamps, dtype=np.float64),
        "kinetic_trans": np.asarray(report.kinetic_trans, dtype=np.float64),
        "kinetic_rot": np.asarray(report.kinetic_rot, dtype=np.float64),
        "kinetic_total": np.asarray(report.kinetic_total, dtype=np.float64),
        "potential": np.asarray(report.potential, dtype=np.float64),
        "total": np.asarray(report.total, dtype=np.float64),
    }
    if report.expected_dissipation is not None:
        arrays["expected_dissipation"] = np.asarray(report.expected_dissipation, dtype=np.float64)
    if report.residual_discrepancy is not None:
        arrays["residual_discrepancy"] = np.asarray(report.residual_discrepancy, dtype=np.float64)
    meta = {
        "initial_energy": float(report.initial_energy),
        "max_drift": float(report.max_drift),
        "relative_drift": float(report.relative_drift),
        "reference_scale": float(report.reference_scale),
        "has_expected_dissipation": report.expected_dissipation is not None,
        "has_residual_discrepancy": report.residual_discrepancy is not None,
    }
    if resolved == "npz":
        return _write_npz(dest, header, arrays, meta)
    return _write_hdf5(dest, header, arrays, meta)


def load_energy_report(
    path: str | Path,
    fmt: str | None = None,
    *,
    read_only: bool = False,
    verify_checksum: bool = True,
) -> EnergyReport:
    """Load `EnergyReport` from JSON, HDF5, or NPZ."""
    resolved = normalize_format(fmt, path)
    src = Path(path)
    if resolved == "json":
        env = load_json(src, verify_checksum=verify_checksum)
        return energy_report_from_dict(env["payload"], read_only=read_only)
    if resolved == "npz":
        _, arrays, meta = _read_npz(src, verify_checksum=verify_checksum)
    else:
        _, arrays, meta = _read_hdf5(src, verify_checksum=verify_checksum)
    return EnergyReport(
        timestamps=_maybe_readonly(arrays["timestamps"], read_only),
        kinetic_trans=_maybe_readonly(arrays["kinetic_trans"], read_only),
        kinetic_rot=_maybe_readonly(arrays["kinetic_rot"], read_only),
        kinetic_total=_maybe_readonly(arrays["kinetic_total"], read_only),
        potential=_maybe_readonly(arrays["potential"], read_only),
        total=_maybe_readonly(arrays["total"], read_only),
        initial_energy=float(meta["initial_energy"]),
        max_drift=float(meta["max_drift"]),
        relative_drift=float(meta["relative_drift"]),
        expected_dissipation=_maybe_readonly(arrays["expected_dissipation"], read_only)
        if meta.get("has_expected_dissipation") and "expected_dissipation" in arrays
        else None,
        residual_discrepancy=_maybe_readonly(arrays["residual_discrepancy"], read_only)
        if meta.get("has_residual_discrepancy") and "residual_discrepancy" in arrays
        else None,
        reference_scale=float(meta.get("reference_scale", 1.0)),
    )


def save_lyapunov_result(
    result: LyapunovResult,
    path: str | Path,
    fmt: str | None = None,
    *,
    random_seed: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save `LyapunovResult` to JSON, HDF5, or NPZ."""
    resolved = normalize_format(fmt, path)
    dest = Path(path)
    if resolved == "json":
        return save_json(
            lyapunov_result_to_dict(result),
            dest,
            artifact_type="lyapunov_result",
            random_seed=random_seed,
            metadata=metadata,
        )
    header = _make_header("lyapunov_result", random_seed=random_seed, metadata=metadata)
    arrays: dict[str, np.ndarray] = {}
    if result.time_series_t is not None:
        arrays["time_series_t"] = np.asarray(result.time_series_t, dtype=np.float64)
    if result.time_series_lambda is not None:
        arrays["time_series_lambda"] = np.asarray(result.time_series_lambda, dtype=np.float64)
    meta = {
        "result": result.to_dict(),
        "has_time_series_t": result.time_series_t is not None,
        "has_time_series_lambda": result.time_series_lambda is not None,
    }
    if resolved == "npz":
        return _write_npz(dest, header, arrays, meta)
    return _write_hdf5(dest, header, arrays, meta)


def load_lyapunov_result(
    path: str | Path,
    fmt: str | None = None,
    *,
    read_only: bool = False,
    verify_checksum: bool = True,
) -> LyapunovResult:
    """Load `LyapunovResult` from JSON, HDF5, or NPZ."""
    resolved = normalize_format(fmt, path)
    src = Path(path)
    if resolved == "json":
        env = load_json(src, verify_checksum=verify_checksum)
        return lyapunov_result_from_dict(env["payload"], read_only=read_only)
    if resolved == "npz":
        _, arrays, meta = _read_npz(src, verify_checksum=verify_checksum)
    else:
        _, arrays, meta = _read_hdf5(src, verify_checksum=verify_checksum)
    res_dict = dict(meta["result"])
    if meta.get("has_time_series_t") and "time_series_t" in arrays:
        res_dict["time_series_t"] = arrays["time_series_t"]
    if meta.get("has_time_series_lambda") and "time_series_lambda" in arrays:
        res_dict["time_series_lambda"] = arrays["time_series_lambda"]
    return lyapunov_result_from_dict(res_dict, read_only=read_only)


# ---------------------------------------------------------------------------
# Generic archive helpers for arbitrary dict + arrays
# ---------------------------------------------------------------------------


def save_archive(
    path: str | Path,
    *,
    arrays: dict[str, np.ndarray] | None = None,
    metadata: dict[str, Any] | None = None,
    artifact_type: str = "archive",
    random_seed: int | None = None,
    fmt: str | None = None,
) -> Path:
    """Save arbitrary named numpy arrays + metadata dict to JSON, HDF5, or NPZ."""
    resolved = normalize_format(fmt, path)
    dest = Path(path)
    arr_map = dict(arrays) if arrays else {}
    meta_map = dict(metadata) if metadata else {}
    if resolved == "json":
        payload = {
            "arrays": {k: np.asarray(v).tolist() for k, v in arr_map.items()},
            "metadata": meta_map,
        }
        return save_json(
            payload,
            dest,
            artifact_type=artifact_type,
            random_seed=random_seed,
            metadata=None,
        )
    header = _make_header(artifact_type, random_seed=random_seed)
    if resolved == "npz":
        return _write_npz(dest, header, arr_map, meta_map)
    return _write_hdf5(dest, header, arr_map, meta_map)


def load_archive(
    path: str | Path,
    *,
    fmt: str | None = None,
    read_only: bool = False,
    verify_checksum: bool = True,
) -> dict[str, Any]:
    """Load an archive saved with `save_archive`."""
    resolved = normalize_format(fmt, path)
    src = Path(path)
    if resolved == "json":
        env = load_json(src, verify_checksum=verify_checksum)
        payload = env["payload"]
        arrays = {
            k: _maybe_readonly(np.asarray(v), read_only)
            for k, v in payload.get("arrays", {}).items()
        }
        return {
            "header": env.get("header", {}),
            "arrays": arrays,
            "metadata": dict(payload.get("metadata", {})),
        }
    if resolved == "npz":
        header, raw_arrays, meta = _read_npz(src, verify_checksum=verify_checksum)
    else:
        header, raw_arrays, meta = _read_hdf5(src, verify_checksum=verify_checksum)
    arrays = {k: _maybe_readonly(v, read_only) for k, v in raw_arrays.items()}
    return {"header": header, "arrays": arrays, "metadata": meta}

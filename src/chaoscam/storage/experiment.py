"""Reproducible experiment record and directory bundle persistence."""

from __future__ import annotations

import datetime as _dt
import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chaoscam
from chaoscam.contracts.diagnostics import CalibrationData, EnergyReport, LyapunovResult
from chaoscam.contracts.forecast import Forecast, ForecastErrorSummary
from chaoscam.contracts.observation import FrameObservation
from chaoscam.contracts.parameters import PendulumParameters, SolverConfig
from chaoscam.contracts.physical_state import PhysicalState, Trajectory
from chaoscam.core.exceptions import StorageError
from chaoscam.storage.serializer import (
    SCHEMA_VERSION,
    compute_file_sha256,
    energy_report_from_dict,
    energy_report_to_dict,
    forecast_error_from_dict,
    forecast_error_to_dict,
    load_calibration,
    load_energy_report,
    load_forecast,
    load_json,
    load_lyapunov_result,
    load_observations,
    load_trajectory,
    lyapunov_result_from_dict,
    lyapunov_result_to_dict,
    normalize_format,
    save_calibration,
    save_energy_report,
    save_forecast,
    save_json,
    save_lyapunov_result,
    save_observations,
    save_trajectory,
    trajectory_from_dict,
    trajectory_to_dict,
)


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def _format_ext(array_format: str) -> str:
    fmt = normalize_format(array_format, f"dummy.{array_format}")
    return {"json": ".json", "hdf5": ".h5", "npz": ".npz"}[fmt]


@dataclass
class ExperimentRecord:
    """Complete reproducible record of a physical or synthetic ChaosCam experiment.

    All optional artifacts default to ``None`` or empty lists rather than fabricated
    values so reports and exports faithfully reflect what was actually measured or
    computed.
    """

    id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    created_at: str = field(default_factory=_utc_now_iso)
    is_synthetic: bool = False
    video_path: str | None = None
    calibration: CalibrationData | None = None
    params: PendulumParameters | None = None
    solver_config: SolverConfig | None = None
    observations: list[FrameObservation] = field(default_factory=list)
    estimated_states: list[PhysicalState] = field(default_factory=list)
    forecasts: list[Forecast] = field(default_factory=list)
    lyapunov_result: LyapunovResult | None = None
    energy_report: EnergyReport | None = None
    random_seed: int | None = None
    notes: str = ""
    software_version: str = field(default_factory=lambda: chaoscam.__version__)
    title: str = ""
    reference_trajectory: Trajectory | None = None
    forecast_errors: list[ForecastErrorSummary] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary_dict(self) -> dict[str, Any]:
        """Return lightweight metadata dictionary suitable for SQLite indexing."""
        return {
            "id": self.id,
            "title": self.title,
            "created_at": self.created_at,
            "is_synthetic": bool(self.is_synthetic),
            "video_path": self.video_path,
            "random_seed": self.random_seed,
            "notes": self.notes,
            "software_version": self.software_version,
            "params": None if self.params is None else self.params.to_dict(),
            "solver_config": None if self.solver_config is None else self.solver_config.to_dict(),
            "calibration": None if self.calibration is None else self.calibration.to_dict(),
            "lyapunov_status": None if self.lyapunov_result is None else self.lyapunov_result.status,
            "lyapunov_exponent": None
            if self.lyapunov_result is None
            else self.lyapunov_result.exponent,
            "observation_count": len(self.observations),
            "estimated_state_count": len(self.estimated_states),
            "forecast_count": len(self.forecasts),
            "energy_relative_drift": None
            if self.energy_report is None
            else float(self.energy_report.relative_drift),
            "tags": list(self.tags),
            "metadata": dict(self.metadata),
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full experiment record into a nested dictionary."""
        return {
            "id": self.id,
            "title": self.title,
            "created_at": self.created_at,
            "is_synthetic": bool(self.is_synthetic),
            "video_path": self.video_path,
            "calibration": None if self.calibration is None else self.calibration.to_dict(),
            "params": None if self.params is None else self.params.to_dict(),
            "solver_config": None if self.solver_config is None else self.solver_config.to_dict(),
            "observations": [obs.to_dict() for obs in self.observations],
            "estimated_states": [st.to_dict() for st in self.estimated_states],
            "forecasts": [fc.to_dict() for fc in self.forecasts],
            "lyapunov_result": None
            if self.lyapunov_result is None
            else lyapunov_result_to_dict(self.lyapunov_result),
            "energy_report": None
            if self.energy_report is None
            else energy_report_to_dict(self.energy_report),
            "random_seed": self.random_seed,
            "notes": self.notes,
            "software_version": self.software_version,
            "reference_trajectory": None
            if self.reference_trajectory is None
            else trajectory_to_dict(self.reference_trajectory),
            "forecast_errors": [forecast_error_to_dict(err) for err in self.forecast_errors],
            "tags": list(self.tags),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, read_only: bool = False) -> ExperimentRecord:
        """Reconstruct an `ExperimentRecord` from `to_dict()` output."""
        return cls(
            id=str(data["id"]),
            title=str(data.get("title", "")),
            created_at=str(data["created_at"]),
            is_synthetic=bool(data.get("is_synthetic", False)),
            video_path=data.get("video_path"),
            calibration=None
            if data.get("calibration") is None
            else CalibrationData.from_dict(data["calibration"]),
            params=None
            if data.get("params") is None
            else PendulumParameters.from_dict(data["params"]),
            solver_config=None
            if data.get("solver_config") is None
            else SolverConfig.from_dict(data["solver_config"]),
            observations=[FrameObservation.from_dict(o) for o in data.get("observations", [])],
            estimated_states=[PhysicalState.from_dict(s) for s in data.get("estimated_states", [])],
            forecasts=[Forecast.from_dict(f) for f in data.get("forecasts", [])],
            lyapunov_result=None
            if data.get("lyapunov_result") is None
            else lyapunov_result_from_dict(data["lyapunov_result"], read_only=read_only),
            energy_report=None
            if data.get("energy_report") is None
            else energy_report_from_dict(data["energy_report"], read_only=read_only),
            random_seed=None if data.get("random_seed") is None else int(data["random_seed"]),
            notes=str(data.get("notes", "")),
            software_version=str(data.get("software_version", chaoscam.__version__)),
            reference_trajectory=None
            if data.get("reference_trajectory") is None
            else trajectory_from_dict(data["reference_trajectory"], read_only=read_only),
            forecast_errors=[
                forecast_error_from_dict(e, read_only=read_only)
                for e in data.get("forecast_errors", [])
            ],
            tags=[str(t) for t in data.get("tags", [])],
            metadata=dict(data.get("metadata", {})),
        )

    def save_bundle(self, directory: str | Path, *, array_format: str = "npz") -> Path:
        """Persist this experiment as a self-contained, checksummed directory bundle.

        Parameters
        ----------
        directory:
            Target directory path (created if needed).
        array_format:
            Storage format for dense array artifacts: ``"npz"``, ``"hdf5"`` (or ``"h5"``),
            or ``"json"``.
        """
        root = Path(directory)
        ext = _format_ext(array_format)
        fmt = normalize_format(array_format, f"x{ext}")
        root.mkdir(parents=True, exist_ok=True)

        files: dict[str, str] = {}
        checksums: dict[str, str] = {}

        def _record_file(key: str, path: Path) -> None:
            rel = path.relative_to(root).as_posix()
            files[key] = rel
            checksums[rel] = compute_file_sha256(path)

        if self.calibration is not None:
            _record_file(
                "calibration",
                save_calibration(
                    self.calibration,
                    root / "calibration.json",
                    fmt="json",
                    random_seed=self.random_seed,
                ),
            )

        if self.params is not None:
            _record_file(
                "params",
                save_json(
                    self.params.to_dict(),
                    root / "params.json",
                    artifact_type="parameters",
                    random_seed=self.random_seed,
                ),
            )

        if self.solver_config is not None:
            _record_file(
                "solver_config",
                save_json(
                    self.solver_config.to_dict(),
                    root / "solver_config.json",
                    artifact_type="solver_config",
                    random_seed=self.random_seed,
                ),
            )

        if self.observations:
            _record_file(
                "observations",
                save_observations(
                    self.observations,
                    root / "observations.json",
                    fmt="json",
                    random_seed=self.random_seed,
                ),
            )

        if self.estimated_states:
            _record_file(
                "estimated_states",
                save_json(
                    [s.to_dict() for s in self.estimated_states],
                    root / "estimated_states.json",
                    artifact_type="estimated_states",
                    random_seed=self.random_seed,
                ),
            )

        forecast_files: list[str] = []
        if self.forecasts:
            fc_dir = root / "forecasts"
            fc_dir.mkdir(exist_ok=True)
            for idx, fc in enumerate(self.forecasts):
                safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in fc.forecast_id)
                fc_path = fc_dir / f"{idx:03d}_{safe_id}{ext}"
                save_forecast(fc, fc_path, fmt=fmt, random_seed=self.random_seed)
                rel = fc_path.relative_to(root).as_posix()
                forecast_files.append(rel)
                checksums[rel] = compute_file_sha256(fc_path)

        if self.lyapunov_result is not None:
            _record_file(
                "lyapunov_result",
                save_lyapunov_result(
                    self.lyapunov_result,
                    root / f"lyapunov_result{ext}",
                    fmt=fmt,
                    random_seed=self.random_seed,
                ),
            )

        if self.energy_report is not None:
            _record_file(
                "energy_report",
                save_energy_report(
                    self.energy_report,
                    root / f"energy_report{ext}",
                    fmt=fmt,
                    random_seed=self.random_seed,
                ),
            )

        if self.reference_trajectory is not None:
            _record_file(
                "reference_trajectory",
                save_trajectory(
                    self.reference_trajectory,
                    root / f"reference_trajectory{ext}",
                    fmt=fmt,
                    random_seed=self.random_seed,
                ),
            )

        if self.forecast_errors:
            _record_file(
                "forecast_errors",
                save_json(
                    [err.to_dict() if hasattr(err, "to_dict") else forecast_error_to_dict(err) for err in self.forecast_errors],
                    root / "forecast_errors.json",
                    artifact_type="forecast_errors",
                    random_seed=self.random_seed,
                ),
            )

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "id": self.id,
            "title": self.title,
            "created_at": self.created_at,
            "is_synthetic": bool(self.is_synthetic),
            "video_path": self.video_path,
            "random_seed": self.random_seed,
            "notes": self.notes,
            "software_version": self.software_version,
            "array_format": fmt,
            "tags": list(self.tags),
            "metadata": dict(self.metadata),
            "files": files,
            "forecast_files": forecast_files,
            "checksums_sha256": checksums,
        }
        save_json(
            manifest,
            root / "manifest.json",
            artifact_type="experiment_manifest",
            random_seed=self.random_seed,
        )
        return root

    @classmethod
    def load_bundle(
        cls,
        directory: str | Path,
        *,
        verify_checksums: bool = True,
        read_only: bool = False,
    ) -> ExperimentRecord:
        """Load an `ExperimentRecord` from a bundle directory created by `save_bundle`."""
        root = Path(directory)
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            raise StorageError(f"Experiment bundle manifest not found: {manifest_path}")

        manifest = load_json(manifest_path, verify_checksum=verify_checksums)["payload"]

        if verify_checksums:
            issues = verify_bundle(root)
            if issues:
                raise StorageError(f"Experiment bundle integrity check failed for {root}: {issues}")

        files: dict[str, str] = manifest.get("files", {})
        fmt = manifest.get("array_format", "npz")

        calibration = (
            load_calibration(root / files["calibration"], fmt="json", verify_checksum=verify_checksums)
            if "calibration" in files
            else None
        )
        params = (
            PendulumParameters.from_dict(
                load_json(root / files["params"], verify_checksum=verify_checksums)["payload"]
            )
            if "params" in files
            else None
        )
        solver_config = (
            SolverConfig.from_dict(
                load_json(root / files["solver_config"], verify_checksum=verify_checksums)["payload"]
            )
            if "solver_config" in files
            else None
        )
        observations = (
            load_observations(root / files["observations"], fmt="json", verify_checksum=verify_checksums)
            if "observations" in files
            else []
        )
        estimated_states = (
            [
                PhysicalState.from_dict(s)
                for s in load_json(root / files["estimated_states"], verify_checksum=verify_checksums)[
                    "payload"
                ]
            ]
            if "estimated_states" in files
            else []
        )
        forecasts = [
            load_forecast(root / rel, fmt=fmt, verify_checksum=verify_checksums)
            for rel in manifest.get("forecast_files", [])
        ]
        lyapunov_result = (
            load_lyapunov_result(
                root / files["lyapunov_result"],
                fmt=fmt,
                read_only=read_only,
                verify_checksum=verify_checksums,
            )
            if "lyapunov_result" in files
            else None
        )
        energy_report = (
            load_energy_report(
                root / files["energy_report"],
                fmt=fmt,
                read_only=read_only,
                verify_checksum=verify_checksums,
            )
            if "energy_report" in files
            else None
        )
        reference_trajectory = (
            load_trajectory(
                root / files["reference_trajectory"],
                fmt=fmt,
                read_only=read_only,
                verify_checksum=verify_checksums,
            )
            if "reference_trajectory" in files
            else None
        )
        forecast_errors = (
            [
                forecast_error_from_dict(e, read_only=read_only)
                for e in load_json(root / files["forecast_errors"], verify_checksum=verify_checksums)[
                    "payload"
                ]
            ]
            if "forecast_errors" in files
            else []
        )

        return cls(
            id=str(manifest["id"]),
            title=str(manifest.get("title", "")),
            created_at=str(manifest["created_at"]),
            is_synthetic=bool(manifest.get("is_synthetic", False)),
            video_path=manifest.get("video_path"),
            calibration=calibration,
            params=params,
            solver_config=solver_config,
            observations=observations,
            estimated_states=estimated_states,
            forecasts=forecasts,
            lyapunov_result=lyapunov_result,
            energy_report=energy_report,
            random_seed=None if manifest.get("random_seed") is None else int(manifest["random_seed"]),
            notes=str(manifest.get("notes", "")),
            software_version=str(manifest.get("software_version", chaoscam.__version__)),
            reference_trajectory=reference_trajectory,
            forecast_errors=forecast_errors,
            tags=[str(t) for t in manifest.get("tags", [])],
            metadata=dict(manifest.get("metadata", {})),
        )


def verify_bundle(directory: str | Path) -> list[str]:
    """Verify SHA-256 checksums for all files listed in an experiment bundle manifest.

    Returns a list of human-readable integrity issue strings (empty list means valid).
    """
    root = Path(directory)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return [f"Missing manifest: {manifest_path}"]
    try:
        manifest = load_json(manifest_path, verify_checksum=True)["payload"]
    except (StorageError, json.JSONDecodeError) as exc:
        return [f"Corrupt manifest: {exc}"]

    issues: list[str] = []
    checksums: dict[str, str] = manifest.get("checksums_sha256", {})
    for rel, expected in checksums.items():
        fp = root / rel
        if not fp.is_file():
            issues.append(f"Missing bundle file: {rel}")
            continue
        actual = compute_file_sha256(fp)
        if actual != expected:
            issues.append(f"Checksum mismatch for {rel}: expected {expected}, got {actual}")
    return issues

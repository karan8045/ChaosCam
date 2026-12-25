"""Experiment catalog orchestration, preset generation, and run registry."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from chaoscam.contracts.parameters import PendulumParameters
from chaoscam.experiments.guided_experiments import (
    EXPERIMENTS,
    ExperimentSpec,
    get_experiment,
    list_experiments,
)


@dataclass
class ExperimentRun:
    """Tracked record for a single execution of a guided experiment."""

    run_id: str
    experiment_id: str
    label: str
    created_utc: str
    params: PendulumParameters
    state0: tuple[float, float, float, float]
    duration_s: float
    status: str = "created"  # "created", "running", "completed", "failed"
    calibration_path: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "experiment_id": self.experiment_id,
            "label": self.label,
            "created_utc": self.created_utc,
            "params": self.params.to_dict(),
            "state0": [float(v) for v in self.state0],
            "duration_s": float(self.duration_s),
            "status": self.status,
            "calibration_path": self.calibration_path,
            "metrics": self.metrics,
            "artifacts": list(self.artifacts),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentRun:
        s0 = data["state0"]
        return cls(
            run_id=str(data["run_id"]),
            experiment_id=str(data["experiment_id"]),
            label=str(data["label"]),
            created_utc=str(data["created_utc"]),
            params=PendulumParameters.from_dict(data["params"]),
            state0=(float(s0[0]), float(s0[1]), float(s0[2]), float(s0[3])),
            duration_s=float(data["duration_s"]),
            status=str(data.get("status", "created")),
            calibration_path=data.get("calibration_path"),
            metrics=dict(data.get("metrics", {})),
            artifacts=list(data.get("artifacts", [])),
            notes=str(data.get("notes", "")),
        )


class ExperimentManager:
    """Manages guided experiment definitions (A–J), presets, and recorded runs."""

    def __init__(self, registry_path: str | Path | None = None) -> None:
        self._runs: dict[str, ExperimentRun] = {}
        self.registry_path = None if registry_path is None else Path(registry_path)
        if self.registry_path is not None and self.registry_path.exists():
            self.load_registry(self.registry_path)

    @staticmethod
    def list_experiments() -> list[ExperimentSpec]:
        return list_experiments()

    @staticmethod
    def get_experiment(exp_id: str) -> ExperimentSpec:
        return get_experiment(exp_id)

    @staticmethod
    def filter_by_category(category: str) -> list[ExperimentSpec]:
        cat = category.strip().lower()
        return [spec for spec in list_experiments() if spec.category.lower() == cat]

    @staticmethod
    def create_preset_config(
        exp_id: str,
        *,
        param_overrides: dict[str, Any] | None = None,
        state0_override: tuple[float, float, float, float] | None = None,
        duration_override_s: float | None = None,
    ) -> dict[str, Any]:
        """Return a ready-to-run configuration dict derived from an experiment spec."""
        spec = get_experiment(exp_id)
        p_dict = spec.recommended_params.to_dict()
        if param_overrides:
            p_dict.update(param_overrides)
        params = PendulumParameters.from_dict(p_dict)
        return {
            "experiment_id": spec.id,
            "code": spec.code,
            "title": spec.title,
            "params": params,
            "state0": state0_override if state0_override is not None else spec.recommended_state0,
            "duration_s": float(
                duration_override_s if duration_override_s is not None else spec.recommended_duration_s
            ),
            "fps": spec.recommended_fps,
            "key_metrics": list(spec.key_metrics),
        }

    def register_run(
        self,
        exp_id: str,
        *,
        label: str | None = None,
        params: PendulumParameters | None = None,
        state0: tuple[float, float, float, float] | None = None,
        duration_s: float | None = None,
        calibration_path: str | Path | None = None,
        notes: str = "",
    ) -> ExperimentRun:
        """Create and store a new experiment run record."""
        spec = get_experiment(exp_id)
        run_id = f"{spec.id}_{uuid.uuid4().hex[:8]}"
        run = ExperimentRun(
            run_id=run_id,
            experiment_id=spec.id,
            label=label or f"{spec.title} ({run_id})",
            created_utc=datetime.now(timezone.utc).isoformat(),
            params=params if params is not None else spec.recommended_params,
            state0=state0 if state0 is not None else spec.recommended_state0,
            duration_s=float(duration_s if duration_s is not None else spec.recommended_duration_s),
            calibration_path=None if calibration_path is None else str(calibration_path),
            notes=notes,
        )
        self._runs[run_id] = run
        return run

    def update_run_metrics(
        self,
        run_id: str,
        metrics: dict[str, Any],
        *,
        status: str = "completed",
        artifacts: list[str] | None = None,
        notes: str | None = None,
    ) -> ExperimentRun:
        if run_id not in self._runs:
            raise KeyError(f"Unknown run_id: {run_id}")
        run = self._runs[run_id]
        run.metrics.update(metrics)
        run.status = status
        if artifacts:
            run.artifacts.extend(artifacts)
        if notes is not None:
            run.notes = notes
        return run

    def get_run(self, run_id: str) -> ExperimentRun:
        if run_id not in self._runs:
            raise KeyError(f"Unknown run_id: {run_id}")
        return self._runs[run_id]

    def list_runs(self, experiment_id: str | None = None) -> list[ExperimentRun]:
        runs = list(self._runs.values())
        if experiment_id is not None:
            key = experiment_id.strip().upper()
            runs = [r for r in runs if r.experiment_id == key]
        return runs

    @staticmethod
    def export_experiment_card(exp_id: str) -> dict[str, Any]:
        """Serialize full scientific metadata for UI cards or reports."""
        spec = get_experiment(exp_id)
        return {
            "id": spec.id,
            "code": spec.code,
            "title": spec.title,
            "subtitle": spec.subtitle,
            "category": spec.category,
            "objective": spec.objective,
            "required_materials": list(spec.required_materials),
            "setup_instructions": list(spec.setup_instructions),
            "theory_summary": spec.theory_summary,
            "equations": list(spec.equations),
            "procedure_steps": list(spec.procedure_steps),
            "expected_behavior": spec.expected_behavior,
            "error_sources": list(spec.error_sources),
            "limitations": list(spec.limitations),
            "recommended_params": spec.recommended_params.to_dict(),
            "recommended_state0": list(spec.recommended_state0),
            "recommended_duration_s": spec.recommended_duration_s,
            "recommended_fps": spec.recommended_fps,
            "key_metrics": list(spec.key_metrics),
            "supports_simulation_only": spec.supports_simulation_only,
            "supports_physical_video": spec.supports_physical_video,
        }

    def save_registry(self, path: str | Path | None = None) -> Path:
        out_path = Path(path) if path is not None else self.registry_path
        if out_path is None:
            raise ValueError("No registry path specified.")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "1.0",
            "experiment_ids": sorted(EXPERIMENTS.keys()),
            "runs": [r.to_dict() for r in self._runs.values()],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    def load_registry(self, path: str | Path | None = None) -> list[ExperimentRun]:
        in_path = Path(path) if path is not None else self.registry_path
        if in_path is None or not in_path.exists():
            return []
        payload = json.loads(in_path.read_text(encoding="utf-8"))
        self._runs = {}
        for item in payload.get("runs", []):
            run = ExperimentRun.from_dict(item)
            self._runs[run.run_id] = run
        return list(self._runs.values())

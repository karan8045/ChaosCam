"""Immutable open-loop forecast and error analysis contracts."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from chaoscam.contracts.parameters import PendulumParameters, SolverConfig
from chaoscam.contracts.physical_state import PhysicalState


@dataclass
class Forecast:
    """Immutable open-loop forecast generated strictly from information at origin_time.

    All numpy arrays are marked read-only upon construction to prevent accidental
    mutation or post-hoc contamination from future observations.
    """

    origin_time: float
    origin_state: PhysicalState
    params: PendulumParameters
    solver_config: SolverConfig
    timestamps: np.ndarray  # (N,)
    predicted_states: np.ndarray  # (N, 4)
    predicted_xy1: np.ndarray  # (N, 2) meters
    predicted_xy2: np.ndarray  # (N, 2) meters
    horizon_seconds: float
    forecast_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    origin_covariance: np.ndarray | None = None
    uncertainty_xy2: np.ndarray | None = None  # (N,) 1-sigma radial std in meters
    created_wall_time: float = field(default_factory=time.time)
    is_retrospective: bool = False
    label: str = "open_loop_physics"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.timestamps = np.array(self.timestamps, dtype=np.float64, copy=True)
        self.predicted_states = np.array(self.predicted_states, dtype=np.float64, copy=True)
        self.predicted_xy1 = np.array(self.predicted_xy1, dtype=np.float64, copy=True)
        self.predicted_xy2 = np.array(self.predicted_xy2, dtype=np.float64, copy=True)
        self.timestamps.setflags(write=False)
        self.predicted_states.setflags(write=False)
        self.predicted_xy1.setflags(write=False)
        self.predicted_xy2.setflags(write=False)
        if self.origin_covariance is not None:
            cov = np.array(self.origin_covariance, dtype=np.float64, copy=True)
            cov.setflags(write=False)
            self.origin_covariance = cov
        if self.uncertainty_xy2 is not None:
            unc = np.array(self.uncertainty_xy2, dtype=np.float64, copy=True)
            unc.setflags(write=False)
            self.uncertainty_xy2 = unc

    def to_dict(self) -> dict[str, Any]:
        return {
            "forecast_id": self.forecast_id,
            "origin_time": float(self.origin_time),
            "origin_state": self.origin_state.to_dict(),
            "origin_covariance": None
            if self.origin_covariance is None
            else self.origin_covariance.tolist(),
            "params": self.params.to_dict(),
            "solver_config": self.solver_config.to_dict(),
            "timestamps": self.timestamps.tolist(),
            "predicted_states": self.predicted_states.tolist(),
            "predicted_xy1": self.predicted_xy1.tolist(),
            "predicted_xy2": self.predicted_xy2.tolist(),
            "uncertainty_xy2": None if self.uncertainty_xy2 is None else self.uncertainty_xy2.tolist(),
            "horizon_seconds": float(self.horizon_seconds),
            "created_wall_time": float(self.created_wall_time),
            "is_retrospective": self.is_retrospective,
            "label": self.label,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Forecast:
        return cls(
            forecast_id=str(data["forecast_id"]),
            origin_time=float(data["origin_time"]),
            origin_state=PhysicalState.from_dict(data["origin_state"]),
            origin_covariance=None
            if data.get("origin_covariance") is None
            else np.asarray(data["origin_covariance"], dtype=np.float64),
            params=PendulumParameters.from_dict(data["params"]),
            solver_config=SolverConfig.from_dict(data["solver_config"]),
            timestamps=np.asarray(data["timestamps"], dtype=np.float64),
            predicted_states=np.asarray(data["predicted_states"], dtype=np.float64),
            predicted_xy1=np.asarray(data["predicted_xy1"], dtype=np.float64),
            predicted_xy2=np.asarray(data["predicted_xy2"], dtype=np.float64),
            uncertainty_xy2=None
            if data.get("uncertainty_xy2") is None
            else np.asarray(data["uncertainty_xy2"], dtype=np.float64),
            horizon_seconds=float(data["horizon_seconds"]),
            created_wall_time=float(data.get("created_wall_time", time.time())),
            is_retrospective=bool(data.get("is_retrospective", False)),
            label=str(data.get("label", "open_loop_physics")),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class ForecastErrorSummary:
    """Comparison of an immutable forecast against subsequent observations."""

    forecast_id: str
    horizon_s: float
    mae_m: float
    rmse_m: float
    max_error_m: float
    angular_rmse_rad: float
    observed_horizon_s: float | None
    tolerance_m: float
    timestamps: np.ndarray
    error_series_m: np.ndarray
    is_reliable: bool
    metadata: dict[str, Any] = field(default_factory=dict)

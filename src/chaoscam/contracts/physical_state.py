"""Physical state and trajectory contracts."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from chaoscam.contracts.observation import SampleStatus
from chaoscam.contracts.parameters import PendulumParameters


def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) in radians into (-pi, pi]."""
    return np.arctan2(np.sin(angle), np.cos(angle))


@dataclass
class PhysicalState:
    """Dynamical state [theta1, omega1, theta2, omega2] at a timestamp.

    Angles are absolute from downward vertical (-Y), positive toward +X,
    in a physical coordinate system with +Y upward.
    """

    timestamp: float
    theta1: float
    omega1: float
    theta2: float
    omega2: float
    status: SampleStatus = SampleStatus.ESTIMATED
    covariance: np.ndarray | None = None

    def as_array(self) -> np.ndarray:
        return np.array([self.theta1, self.omega1, self.theta2, self.omega2], dtype=np.float64)

    @classmethod
    def from_array(
        cls,
        timestamp: float,
        arr: np.ndarray,
        status: SampleStatus = SampleStatus.ESTIMATED,
        covariance: np.ndarray | None = None,
    ) -> PhysicalState:
        a = np.asarray(arr, dtype=np.float64).reshape(4)
        return cls(
            timestamp=float(timestamp),
            theta1=float(a[0]),
            omega1=float(a[1]),
            theta2=float(a[2]),
            omega2=float(a[3]),
            status=status,
            covariance=None if covariance is None else np.array(covariance, dtype=np.float64, copy=True),
        )

    def wrapped(self) -> PhysicalState:
        return PhysicalState(
            timestamp=self.timestamp,
            theta1=float(wrap_angle(self.theta1)),
            omega1=self.omega1,
            theta2=float(wrap_angle(self.theta2)),
            omega2=self.omega2,
            status=self.status,
            covariance=None if self.covariance is None else self.covariance.copy(),
        )

    def cartesian(self, params: PendulumParameters) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return ((x1, y1), (x2, y2)) in meters with pivot at (0, 0), +Y upward."""
        x1 = params.L1 * math.sin(self.theta1)
        y1 = -params.L1 * math.cos(self.theta1)
        x2 = x1 + params.L2 * math.sin(self.theta2)
        y2 = y1 - params.L2 * math.cos(self.theta2)
        return (x1, y1), (x2, y2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": float(self.timestamp),
            "theta1": float(self.theta1),
            "omega1": float(self.omega1),
            "theta2": float(self.theta2),
            "omega2": float(self.omega2),
            "status": self.status.value,
            "covariance": None if self.covariance is None else self.covariance.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PhysicalState:
        cov = data.get("covariance")
        return cls(
            timestamp=float(data["timestamp"]),
            theta1=float(data["theta1"]),
            omega1=float(data["omega1"]),
            theta2=float(data["theta2"]),
            omega2=float(data["omega2"]),
            status=SampleStatus(data.get("status", SampleStatus.ESTIMATED.value)),
            covariance=None if cov is None else np.asarray(cov, dtype=np.float64),
        )


@dataclass
class Trajectory:
    """Time-indexed sequence of double-pendulum states."""

    timestamps: np.ndarray  # (N,)
    states: np.ndarray  # (N, 4): [theta1, omega1, theta2, omega2]
    params: PendulumParameters
    solver: str = "DOP853"
    is_synthetic: bool = False
    label: str = ""
    energies: np.ndarray | None = None  # optional (N,) total energy (J)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.timestamps = np.asarray(self.timestamps, dtype=np.float64)
        self.states = np.asarray(self.states, dtype=np.float64)
        if self.states.ndim != 2 or self.states.shape[1] != 4:
            raise ValueError(f"Trajectory states must have shape (N, 4), got {self.states.shape}")
        if self.timestamps.shape[0] != self.states.shape[0]:
            raise ValueError("timestamps and states length mismatch")

    def __len__(self) -> int:
        return int(self.timestamps.shape[0])

    @property
    def theta1(self) -> np.ndarray:
        return self.states[:, 0]

    @property
    def omega1(self) -> np.ndarray:
        return self.states[:, 1]

    @property
    def theta2(self) -> np.ndarray:
        return self.states[:, 2]

    @property
    def omega2(self) -> np.ndarray:
        return self.states[:, 3]

    def cartesian(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (x1, y1, x2, y2) arrays in meters, +Y upward."""
        x1 = self.params.L1 * np.sin(self.theta1)
        y1 = -self.params.L1 * np.cos(self.theta1)
        x2 = x1 + self.params.L2 * np.sin(self.theta2)
        y2 = y1 - self.params.L2 * np.cos(self.theta2)
        return x1, y1, x2, y2

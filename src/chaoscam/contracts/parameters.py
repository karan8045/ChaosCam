"""Physical model parameters and numerical solver configuration contracts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any


GRAVITY_PRESETS: dict[str, float] = {
    "Earth": 9.80665,
    "Moon": 1.62,
    "Mars": 3.72076,
    "Jupiter": 24.79,
}


class ModelType(str, Enum):
    """Physical model formulation for the double pendulum."""

    POINT_MASS = "point_mass"
    RIGID_BODY = "rigid_body"


class SolverMethod(str, Enum):
    """Supported numerical ODE integration methods."""

    RK4 = "RK4"
    RK45 = "RK45"
    DOP853 = "DOP853"
    IMPLICIT_MIDPOINT = "IMPLICIT_MIDPOINT"


@dataclass(frozen=True)
class PendulumParameters:
    """SI-unit physical parameters for a planar double pendulum.

    For POINT_MASS: r1 = L1, r2 = L2, I1 = 0, I2 = 0.
    For RIGID_BODY: r1, r2 default to uniform-rod centers (L/2) and
    I1, I2 default to uniform-rod inertias (m*L^2/12) when not explicitly given.
    """

    m1: float = 0.1
    m2: float = 0.1
    L1: float = 0.25
    L2: float = 0.25
    g: float = 9.80665
    c1: float = 0.0  # upper pivot viscous damping (N*m*s/rad)
    c2: float = 0.0  # lower relative joint viscous damping (N*m*s/rad)
    coulomb1: float = 0.0  # upper pivot Coulomb friction torque (N*m)
    coulomb2: float = 0.0  # lower relative joint Coulomb friction torque (N*m)
    coulomb_eps: float = 0.05  # tanh regularization scale (rad/s)
    drag_coeff: float = 0.0  # aerodynamic quadratic drag coefficient (kg/m)
    model_type: ModelType = ModelType.POINT_MASS
    r1: float | None = None
    r2: float | None = None
    I1: float | None = None
    I2: float | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        for name in ("m1", "m2", "L1", "L2"):
            val = getattr(self, name)
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"Parameter '{name}' must be finite and positive, got {val}")
        if not math.isfinite(self.g) or self.g < 0.0:
            raise ValueError(f"Parameter 'g' must be finite and non-negative, got {self.g}")
        for name in ("c1", "c2", "coulomb1", "coulomb2", "drag_coeff"):
            val = getattr(self, name)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"Parameter '{name}' must be finite and non-negative, got {val}")
        if not math.isfinite(self.coulomb_eps) or self.coulomb_eps <= 0.0:
            raise ValueError(f"coulomb_eps must be finite and positive, got {self.coulomb_eps}")
        if self.r1 is not None and (not math.isfinite(self.r1) or self.r1 < 0.0):
            raise ValueError(f"r1 must be finite and non-negative, got {self.r1}")
        if self.r2 is not None and (not math.isfinite(self.r2) or self.r2 < 0.0):
            raise ValueError(f"r2 must be finite and non-negative, got {self.r2}")
        if self.I1 is not None and (not math.isfinite(self.I1) or self.I1 < 0.0):
            raise ValueError(f"I1 must be finite and non-negative, got {self.I1}")
        if self.I2 is not None and (not math.isfinite(self.I2) or self.I2 < 0.0):
            raise ValueError(f"I2 must be finite and non-negative, got {self.I2}")

    @property
    def effective_r1(self) -> float:
        if self.model_type == ModelType.POINT_MASS and self.r1 is None:
            return self.L1
        return self.L1 / 2.0 if self.r1 is None else self.r1

    @property
    def effective_r2(self) -> float:
        if self.model_type == ModelType.POINT_MASS and self.r2 is None:
            return self.L2
        return self.L2 / 2.0 if self.r2 is None else self.r2

    @property
    def effective_I1(self) -> float:
        if self.model_type == ModelType.POINT_MASS and self.I1 is None:
            return 0.0
        return (self.m1 * self.L1**2 / 12.0) if self.I1 is None else self.I1

    @property
    def effective_I2(self) -> float:
        if self.model_type == ModelType.POINT_MASS and self.I2 is None:
            return 0.0
        return (self.m2 * self.L2**2 / 12.0) if self.I2 is None else self.I2

    @property
    def is_conservative(self) -> bool:
        return (
            self.c1 == 0.0
            and self.c2 == 0.0
            and self.coulomb1 == 0.0
            and self.coulomb2 == 0.0
            and self.drag_coeff == 0.0
        )

    @property
    def characteristic_time(self) -> float:
        return math.sqrt(self.L1 / self.g) if self.g > 0 else 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "m1": self.m1,
            "m2": self.m2,
            "L1": self.L1,
            "L2": self.L2,
            "g": self.g,
            "c1": self.c1,
            "c2": self.c2,
            "coulomb1": self.coulomb1,
            "coulomb2": self.coulomb2,
            "coulomb_eps": self.coulomb_eps,
            "drag_coeff": self.drag_coeff,
            "model_type": self.model_type.value,
            "r1": self.r1,
            "r2": self.r2,
            "I1": self.I1,
            "I2": self.I2,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PendulumParameters:
        return cls(
            m1=float(data.get("m1", 0.1)),
            m2=float(data.get("m2", 0.1)),
            L1=float(data.get("L1", 0.25)),
            L2=float(data.get("L2", 0.25)),
            g=float(data.get("g", 9.80665)),
            c1=float(data.get("c1", 0.0)),
            c2=float(data.get("c2", 0.0)),
            coulomb1=float(data.get("coulomb1", 0.0)),
            coulomb2=float(data.get("coulomb2", 0.0)),
            coulomb_eps=float(data.get("coulomb_eps", 0.05)),
            drag_coeff=float(data.get("drag_coeff", 0.0)),
            model_type=ModelType(data.get("model_type", ModelType.POINT_MASS.value)),
            r1=None if data.get("r1") is None else float(data["r1"]),
            r2=None if data.get("r2") is None else float(data["r2"]),
            I1=None if data.get("I1") is None else float(data["I1"]),
            I2=None if data.get("I2") is None else float(data["I2"]),
        )


@dataclass(frozen=True)
class SolverConfig:
    """Configuration for ODE numerical integration."""

    method: SolverMethod = SolverMethod.DOP853
    rtol: float = 1e-9
    atol: float = 1e-11
    dt: float = 0.002
    max_step: float = 0.02

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method.value,
            "rtol": self.rtol,
            "atol": self.atol,
            "dt": self.dt,
            "max_step": self.max_step,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SolverConfig:
        return cls(
            method=SolverMethod(data.get("method", SolverMethod.DOP853.value)),
            rtol=float(data.get("rtol", 1e-9)),
            atol=float(data.get("atol", 1e-11)),
            dt=float(data.get("dt", 0.002)),
            max_step=float(data.get("max_step", 0.02)),
        )

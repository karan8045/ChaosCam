"""Inertial geometry helpers for point-mass and rigid-body double pendulums.

All quantities use SI units (kg, m, kg*m^2) with rotational inertias defined
about the component or link center of mass (COM).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from chaoscam.contracts.parameters import ModelType, PendulumParameters


@dataclass(frozen=True)
class CompositeComponent:
    """Rigid component mounted along a pendulum link.

    Attributes:
        name: Human-readable label (e.g., ``"rod_1"``, ``"bearing_inner"``, ``"bob_1"``).
        mass: Component mass in kg (must be >= 0).
        com_pos: Distance from the link's proximal joint to the component's COM
            along the link axis in meters.
        inertia_com: Rotational inertia about the component's own COM in kg*m^2
            (must be >= 0).

    Note:
        When assembling Link 1 and Link 2, assign every physical joint mass
        (bearing race, bolt, spacer) to *exactly one* link to avoid
        double-counting mass and rotational inertia.
    """

    name: str
    mass: float
    com_pos: float
    inertia_com: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.mass) or self.mass < 0.0:
            raise ValueError(f"Component '{self.name}' mass must be finite and >= 0, got {self.mass}")
        if not math.isfinite(self.com_pos):
            raise ValueError(f"Component '{self.name}' com_pos must be finite, got {self.com_pos}")
        if not math.isfinite(self.inertia_com) or self.inertia_com < 0.0:
            raise ValueError(
                f"Component '{self.name}' inertia_com must be finite and >= 0, got {self.inertia_com}"
            )


@dataclass(frozen=True)
class InertialConstants:
    """Precomputed Lagrangian inertial and gravitational constants.

    For the generalized coordinates ``q = [theta1, theta2]`` (absolute angles
    from downward vertical, positive toward +X):

    - ``A = m1 * r1^2 + I1 + m2 * L1^2``
    - ``B = m2 * L1 * r2``
    - ``C = m2 * r2^2 + I2``
    - ``G1 = (m1 * r1 + m2 * L1) * g``
    - ``G2 = m2 * r2 * g``
    """

    A: float
    B: float
    C: float
    G1: float
    G2: float
    m1: float
    m2: float
    L1: float
    L2: float
    r1: float
    r2: float
    I1: float
    I2: float
    g: float

    @property
    def min_determinant(self) -> float:
        """Lower bound ``A * C - B^2`` of ``det(M(q))`` over all angles."""
        return self.A * self.C - self.B * self.B


def uniform_rod_com(length: float) -> float:
    """Return center-of-mass distance from the proximal pivot of a uniform slender rod."""
    if not math.isfinite(length) or length <= 0.0:
        raise ValueError(f"length must be finite and positive, got {length}")
    return 0.5 * length


def uniform_rod_inertia_com(mass: float, length: float) -> float:
    """Return rotational inertia ``m * L^2 / 12`` about the COM of a uniform slender rod."""
    if not math.isfinite(mass) or mass < 0.0:
        raise ValueError(f"mass must be finite and non-negative, got {mass}")
    if not math.isfinite(length) or length <= 0.0:
        raise ValueError(f"length must be finite and positive, got {length}")
    return (mass * length * length) / 12.0


def uniform_rod_inertia_pivot(mass: float, length: float) -> float:
    """Return rotational inertia ``m * L^2 / 3`` about the end pivot of a uniform slender rod."""
    if not math.isfinite(mass) or mass < 0.0:
        raise ValueError(f"mass must be finite and non-negative, got {mass}")
    if not math.isfinite(length) or length <= 0.0:
        raise ValueError(f"length must be finite and positive, got {length}")
    return (mass * length * length) / 3.0


def parallel_axis_inertia(inertia_com: float, mass: float, offset: float) -> float:
    """Shift rotational inertia via Steiner's parallel-axis theorem: ``I_c + m * d^2``."""
    if not math.isfinite(inertia_com) or inertia_com < 0.0:
        raise ValueError(f"inertia_com must be finite and non-negative, got {inertia_com}")
    if not math.isfinite(mass) or mass < 0.0:
        raise ValueError(f"mass must be finite and non-negative, got {mass}")
    if not math.isfinite(offset):
        raise ValueError(f"offset must be finite, got {offset}")
    return inertia_com + mass * offset * offset


def compute_composite_link_properties(
    components: Sequence[CompositeComponent],
) -> tuple[float, float, float]:
    """Compute equivalent ``(total_mass, com_pos, inertia_about_com)`` for a composite link.

    Applies the parallel-axis theorem relative to the composite center of mass.
    Joint hardware (bearings, bolts, hubs) shared between two links MUST be
    included in only one link's component list to prevent double-counting.

    Args:
        components: Non-empty sequence of rigid components belonging to one link.

    Returns:
        Tuple ``(m_total, r_com, I_com)`` in ``(kg, m, kg*m^2)``.

    Raises:
        ValueError: If ``components`` is empty, has duplicate component names,
            or has non-positive total mass.
    """
    if not components:
        raise ValueError("components must be a non-empty sequence")

    seen_names: set[str] = set()
    for comp in components:
        if comp.name in seen_names:
            raise ValueError(
                f"Duplicate component name '{comp.name}' detected; avoid double-counting attached masses"
            )
        seen_names.add(comp.name)

    total_mass = sum(c.mass for c in components)
    if total_mass <= 0.0:
        raise ValueError(f"Composite link total mass must be positive, got {total_mass}")

    com_pos = sum(c.mass * c.com_pos for c in components) / total_mass
    inertia_com = sum(
        parallel_axis_inertia(c.inertia_com, c.mass, c.com_pos - com_pos) for c in components
    )
    return total_mass, com_pos, inertia_com


def get_point_mass_constants(params: PendulumParameters) -> InertialConstants:
    """Return Model A (ideal point-mass) constants with ``r1=L1, r2=L2, I1=I2=0``."""
    m1, m2 = params.m1, params.m2
    L1, L2 = params.L1, params.L2
    g = params.g
    return InertialConstants(
        A=(m1 + m2) * L1 * L1,
        B=m2 * L1 * L2,
        C=m2 * L2 * L2,
        G1=(m1 + m2) * g * L1,
        G2=m2 * g * L2,
        m1=m1,
        m2=m2,
        L1=L1,
        L2=L2,
        r1=L1,
        r2=L2,
        I1=0.0,
        I2=0.0,
        g=g,
    )


def get_rigid_body_constants(params: PendulumParameters) -> InertialConstants:
    """Return Model B (distributed-mass rigid-body) constants using effective ``r_i, I_i``.

    Reduces identically to :func:`get_point_mass_constants` when
    ``r1 = L1, r2 = L2, I1 = 0, I2 = 0``.
    """
    m1, m2 = params.m1, params.m2
    L1, L2 = params.L1, params.L2
    r1 = params.effective_r1
    r2 = params.effective_r2
    I1 = params.effective_I1
    I2 = params.effective_I2
    g = params.g
    return InertialConstants(
        A=m1 * r1 * r1 + I1 + m2 * L1 * L1,
        B=m2 * L1 * r2,
        C=m2 * r2 * r2 + I2,
        G1=(m1 * r1 + m2 * L1) * g,
        G2=m2 * r2 * g,
        m1=m1,
        m2=m2,
        L1=L1,
        L2=L2,
        r1=r1,
        r2=r2,
        I1=I1,
        I2=I2,
        g=g,
    )


def get_inertial_constants(params: PendulumParameters) -> InertialConstants:
    """Dispatch inertial constants based on ``params.model_type``."""
    if params.model_type == ModelType.POINT_MASS:
        return get_point_mass_constants(params)
    if params.model_type == ModelType.RIGID_BODY:
        return get_rigid_body_constants(params)
    raise ValueError(f"Unsupported model_type: {params.model_type!r}")

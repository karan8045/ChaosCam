"""Mechanical energy decomposition and conservation/dissipation diagnostics.

Supports both Model A (point mass) and Model B (rigid body) and two potential
energy zero-reference conventions:

- ``"pivot"`` (ChaosCam default): ``V = 0`` at the horizontal pivot plane ``y = 0``.
  ``V = -G1 * cos(theta1) - G2 * cos(theta2)``.
- ``"lowest"``: ``V = 0`` at the downward static equilibrium ``theta1 = theta2 = 0``.
  ``V = G1 * (1 - cos(theta1)) + G2 * (1 - cos(theta2))``.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.integrate import cumulative_trapezoid

from chaoscam.contracts.diagnostics import EnergyReport
from chaoscam.contracts.parameters import PendulumParameters
from chaoscam.physics.friction import dissipation_power
from chaoscam.physics.inertia import get_inertial_constants

PotentialReference = Literal["pivot", "lowest"]


def compute_energy(
    state_or_states: np.ndarray,
    params: PendulumParameters,
    *,
    potential_reference: PotentialReference = "pivot",
) -> dict[str, np.ndarray | float]:
    """Compute translational kinetic, rotational kinetic, potential, and total energy (J).

    Args:
        state_or_states: Single state of shape ``(4,)`` or trajectory batch ``(N, 4)``.
        params: Physical double-pendulum parameters.
        potential_reference: ``"pivot"`` (``V=0`` at ``y=0``) or ``"lowest"``
            (``V=0`` at ``theta1=theta2=0``).

    Returns:
        Dictionary with keys ``kinetic_trans``, ``kinetic_rot``, ``kinetic_total``,
        ``potential``, and ``total``. Values are Python ``float`` for 1D input and
        1D ``np.ndarray`` of shape ``(N,)`` for 2D input.
    """
    if potential_reference not in ("pivot", "lowest"):
        raise ValueError(
            f"potential_reference must be 'pivot' or 'lowest', got {potential_reference!r}"
        )

    arr = np.asarray(state_or_states, dtype=np.float64)
    is_scalar = arr.ndim == 1
    if is_scalar:
        if arr.shape != (4,):
            raise ValueError(f"Expected state shape (4,), got {arr.shape}")
        states = arr[np.newaxis, :]
    elif arr.ndim == 2 and arr.shape[1] == 4:
        states = arr
    else:
        raise ValueError(f"Expected state shape (4,) or (N, 4), got {arr.shape}")

    theta1 = states[:, 0]
    omega1 = states[:, 1]
    theta2 = states[:, 2]
    omega2 = states[:, 3]

    c = get_inertial_constants(params)
    cos_d = np.cos(theta1 - theta2)

    # Translational kinetic energy of body 1 and body 2 centers of mass
    v1_sq = (c.r1 * omega1) ** 2
    v2_sq = (
        (c.L1 * omega1) ** 2
        + (c.r2 * omega2) ** 2
        + 2.0 * c.L1 * c.r2 * omega1 * omega2 * cos_d
    )
    kinetic_trans = 0.5 * c.m1 * v1_sq + 0.5 * c.m2 * v2_sq

    # Rotational kinetic energy about each body's COM (zero for Model A)
    kinetic_rot = 0.5 * c.I1 * omega1 * omega1 + 0.5 * c.I2 * omega2 * omega2

    kinetic_total = kinetic_trans + kinetic_rot

    if potential_reference == "pivot":
        potential = -c.G1 * np.cos(theta1) - c.G2 * np.cos(theta2)
    else:
        potential = c.G1 * (1.0 - np.cos(theta1)) + c.G2 * (1.0 - np.cos(theta2))

    total = kinetic_total + potential

    if is_scalar:
        return {
            "kinetic_trans": float(kinetic_trans[0]),
            "kinetic_rot": float(kinetic_rot[0]),
            "kinetic_total": float(kinetic_total[0]),
            "potential": float(potential[0]),
            "total": float(total[0]),
        }

    return {
        "kinetic_trans": kinetic_trans,
        "kinetic_rot": kinetic_rot,
        "kinetic_total": kinetic_total,
        "potential": potential,
        "total": total,
    }


def build_energy_report(
    timestamps: np.ndarray,
    states: np.ndarray,
    params: PendulumParameters,
    *,
    potential_reference: PotentialReference = "pivot",
) -> EnergyReport:
    """Build an :class:`~chaoscam.contracts.diagnostics.EnergyReport` for a trajectory.

    ``expected_dissipation[k]`` stores the cumulative integral
    ``integral_{t_0}^{t_k} P(tau) dtau <= 0``, representing the expected change
    in mechanical energy ``E(t) - E(0)`` due to non-conservative forces.
    ``residual_discrepancy`` is ``total - (initial_energy + expected_dissipation)``
    and measures numerical violation of the work-energy theorem.
    """
    t = np.asarray(timestamps, dtype=np.float64)
    y = np.asarray(states, dtype=np.float64)
    if t.ndim != 1:
        raise ValueError(f"timestamps must be 1D, got shape {t.shape}")
    if y.ndim != 2 or y.shape[1] != 4:
        raise ValueError(f"states must have shape (N, 4), got {y.shape}")
    if t.shape[0] != y.shape[0]:
        raise ValueError(f"timestamps ({t.shape[0]}) and states ({y.shape[0]}) length mismatch")
    if t.shape[0] == 0:
        raise ValueError("Cannot build EnergyReport from an empty trajectory")

    energies = compute_energy(y, params, potential_reference=potential_reference)
    k_trans = np.asarray(energies["kinetic_trans"], dtype=np.float64)
    k_rot = np.asarray(energies["kinetic_rot"], dtype=np.float64)
    k_tot = np.asarray(energies["kinetic_total"], dtype=np.float64)
    pot = np.asarray(energies["potential"], dtype=np.float64)
    tot = np.asarray(energies["total"], dtype=np.float64)

    initial_energy = float(tot[0])
    drift = np.abs(tot - initial_energy)
    max_drift = float(np.max(drift))

    c = get_inertial_constants(params)
    # Robust positive reference scale avoiding division by zero when E0 ~= 0
    ref_scale = max(abs(initial_energy), c.G1 + c.G2, 1e-12)
    relative_drift = max_drift / ref_scale

    expected_dissipation: np.ndarray | None = None
    residual_discrepancy: np.ndarray | None = None
    if t.shape[0] >= 2:
        if params.is_conservative:
            expected_dissipation = np.zeros_like(tot)
        else:
            power = np.asarray(
                dissipation_power(y, params, r1=c.r1, r2=c.r2), dtype=np.float64
            )
            expected_dissipation = cumulative_trapezoid(power, t, initial=0.0)
        residual_discrepancy = tot - (initial_energy + expected_dissipation)

    return EnergyReport(
        timestamps=t,
        kinetic_trans=k_trans,
        kinetic_rot=k_rot,
        kinetic_total=k_tot,
        potential=pot,
        total=tot,
        initial_energy=initial_energy,
        max_drift=max_drift,
        relative_drift=relative_drift,
        expected_dissipation=expected_dissipation,
        residual_discrepancy=residual_discrepancy,
        reference_scale=ref_scale,
    )

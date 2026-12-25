"""Vectorized RK4 ensemble simulator for chaos and uncertainty propagation."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

import numpy as np

from chaoscam.contracts.parameters import ModelType, PendulumParameters
from chaoscam.contracts.physical_state import PhysicalState, Trajectory
from chaoscam.core.exceptions import NumericalInstabilityError
from chaoscam.physics.inertia import get_inertial_constants
from chaoscam.physics.lagrangian import derivatives_batch
from chaoscam.solvers.rk4 import (
    DEFAULT_MAX_ABS_STATE,
    _coerce_state0,
    _count_substeps,
    _validate_t_eval,
)

_PERTURBABLE_PARAMS = (
    "m1",
    "m2",
    "L1",
    "L2",
    "g",
    "c1",
    "c2",
    "coulomb1",
    "coulomb2",
    "drag_coeff",
    "r1",
    "r2",
    "I1",
    "I2",
)
_STRICTLY_POSITIVE_PARAMS = {"m1", "m2", "L1", "L2"}
_NON_NEGATIVE_PARAMS = {"g", "c1", "c2", "coulomb1", "coulomb2", "drag_coeff", "r1", "r2", "I1", "I2"}


class PerturbationKind(str, Enum):
    """Distinguishes deliberate sensitivity perturbations from uncertainty clouds."""

    DELIBERATE = "deliberate"
    UNCERTAINTY_CLOUD = "uncertainty_cloud"


@dataclass
class EnsembleConfig:
    """Configuration for generating and integrating a perturbed pendulum ensemble."""

    n_members: int = 100
    perturbation_kind: PerturbationKind = PerturbationKind.DELIBERATE
    state_std: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    state_covariance: np.ndarray | None = None
    param_std: dict[str, float] = field(default_factory=dict)
    include_nominal: bool = True
    seed: int | None = 42
    dt: float = 0.002
    label: str = ""


@dataclass
class EnsembleResult:
    """Time-indexed state array ``(T, N, 4)`` and provenance for an ensemble run."""

    timestamps: np.ndarray  # (T,)
    states: np.ndarray  # (T, N, 4)
    base_params: PendulumParameters
    perturbation_kind: PerturbationKind
    initial_offsets: np.ndarray  # (N, 4)
    param_offsets: dict[str, np.ndarray] = field(default_factory=dict)
    params_list: list[PendulumParameters] | None = None
    solver: str = "RK4_BATCH"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_times(self) -> int:
        return int(self.states.shape[0])

    @property
    def n_members(self) -> int:
        return int(self.states.shape[1])

    def pairwise_separation(self, idx_a: int = 0, idx_b: int = 1) -> np.ndarray:
        """Return Euclidean state-space separation ``||y_a(t) - y_b(t)||_2`` of shape ``(T,)``."""
        diff = self.states[:, idx_a, :] - self.states[:, idx_b, :]
        return np.linalg.norm(diff, axis=1)

    def ensemble_spread(self, *, relative_to_nominal: bool = False) -> np.ndarray:
        """Return RMS state-space spread across ensemble members at each timestamp."""
        ref = self.states[:, 0:1, :] if relative_to_nominal else np.mean(self.states, axis=1, keepdims=True)
        diff_sq = np.sum((self.states - ref) ** 2, axis=2)
        return np.sqrt(np.mean(diff_sq, axis=1))

    def cartesian_tips(self) -> tuple[np.ndarray, np.ndarray]:
        """Return distal bob ``(x2, y2)`` arrays of shape ``(T, N)`` in meters (+Y up)."""
        th1 = self.states[:, :, 0]
        th2 = self.states[:, :, 2]
        if self.params_list is None:
            l1 = self.base_params.L1
            l2 = self.base_params.L2
        else:
            l1 = np.array([p.L1 for p in self.params_list], dtype=np.float64)[np.newaxis, :]
            l2 = np.array([p.L2 for p in self.params_list], dtype=np.float64)[np.newaxis, :]
        x2 = l1 * np.sin(th1) + l2 * np.sin(th2)
        y2 = -l1 * np.cos(th1) - l2 * np.cos(th2)
        return x2, y2

    def position_spread_m(self, *, relative_to_nominal: bool = False) -> np.ndarray:
        """Return RMS distal-bob Cartesian distance spread (meters) of shape ``(T,)``."""
        x2, y2 = self.cartesian_tips()
        rx = x2[:, 0:1] if relative_to_nominal else np.mean(x2, axis=1, keepdims=True)
        ry = y2[:, 0:1] if relative_to_nominal else np.mean(y2, axis=1, keepdims=True)
        return np.sqrt(np.mean((x2 - rx) ** 2 + (y2 - ry) ** 2, axis=1))

    def member_trajectory(self, index: int) -> Trajectory:
        """Extract one ensemble member as a standard :class:`Trajectory`."""
        params = self.params_list[index] if self.params_list is not None else self.base_params
        return Trajectory(
            timestamps=self.timestamps.copy(),
            states=self.states[:, index, :].copy(),
            params=params,
            solver=self.solver,
            is_synthetic=True,
            label=f"member_{index}",
            metadata={
                "perturbation_kind": self.perturbation_kind.value,
                "initial_offset": self.initial_offsets[index].tolist(),
            },
        )


@dataclass
class _VectorizedParams:
    """Structure-of-arrays inertial and friction constants for heterogeneous ensembles."""

    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    G1: np.ndarray
    G2: np.ndarray
    L1: np.ndarray
    r1: np.ndarray
    r2: np.ndarray
    c1: np.ndarray
    c2: np.ndarray
    coulomb1: np.ndarray
    coulomb2: np.ndarray
    coulomb_eps: np.ndarray
    drag_coeff: np.ndarray
    has_coulomb: bool
    has_drag: bool


def _pack_vectorized_params(params_list: list[PendulumParameters]) -> _VectorizedParams:
    constants = [get_inertial_constants(p) for p in params_list]
    coulomb1 = np.array([p.coulomb1 for p in params_list], dtype=np.float64)
    coulomb2 = np.array([p.coulomb2 for p in params_list], dtype=np.float64)
    drag_coeff = np.array([p.drag_coeff for p in params_list], dtype=np.float64)
    return _VectorizedParams(
        A=np.array([c.A for c in constants], dtype=np.float64),
        B=np.array([c.B for c in constants], dtype=np.float64),
        C=np.array([c.C for c in constants], dtype=np.float64),
        G1=np.array([c.G1 for c in constants], dtype=np.float64),
        G2=np.array([c.G2 for c in constants], dtype=np.float64),
        L1=np.array([c.L1 for c in constants], dtype=np.float64),
        r1=np.array([c.r1 for c in constants], dtype=np.float64),
        r2=np.array([c.r2 for c in constants], dtype=np.float64),
        c1=np.array([p.c1 for p in params_list], dtype=np.float64),
        c2=np.array([p.c2 for p in params_list], dtype=np.float64),
        coulomb1=coulomb1,
        coulomb2=coulomb2,
        coulomb_eps=np.array([p.coulomb_eps for p in params_list], dtype=np.float64),
        drag_coeff=drag_coeff,
        has_coulomb=bool(np.any(coulomb1 != 0.0) or np.any(coulomb2 != 0.0)),
        has_drag=bool(np.any(drag_coeff != 0.0)),
    )


def _derivatives_batch_heterogeneous(states: np.ndarray, vp: _VectorizedParams) -> np.ndarray:
    """Vectorized equations of motion matching ``chaoscam.physics.lagrangian`` for per-member params."""
    theta1 = states[:, 0]
    omega1 = states[:, 1]
    theta2 = states[:, 2]
    omega2 = states[:, 3]

    delta = theta1 - theta2
    sin_d = np.sin(delta)
    cos_d = np.cos(delta)

    rel_w = omega2 - omega1
    q1 = -vp.c1 * omega1 + vp.c2 * rel_w
    q2 = -vp.c2 * rel_w

    if vp.has_coulomb:
        t1 = vp.coulomb1 * np.tanh(omega1 / vp.coulomb_eps)
        t2 = vp.coulomb2 * np.tanh(rel_w / vp.coulomb_eps)
        q1 = q1 - t1 + t2
        q2 = q2 - t2

    if vp.has_drag:
        q1 = q1 - vp.drag_coeff * (vp.r1**3) * np.abs(omega1) * omega1
        v2_sq = (
            (vp.L1 * omega1) ** 2
            + (vp.r2 * omega2) ** 2
            + 2.0 * vp.L1 * vp.r2 * omega1 * omega2 * cos_d
        )
        v2 = np.sqrt(np.maximum(v2_sq, 0.0))
        dot1 = vp.L1 * vp.L1 * omega1 + vp.L1 * vp.r2 * omega2 * cos_d
        dot2 = vp.L1 * vp.r2 * omega1 * cos_d + vp.r2 * vp.r2 * omega2
        q1 = q1 - vp.drag_coeff * v2 * dot1
        q2 = q2 - vp.drag_coeff * v2 * dot2

    b1 = -vp.B * omega2 * omega2 * sin_d - vp.G1 * np.sin(theta1) + q1
    b2 = vp.B * omega1 * omega1 * sin_d - vp.G2 * np.sin(theta2) + q2

    m12 = vp.B * cos_d
    det = vp.A * vp.C - m12 * m12
    if not np.all(np.isfinite(det)) or bool(np.any(det <= 0.0)):
        raise NumericalInstabilityError("Non-positive mass matrix determinant in heterogeneous ensemble")

    alpha1 = (vp.C * b1 - m12 * b2) / det
    alpha2 = (vp.A * b2 - m12 * b1) / det

    out = np.empty_like(states)
    out[:, 0] = omega1
    out[:, 1] = alpha1
    out[:, 2] = omega2
    out[:, 3] = alpha2
    return out


class EnsembleSimulator:
    """Vectorized RK4 simulator for 2, 10, 100, or 1000+ perturbed double pendulums."""

    def __init__(self, *, max_abs_state: float = DEFAULT_MAX_ABS_STATE) -> None:
        self.max_abs_state = float(max_abs_state)

    @staticmethod
    def generate_perturbed_states(
        state0: PhysicalState | np.ndarray | tuple[float, float, float, float],
        n_members: int,
        *,
        state_std: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
        state_covariance: np.ndarray | None = None,
        perturbation_kind: PerturbationKind = PerturbationKind.DELIBERATE,
        include_nominal: bool = True,
        seed: int | None = 42,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generate ``(states0, offsets)`` arrays of shape ``(n_members, 4)``.

        For ``DELIBERATE`` two-member perturbations with no covariance, member 0
        is exact nominal and member 1 carries exact ``state_std`` offset (or
        Gaussian samples for ``n_members > 2``). For ``UNCERTAINTY_CLOUD``,
        samples are drawn from the specified covariance or diagonal std.
        """
        if n_members < 1:
            raise ValueError(f"n_members must be >= 1, got {n_members}")
        nom = _coerce_state0(state0)
        if nom.shape != (4,):
            raise ValueError(f"state0 must have shape (4,), got {nom.shape}")

        rng = np.random.default_rng(seed)
        offsets = np.zeros((n_members, 4), dtype=np.float64)

        if state_covariance is not None:
            cov = np.asarray(state_covariance, dtype=np.float64)
            if cov.shape != (4, 4):
                raise ValueError(f"state_covariance must have shape (4, 4), got {cov.shape}")
            cov = 0.5 * (cov + cov.T)
            start_idx = 1 if include_nominal else 0
            if n_members > start_idx:
                offsets[start_idx:] = rng.multivariate_normal(
                    np.zeros(4, dtype=np.float64), cov, size=n_members - start_idx
                )
        else:
            std_arr = np.asarray(state_std, dtype=np.float64).reshape(4)
            if np.any(std_arr < 0.0) or not np.all(np.isfinite(std_arr)):
                raise ValueError(f"state_std must be finite and non-negative, got {std_arr}")
            if np.any(std_arr > 0.0):
                if perturbation_kind == PerturbationKind.DELIBERATE and n_members == 2 and include_nominal:
                    offsets[1] = std_arr
                else:
                    start_idx = 1 if include_nominal else 0
                    if n_members > start_idx:
                        offsets[start_idx:] = rng.normal(
                            0.0, std_arr, size=(n_members - start_idx, 4)
                        )

        return nom[np.newaxis, :] + offsets, offsets

    @staticmethod
    def generate_perturbed_params(
        base_params: PendulumParameters,
        n_members: int,
        param_std: dict[str, float],
        *,
        perturbation_kind: PerturbationKind = PerturbationKind.DELIBERATE,
        include_nominal: bool = True,
        seed: int | None = 42,
    ) -> tuple[list[PendulumParameters], dict[str, np.ndarray]]:
        """Generate per-member perturbed :class:`PendulumParameters` and offset arrays."""
        base_params.validate()
        if n_members < 1:
            raise ValueError(f"n_members must be >= 1, got {n_members}")
        for key, val in param_std.items():
            if key not in _PERTURBABLE_PARAMS:
                raise ValueError(f"Unsupported perturbation parameter {key!r}")
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"param_std[{key!r}] must be finite and non-negative, got {val}")

        if not param_std or all(v == 0.0 for v in param_std.values()):
            return [base_params] * n_members, {}

        rng = np.random.default_rng(seed)
        param_offsets: dict[str, np.ndarray] = {}
        start_idx = 1 if include_nominal else 0

        for key, std in param_std.items():
            if std == 0.0:
                continue
            off = np.zeros(n_members, dtype=np.float64)
            if perturbation_kind == PerturbationKind.DELIBERATE and n_members == 2 and include_nominal:
                off[1] = std
            elif n_members > start_idx:
                off[start_idx:] = rng.normal(0.0, std, size=n_members - start_idx)
            param_offsets[key] = off

        params_list: list[PendulumParameters] = []
        for i in range(n_members):
            if include_nominal and i == 0:
                params_list.append(base_params)
                continue
            updates: dict[str, Any] = {}
            for key, off in param_offsets.items():
                if key in ("r1", "r2"):
                    base_val = base_params.effective_r1 if key == "r1" else base_params.effective_r2
                elif key in ("I1", "I2"):
                    base_val = base_params.effective_I1 if key == "I1" else base_params.effective_I2
                else:
                    base_val = float(getattr(base_params, key))

                new_val = base_val + float(off[i])
                if key in _STRICTLY_POSITIVE_PARAMS:
                    new_val = max(new_val, 1e-6)
                elif key in _NON_NEGATIVE_PARAMS:
                    new_val = max(new_val, 0.0)
                updates[key] = new_val
            # Ensure overridden r/I take effect cleanly if rigid body model
            if base_params.model_type == ModelType.POINT_MASS and any(
                k in updates for k in ("r1", "r2", "I1", "I2")
            ):
                updates["model_type"] = ModelType.RIGID_BODY
            params_list.append(replace(base_params, **updates))

        return params_list, param_offsets

    def run_states(
        self,
        states0: np.ndarray,
        t_eval: np.ndarray,
        params: PendulumParameters,
        *,
        params_list: list[PendulumParameters] | None = None,
        max_step: float | None = 0.002,
        perturbation_kind: PerturbationKind = PerturbationKind.DELIBERATE,
        initial_offsets: np.ndarray | None = None,
        param_offsets: dict[str, np.ndarray] | None = None,
    ) -> EnsembleResult:
        """Integrate an explicit batch of initial states ``(N, 4)`` via vectorized RK4."""
        params.validate()
        if max_step is not None and (not math.isfinite(max_step) or max_step <= 0.0):
            raise ValueError(f"max_step must be finite and positive, got {max_step}")

        y0 = np.asarray(states0, dtype=np.float64)
        if y0.ndim != 2 or y0.shape[1] != 4:
            raise ValueError(f"states0 must have shape (N, 4), got {y0.shape}")
        if not np.all(np.isfinite(y0)):
            raise NumericalInstabilityError("Non-finite initial states in ensemble")

        n_members = int(y0.shape[0])
        if n_members < 1:
            raise ValueError("states0 must contain at least 1 member")

        t_arr, _direction = _validate_t_eval(t_eval)
        if params_list is not None:
            if len(params_list) != n_members:
                raise ValueError(
                    f"params_list length ({len(params_list)}) must match n_members ({n_members})"
                )
            for p in params_list:
                p.validate()
            vec_params = _pack_vectorized_params(params_list)
            rhs_batch = lambda y: _derivatives_batch_heterogeneous(y, vec_params)
            solver_name = "RK4_BATCH_HETEROGENEOUS"
        else:
            rhs_batch = lambda y: derivatives_batch(y, params)
            solver_name = "RK4_BATCH"

        t_start = time.perf_counter()
        n_out = t_arr.size
        out = np.empty((n_out, n_members, 4), dtype=np.float64)
        out[0] = y0

        y = y0.copy()
        n_steps = 0
        for i in range(n_out - 1):
            t_cur = float(t_arr[i])
            t_next = float(t_arr[i + 1])
            seg_dt = t_next - t_cur
            if seg_dt == 0.0:
                out[i + 1] = y
                continue

            n_sub = _count_substeps(seg_dt, max_step)

            h = seg_dt / n_sub
            t_sub = t_cur
            for j in range(n_sub):
                step_h = (t_next - t_sub) if j == n_sub - 1 else h
                k1 = rhs_batch(y)
                k2 = rhs_batch(y + 0.5 * step_h * k1)
                k3 = rhs_batch(y + 0.5 * step_h * k2)
                k4 = rhs_batch(y + step_h * k3)
                y = y + (step_h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

                if not np.all(np.isfinite(y)):
                    raise NumericalInstabilityError(
                        f"Non-finite ensemble state encountered at t={t_sub + step_h:.6g}"
                    )
                if self.max_abs_state > 0.0 and float(np.max(np.abs(y))) > self.max_abs_state:
                    raise NumericalInstabilityError(
                        f"Ensemble state exceeded bound {self.max_abs_state:.3e} at t={t_sub + step_h:.6g}"
                    )

                t_sub = t_next if j == n_sub - 1 else (t_sub + step_h)
                n_steps += 1

            out[i + 1] = y

        wall_time_s = time.perf_counter() - t_start
        offsets = (
            np.asarray(initial_offsets, dtype=np.float64).copy()
            if initial_offsets is not None
            else (y0 - y0[0:1, :])
        )
        return EnsembleResult(
            timestamps=t_arr.copy(),
            states=out,
            base_params=params,
            perturbation_kind=perturbation_kind,
            initial_offsets=offsets,
            param_offsets={} if param_offsets is None else dict(param_offsets),
            params_list=params_list,
            solver=solver_name,
            metadata={
                "wall_time_s": wall_time_s,
                "n_members": n_members,
                "n_steps": n_steps,
                "nfev_batches": n_steps * 4,
                "member_steps": n_members * n_steps,
                "max_step": max_step,
                "heterogeneous_params": params_list is not None,
            },
        )

    def run(
        self,
        state0: PhysicalState | np.ndarray | tuple[float, float, float, float],
        t_eval: np.ndarray,
        params: PendulumParameters,
        config: EnsembleConfig,
    ) -> EnsembleResult:
        """Generate perturbations from ``config`` and integrate the full ensemble."""
        states0, init_offsets = self.generate_perturbed_states(
            state0,
            config.n_members,
            state_std=config.state_std,
            state_covariance=config.state_covariance,
            perturbation_kind=config.perturbation_kind,
            include_nominal=config.include_nominal,
            seed=config.seed,
        )

        params_list: list[PendulumParameters] | None = None
        param_offsets: dict[str, np.ndarray] = {}
        if config.param_std:
            p_seed = None if config.seed is None else config.seed + 10_000
            params_list, param_offsets = self.generate_perturbed_params(
                params,
                config.n_members,
                config.param_std,
                perturbation_kind=config.perturbation_kind,
                include_nominal=config.include_nominal,
                seed=p_seed,
            )

        result = self.run_states(
            states0,
            t_eval,
            params,
            params_list=params_list,
            max_step=config.dt,
            perturbation_kind=config.perturbation_kind,
            initial_offsets=init_offsets,
            param_offsets=param_offsets,
        )
        if config.label:
            result.metadata["label"] = config.label
        return result

"""Interactive initial-condition chaos map generator (parallel, cancellable, cached).

Evaluates a 2D grid of initial ``(theta1, theta2)`` conditions (optionally on a
constant-energy slice!) for diagnostics:
- ``"ftle"``: Finite-Time Lyapunov Exponent (``1/s``) from a nearby tangent perturbation.
- ``"max_endpoint_sep"``: Maximum distal-bob Cartesian separation (``m``) vs perturbed IC.
- ``"first_flip_time"``: Earliest time either link flips past ``+-pi`` (``s``; ``NaN`` if never).
- ``"flip_count"``: Total combined revolution flips across both links.
- ``"max_ke"``: Maximum total kinetic energy (``J``).
- ``"energy_loss"``: ``E(0) - E(T)`` (``J``).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
from scipy.integrate import solve_ivp

from chaoscam.chaos.divergence import StateNormConfig, dimensionless_norm, state_difference
from chaoscam.contracts.parameters import PendulumParameters
from chaoscam.nonlinear.phase_space import count_flips
from chaoscam.physics.energy import compute_energy
from chaoscam.physics.inertia import get_inertial_constants
from chaoscam.physics.lagrangian import derivatives

DiagnosticKind = Literal[
    "ftle",
    "max_endpoint_sep",
    "first_flip_time",
    "flip_count",
    "max_ke",
    "energy_loss",
]

VALID_DIAGNOSTICS: frozenset[str] = frozenset(
    {
        "ftle",
        "max_endpoint_sep",
        "first_flip_time",
        "flip_count",
        "max_ke",
        "energy_loss",
    }
)


@dataclass(frozen=True)
class ChaosMapConfig:
    """Configuration for a 2D initial-condition chaos map scan."""

    theta1_range: tuple[float, float] = (-np.pi, np.pi)
    theta2_range: tuple[float, float] = (-np.pi, np.pi)
    nx: int = 32
    ny: int = 32
    omega1: float = 0.0
    omega2: float = 0.0
    total_time: float = 8.0
    diagnostic: DiagnosticKind = "ftle"
    params: PendulumParameters = field(default_factory=PendulumParameters)
    solver_method: str = "RK45"
    rtol: float = 1e-6
    atol: float = 1e-8
    max_step: float = 0.05
    ftle_eps: float = 1e-6
    constant_energy_target: float | None = None
    n_workers: int = 1
    cache_dir: str | None = None

    def cache_key(self) -> str:
        payload = {
            "theta1_range": list(self.theta1_range),
            "theta2_range": list(self.theta2_range),
            "nx": self.nx,
            "ny": self.ny,
            "omega1": self.omega1,
            "omega2": self.omega2,
            "total_time": self.total_time,
            "diagnostic": self.diagnostic,
            "params": self.params.to_dict(),
            "solver_method": self.solver_method,
            "rtol": self.rtol,
            "atol": self.atol,
            "max_step": self.max_step,
            "ftle_eps": self.ftle_eps,
            "constant_energy_target": self.constant_energy_target,
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        return digest[:20]


@dataclass
class ChaosMapResult:
    """Computed 2D diagnostic grid over initial ``(theta1, theta2)`` conditions."""

    theta1_grid: np.ndarray  # (nx,)
    theta2_grid: np.ndarray  # (ny,)
    values: np.ndarray  # (ny, nx)
    diagnostic: str
    config: ChaosMapConfig
    cancelled: bool = False
    completed_cells: int = 0
    total_cells: int = 0
    from_cache: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


def _solve_omega1_for_energy(
    theta1: float,
    theta2: float,
    target_energy: float,
    params: PendulumParameters,
) -> float | None:
    """Solve for non-negative ``omega1`` (with ``omega2=0``) achieving ``target_energy``.

    Returns ``None`` if ``target_energy < V(theta1, theta2)`` (energetically forbidden).
    """
    pot = float(compute_energy(np.array([theta1, 0.0, theta2, 0.0]), params)["potential"])
    rem_ke = target_energy - pot
    if rem_ke < -1e-12:
        return None
    if rem_ke <= 0.0:
        return 0.0
    c = get_inertial_constants(params)
    if c.A <= 0.0:
        return None
    return float(np.sqrt(2.0 * rem_ke / c.A))


def _evaluate_cell_chunk(
    task: tuple[
        list[tuple[int, int, float, float]],
        dict[str, Any],
    ]
) -> list[tuple[int, int, float]]:
    """Top-level picklable worker evaluating a chunk of grid cells."""
    cells, cfg_dict = task
    params = PendulumParameters.from_dict(cfg_dict["params"])
    diagnostic = str(cfg_dict["diagnostic"])
    total_time = float(cfg_dict["total_time"])
    omega1_default = float(cfg_dict["omega1"])
    omega2_default = float(cfg_dict["omega2"])
    method = str(cfg_dict["solver_method"])
    rtol = float(cfg_dict["rtol"])
    atol = float(cfg_dict["atol"])
    max_step = float(cfg_dict["max_step"])
    ftle_eps = float(cfg_dict["ftle_eps"])
    const_e = cfg_dict["constant_energy_target"]

    norm_cfg = StateNormConfig.for_pendulum(params)
    s_vec = norm_cfg.as_array()
    needs_pair = diagnostic in ("ftle", "max_endpoint_sep")
    needs_dense = diagnostic in ("first_flip_time", "flip_count", "max_ke")

    n_eval = max(20, int(round(total_time / 0.05)) + 1)
    t_eval = np.linspace(0.0, total_time, n_eval) if needs_dense or diagnostic == "max_endpoint_sep" else None

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        return derivatives(y, params)

    def pair_rhs(_t: float, z: np.ndarray) -> np.ndarray:
        return np.concatenate([derivatives(z[:4], params), derivatives(z[4:], params)])

    results: list[tuple[int, int, float]] = []
    for iy, ix, th1, th2 in cells:
        if const_e is not None:
            w1 = _solve_omega1_for_energy(th1, th2, float(const_e), params)
            if w1 is None:
                results.append((iy, ix, float("nan")))
                continue
            w2 = 0.0
        else:
            w1 = omega1_default
            w2 = omega2_default

        y0 = np.array([th1, w1, th2, w2], dtype=np.float64)

        try:
            if needs_pair:
                yp0 = y0.copy()
                yp0[0] += ftle_eps
                z0 = np.concatenate([y0, yp0])
                sol = solve_ivp(
                    pair_rhs,
                    (0.0, total_time),
                    z0,
                    method=method,
                    t_eval=t_eval,
                    rtol=rtol,
                    atol=atol,
                    max_step=max_step,
                )
                if not sol.success or not np.all(np.isfinite(sol.y[:, -1])):
                    results.append((iy, ix, float("nan")))
                    continue

                if diagnostic == "ftle":
                    ya = sol.y[:4, -1]
                    yb = sol.y[4:, -1]
                    diff = state_difference(yb, ya, wrap_indices=(0, 2))
                    d1 = float(dimensionless_norm(diff, s_vec))
                    if d1 <= 0.0 or not np.isfinite(d1):
                        val = float("nan")
                    else:
                        val = float(np.log(d1 / ftle_eps) / total_time)
                else:  # max_endpoint_sep
                    ya_t = sol.y[:4, :].T
                    yb_t = sol.y[4:, :].T
                    x2a = params.L1 * np.sin(ya_t[:, 0]) + params.L2 * np.sin(ya_t[:, 2])
                    y2a = -params.L1 * np.cos(ya_t[:, 0]) - params.L2 * np.cos(ya_t[:, 2])
                    x2b = params.L1 * np.sin(yb_t[:, 0]) + params.L2 * np.sin(yb_t[:, 2])
                    y2b = -params.L1 * np.cos(yb_t[:, 0]) - params.L2 * np.cos(yb_t[:, 2])
                    val = float(np.max(np.hypot(x2b - x2a, y2b - y2a)))
                results.append((iy, ix, val))
            else:
                sol = solve_ivp(
                    rhs,
                    (0.0, total_time),
                    y0,
                    method=method,
                    t_eval=t_eval,
                    rtol=rtol,
                    atol=atol,
                    max_step=max_step,
                )
                if not sol.success or not np.all(np.isfinite(sol.y[:, -1])):
                    results.append((iy, ix, float("nan")))
                    continue
                states = sol.y.T
                if diagnostic == "first_flip_time":
                    th1_s = states[:, 0]
                    th2_s = states[:, 2]
                    flipped = (np.abs(th1_s) >= np.pi) | (np.abs(th2_s) >= np.pi)
                    hits = np.flatnonzero(flipped)
                    val = float(sol.t[int(hits[0])]) if hits.size > 0 else float("nan")
                elif diagnostic == "flip_count":
                    val = float(count_flips(states[:, 0]) + count_flips(states[:, 2]))
                elif diagnostic == "max_ke":
                    ke = np.asarray(compute_energy(states, params)["kinetic_total"], dtype=np.float64)
                    val = float(np.max(ke))
                elif diagnostic == "energy_loss":
                    e0 = float(compute_energy(states[0], params)["total"])
                    e1 = float(compute_energy(states[-1], params)["total"])
                    val = float(e0 - e1)
                else:
                    raise ValueError(f"Unsupported diagnostic: {diagnostic}")
                results.append((iy, ix, val))
        except Exception:
            results.append((iy, ix, float("nan")))

    return results


def _config_to_worker_dict(config: ChaosMapConfig) -> dict[str, Any]:
    return {
        "params": config.params.to_dict(),
        "diagnostic": config.diagnostic,
        "total_time": config.total_time,
        "omega1": config.omega1,
        "omega2": config.omega2,
        "solver_method": config.solver_method,
        "rtol": config.rtol,
        "atol": config.atol,
        "max_step": config.max_step,
        "ftle_eps": config.ftle_eps,
        "constant_energy_target": config.constant_energy_target,
    }


def generate_chaos_map(
    config: ChaosMapConfig,
    *,
    cancel_event: threading.Event | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> ChaosMapResult:
    """Compute a 2D chaos map over ``(theta1, theta2)`` with optional parallelism and caching."""
    if config.diagnostic not in VALID_DIAGNOSTICS:
        raise ValueError(
            f"Unknown diagnostic {config.diagnostic!r}. Valid options: {sorted(VALID_DIAGNOSTICS)}"
        )
    if config.nx < 1 or config.ny < 1:
        raise ValueError(f"Grid dimensions must be positive, got nx={config.nx}, ny={config.ny}")
    if config.total_time <= 0.0:
        raise ValueError(f"total_time must be positive, got {config.total_time}")

    theta1_grid = np.linspace(float(config.theta1_range[0]), float(config.theta1_range[1]), config.nx)
    theta2_grid = np.linspace(float(config.theta2_range[0]), float(config.theta2_range[1]), config.ny)
    total_cells = config.nx * config.ny

    cache_path: Path | None = None
    if config.cache_dir is not None:
        cdir = Path(config.cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        cache_path = cdir / f"chaos_map_{config.cache_key()}.npz"
        if cache_path.exists():
            data = np.load(cache_path)
            return ChaosMapResult(
                theta1_grid=data["theta1_grid"],
                theta2_grid=data["theta2_grid"],
                values=data["values"],
                diagnostic=config.diagnostic,
                config=config,
                cancelled=False,
                completed_cells=total_cells,
                total_cells=total_cells,
                from_cache=True,
                metadata={"cache_path": str(cache_path)},
            )

    values = np.full((config.ny, config.nx), np.nan, dtype=np.float64)
    all_cells = [
        (iy, ix, float(theta1_grid[ix]), float(theta2_grid[iy]))
        for iy in range(config.ny)
        for ix in range(config.nx)
    ]

    cfg_dict = _config_to_worker_dict(config)
    n_workers = max(1, int(config.n_workers))
    if n_workers > 1:
        n_workers = min(n_workers, os.cpu_count() or 1, total_cells)

    completed = 0
    cancelled = False

    if n_workers == 1:
        # Process row by row so cancellation and progress callbacks stay responsive
        chunk_size = max(1, min(config.nx, 16))
        for start in range(0, total_cells, chunk_size):
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            chunk = all_cells[start : start + chunk_size]
            res = _evaluate_cell_chunk((chunk, cfg_dict))
            for iy, ix, val in res:
                values[iy, ix] = val
            completed += len(res)
            if progress_callback is not None:
                progress_callback(completed, total_cells)
    else:
        chunk_size = max(1, int(np.ceil(total_cells / (n_workers * 4))))
        chunks = [all_cells[i : i + chunk_size] for i in range(0, total_cells, chunk_size)]
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = [pool.submit(_evaluate_cell_chunk, (ch, cfg_dict)) for ch in chunks]
            for fut in as_completed(futures):
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    for pending in futures:
                        pending.cancel()
                    break
                res = fut.result()
                for iy, ix, val in res:
                    values[iy, ix] = val
                completed += len(res)
                if progress_callback is not None:
                    progress_callback(completed, total_cells)

    if cache_path is not None and not cancelled and completed == total_cells:
        np.savez_compressed(
            cache_path,
            theta1_grid=theta1_grid,
            theta2_grid=theta2_grid,
            values=values,
        )

    return ChaosMapResult(
        theta1_grid=theta1_grid,
        theta2_grid=theta2_grid,
        values=values,
        diagnostic=config.diagnostic,
        config=config,
        cancelled=cancelled,
        completed_cells=completed,
        total_cells=total_cells,
        from_cache=False,
        metadata={
            "cache_path": None if cache_path is None else str(cache_path),
            "n_workers": n_workers,
            "finite_fraction": float(np.mean(np.isfinite(values))),
        },
    )

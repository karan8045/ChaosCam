"""Interactive simulation engine with presets, replay, and model comparison."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from chaoscam.contracts.observation import SampleStatus
from chaoscam.contracts.parameters import ModelType, PendulumParameters, SolverConfig, SolverMethod
from chaoscam.contracts.physical_state import PhysicalState
from chaoscam.physics.energy import compute_energy
from chaoscam.simulation.replay import ReplayBuffer, ReplaySample
from chaoscam.solvers.adaptive import solve_trajectory


class PlaybackState(str, Enum):
    """Execution state of the simulation engine."""

    PAUSED = "paused"
    PLAYING = "playing"


@dataclass(frozen=True)
class SimulationPreset:
    """Named double-pendulum experiment preset."""

    name: str
    description: str
    params: PendulumParameters
    initial_state: tuple[float, float, float, float]  # [theta1, omega1, theta2, omega2]
    recommended_duration_s: float = 20.0
    recommended_solver: SolverMethod = SolverMethod.DOP853


SIMULATION_PRESETS: dict[str, SimulationPreset] = {
    "small_angle": SimulationPreset(
        name="small_angle",
        description="Linearized small-angle oscillation validating normal-mode frequencies.",
        params=PendulumParameters(m1=0.1, m2=0.1, L1=0.25, L2=0.25, model_type=ModelType.POINT_MASS),
        initial_state=(0.10, 0.0, 0.05, 0.0),
        recommended_duration_s=15.0,
        recommended_solver=SolverMethod.DOP853,
    ),
    "low_energy_periodic": SimulationPreset(
        name="low_energy_periodic",
        description="Low-energy in-phase quasi-periodic motion near equilibrium.",
        params=PendulumParameters(m1=0.1, m2=0.1, L1=0.25, L2=0.25, model_type=ModelType.POINT_MASS),
        initial_state=(0.35, 0.0, 0.25, 0.0),
        recommended_duration_s=20.0,
        recommended_solver=SolverMethod.DOP853,
    ),
    "strongly_nonlinear": SimulationPreset(
        name="strongly_nonlinear",
        description="Large-amplitude nonlinear swinging with strong mode coupling.",
        params=PendulumParameters(m1=0.1, m2=0.1, L1=0.25, L2=0.25, model_type=ModelType.POINT_MASS),
        initial_state=(1.8, 0.0, 1.2, 0.0),
        recommended_duration_s=20.0,
        recommended_solver=SolverMethod.DOP853,
    ),
    "high_energy_rotation": SimulationPreset(
        name="high_energy_rotation",
        description="High-energy chaotic motion featuring full 360-degree rotations.",
        params=PendulumParameters(m1=0.1, m2=0.1, L1=0.25, L2=0.25, model_type=ModelType.POINT_MASS),
        initial_state=(2.4, 2.0, -1.5, -1.0),
        recommended_duration_s=20.0,
        recommended_solver=SolverMethod.DOP853,
    ),
    "coupled_oscillation": SimulationPreset(
        name="coupled_oscillation",
        description="Upper-arm release demonstrating energy transfer beats between links.",
        params=PendulumParameters(m1=0.15, m2=0.05, L1=0.25, L2=0.25, model_type=ModelType.POINT_MASS),
        initial_state=(0.45, 0.0, 0.0, 0.0),
        recommended_duration_s=20.0,
        recommended_solver=SolverMethod.DOP853,
    ),
    "damped_motion": SimulationPreset(
        name="damped_motion",
        description="Visibly decaying viscous damped trajectory demonstrating energy loss.",
        params=PendulumParameters(
            m1=0.1,
            m2=0.1,
            L1=0.25,
            L2=0.25,
            c1=0.015,
            c2=0.008,
            model_type=ModelType.POINT_MASS,
        ),
        initial_state=(2.0, 0.0, -0.5, 0.0),
        recommended_duration_s=25.0,
        recommended_solver=SolverMethod.DOP853,
    ),
    "sensitive_ic": SimulationPreset(
        name="sensitive_ic",
        description="Near-inverted initial condition exhibiting rapid chaotic sensitivity.",
        params=PendulumParameters(m1=0.1, m2=0.1, L1=0.25, L2=0.25, model_type=ModelType.POINT_MASS),
        initial_state=(math.pi - 0.15, 0.0, math.pi - 0.10, 0.0),
        recommended_duration_s=15.0,
        recommended_solver=SolverMethod.DOP853,
    ),
}


def list_presets() -> list[str]:
    """Return available simulation preset names."""
    return list(SIMULATION_PRESETS.keys())


def get_preset(name: str) -> SimulationPreset:
    """Return a named :class:`SimulationPreset` or raise ``KeyError``."""
    if name not in SIMULATION_PRESETS:
        available = ", ".join(SIMULATION_PRESETS.keys())
        raise KeyError(f"Unknown simulation preset {name!r}. Available: {available}")
    return SIMULATION_PRESETS[name]


class SimulationEngine:
    """Stateful double-pendulum simulator separating physical time from wall time.

    Features:
    - Play / pause / time-scale / single-step / rewind / seek controls
    - Separate ``sim_time`` (physical seconds) vs ``wall_time_elapsed`` (real seconds)
    - Bounded :class:`ReplayBuffer` for history playback and rewind
    - Optional model comparison mode integrating a secondary model or solver in lockstep
    """

    def __init__(
        self,
        params: PendulumParameters | None = None,
        state0: PhysicalState | np.ndarray | tuple[float, float, float, float] | None = None,
        solver_config: SolverConfig | None = None,
        *,
        t0: float = 0.0,
        time_scale: float = 1.0,
        replay_capacity: int = 10_000,
        comparison_params: PendulumParameters | None = None,
        comparison_solver_config: SolverConfig | None = None,
    ) -> None:
        self.params: PendulumParameters = params if params is not None else PendulumParameters()
        self.params.validate()
        self.solver_config: SolverConfig = solver_config if solver_config is not None else SolverConfig()
        self.replay_buffer = ReplayBuffer(max_length=replay_capacity)

        self._playback_state: PlaybackState = PlaybackState.PAUSED
        self._time_scale: float = 1.0
        self.set_time_scale(time_scale)

        self._sim_time: float = float(t0)
        self._wall_time_elapsed: float = 0.0
        self._last_step_wall_s: float = 0.0

        self._comparison_params: PendulumParameters | None = None
        self._comparison_solver_config: SolverConfig | None = None
        self._comparison_state: PhysicalState | None = None
        if comparison_params is not None:
            comparison_params.validate()
            self._comparison_params = comparison_params
            self._comparison_solver_config = (
                comparison_solver_config if comparison_solver_config is not None else self.solver_config
            )

        init_arr = (
            np.array([1.2, 0.0, -0.8, 0.0], dtype=np.float64)
            if state0 is None
            else (state0.as_array() if isinstance(state0, PhysicalState) else np.asarray(state0, dtype=np.float64).reshape(4))
        )
        self._initial_state_arr: np.ndarray = init_arr.copy()
        self._initial_time: float = float(t0)
        self._state: PhysicalState = PhysicalState.from_array(
            self._sim_time, init_arr, status=SampleStatus.SYNTHETIC
        )
        if self._comparison_params is not None:
            self._comparison_state = PhysicalState.from_array(
                self._sim_time, init_arr, status=SampleStatus.SYNTHETIC
            )

        self._record_current()

    @property
    def playback_state(self) -> PlaybackState:
        return self._playback_state

    @property
    def is_playing(self) -> bool:
        return self._playback_state == PlaybackState.PLAYING

    @property
    def is_paused(self) -> bool:
        return self._playback_state == PlaybackState.PAUSED

    @property
    def sim_time(self) -> float:
        return self._sim_time

    @property
    def wall_time_elapsed(self) -> float:
        return self._wall_time_elapsed

    @property
    def time_scale(self) -> float:
        return self._time_scale

    @property
    def state(self) -> PhysicalState:
        return PhysicalState.from_array(
            self._state.timestamp,
            self._state.as_array(),
            status=self._state.status,
            covariance=self._state.covariance,
        )

    @property
    def comparison_enabled(self) -> bool:
        return self._comparison_params is not None

    @property
    def comparison_params(self) -> PendulumParameters | None:
        return self._comparison_params

    @property
    def comparison_solver_config(self) -> SolverConfig | None:
        return self._comparison_solver_config

    @property
    def comparison_state(self) -> PhysicalState | None:
        if self._comparison_state is None:
            return None
        return PhysicalState.from_array(
            self._comparison_state.timestamp,
            self._comparison_state.as_array(),
            status=self._comparison_state.status,
            covariance=self._comparison_state.covariance,
        )

    def _compute_energy_dict(self, arr: np.ndarray, params: PendulumParameters) -> dict[str, float]:
        res = compute_energy(arr, params)
        return {k: float(v) for k, v in res.items()}

    def _record_current(self) -> None:
        arr = self._state.as_array()
        energies = self._compute_energy_dict(arr, self.params)
        comp_arr = self._comparison_state.as_array() if self._comparison_state is not None else None
        sample = ReplaySample(
            timestamp=self._sim_time,
            state=arr,
            energies=energies,
            comparison_state=comp_arr,
        )
        self.replay_buffer.append(sample, follow=True)

    def _restore_sample(self, sample: ReplaySample) -> PhysicalState:
        self._sim_time = sample.timestamp
        self._state = PhysicalState.from_array(
            sample.timestamp, sample.state, status=SampleStatus.SYNTHETIC
        )
        if sample.comparison_state is not None and self._comparison_params is not None:
            self._comparison_state = PhysicalState.from_array(
                sample.timestamp, sample.comparison_state, status=SampleStatus.SYNTHETIC
            )
        return self.state

    def play(self) -> None:
        """Start continuous playback."""
        self._playback_state = PlaybackState.PLAYING

    def pause(self) -> None:
        """Pause continuous playback (manual ``step()`` remains available)."""
        self._playback_state = PlaybackState.PAUSED

    def toggle_playback(self) -> PlaybackState:
        """Toggle between PLAYING and PAUSED and return the new state."""
        if self.is_playing:
            self.pause()
        else:
            self.play()
        return self._playback_state

    def set_time_scale(self, scale: float) -> None:
        """Set playback time scale (``1.0`` = real-time, ``<1`` slow-mo, ``>1`` fast)."""
        val = float(scale)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"time_scale must be finite and positive, got {scale}")
        self._time_scale = val

    def enable_comparison(
        self,
        comparison_params: PendulumParameters,
        comparison_solver_config: SolverConfig | None = None,
        *,
        sync_to_current: bool = True,
    ) -> None:
        """Enable side-by-side model or solver comparison mode."""
        comparison_params.validate()
        self._comparison_params = comparison_params
        self._comparison_solver_config = (
            comparison_solver_config if comparison_solver_config is not None else self.solver_config
        )
        init_arr = self._state.as_array() if sync_to_current else self._initial_state_arr
        t_init = self._sim_time if sync_to_current else self._initial_time
        self._comparison_state = PhysicalState.from_array(
            t_init, init_arr, status=SampleStatus.SYNTHETIC
        )

    def disable_comparison(self) -> None:
        """Disable model comparison mode."""
        self._comparison_params = None
        self._comparison_solver_config = None
        self._comparison_state = None

    def reset(
        self,
        state0: PhysicalState | np.ndarray | tuple[float, float, float, float] | None = None,
        *,
        params: PendulumParameters | None = None,
        solver_config: SolverConfig | None = None,
        t0: float | None = None,
        clear_replay: bool = True,
    ) -> PhysicalState:
        """Reset simulation state, physical time, and optionally replay buffer."""
        if params is not None:
            params.validate()
            self.params = params
        if solver_config is not None:
            self.solver_config = solver_config

        if state0 is not None:
            arr = (
                state0.as_array()
                if isinstance(state0, PhysicalState)
                else np.asarray(state0, dtype=np.float64).reshape(4)
            )
            self._initial_state_arr = arr.copy()
        else:
            arr = self._initial_state_arr.copy()

        if t0 is not None:
            if not math.isfinite(t0):
                raise ValueError(f"t0 must be finite, got {t0}")
            self._initial_time = float(t0)

        self._sim_time = self._initial_time
        self._wall_time_elapsed = 0.0
        self._last_step_wall_s = 0.0
        self._state = PhysicalState.from_array(
            self._sim_time, arr, status=SampleStatus.SYNTHETIC
        )
        if self._comparison_params is not None:
            self._comparison_state = PhysicalState.from_array(
                self._sim_time, arr, status=SampleStatus.SYNTHETIC
            )

        if clear_replay:
            self.replay_buffer.clear()
        self._record_current()
        return self.state

    def load_preset(self, name: str, *, solver_config: SolverConfig | None = None) -> SimulationPreset:
        """Load a named preset and reset the engine to its initial condition."""
        preset = get_preset(name)
        cfg = solver_config if solver_config is not None else SolverConfig(method=preset.recommended_solver)
        self.reset(
            preset.initial_state,
            params=preset.params,
            solver_config=cfg,
            t0=0.0,
            clear_replay=True,
        )
        return preset

    def step(self, dt: float) -> PhysicalState:
        """Advance physical simulation time by ``dt`` seconds (positive or negative).

        Always advances when called explicitly, even if ``playback_state`` is PAUSED.
        """
        step_dt = float(dt)
        if not math.isfinite(step_dt):
            raise ValueError(f"dt must be finite, got {dt}")
        if step_dt == 0.0:
            return self.state

        # If user stepped after rewinding, jump cursor to end so history remains monotonic
        if not self.replay_buffer.at_end and step_dt > 0.0:
            self.replay_buffer.jump_to_end()
            tail = self.replay_buffer.current
            if tail is not None:
                self._restore_sample(tail)

        t_start = time.perf_counter()
        t_next = self._sim_time + step_dt
        t_eval = np.array([self._sim_time, t_next], dtype=np.float64)

        traj = solve_trajectory(
            self._state.as_array(),
            (self._sim_time, t_next),
            self.params,
            config=self.solver_config,
            t_eval=t_eval,
            compute_energies=False,
        )
        self._state = PhysicalState.from_array(
            t_next, traj.states[-1], status=SampleStatus.SYNTHETIC
        )

        if self._comparison_params is not None and self._comparison_state is not None:
            comp_cfg = self._comparison_solver_config or self.solver_config
            comp_traj = solve_trajectory(
                self._comparison_state.as_array(),
                (self._sim_time, t_next),
                self._comparison_params,
                config=comp_cfg,
                t_eval=t_eval,
                compute_energies=False,
            )
            self._comparison_state = PhysicalState.from_array(
                t_next, comp_traj.states[-1], status=SampleStatus.SYNTHETIC
            )

        self._sim_time = t_next
        self._last_step_wall_s = time.perf_counter() - t_start
        self._record_current()
        return self.state

    def advance_wall_time(self, wall_dt: float) -> PhysicalState:
        """Process an elapsed real wall-time interval ``wall_dt``.

        Wall time is always accumulated separately. Physical simulation time
        advances by ``wall_dt * time_scale`` only when ``playback_state == PLAYING``.
        """
        dt_w = float(wall_dt)
        if not math.isfinite(dt_w) or dt_w < 0.0:
            raise ValueError(f"wall_dt must be finite and non-negative, got {wall_dt}")
        self._wall_time_elapsed += dt_w
        if self.is_paused or dt_w == 0.0:
            return self.state
        return self.step(dt_w * self._time_scale)

    def rewind(self) -> PhysicalState:
        """Rewind playback to the earliest sample in the replay buffer and pause."""
        self.pause()
        sample = self.replay_buffer.rewind()
        return self._restore_sample(sample)

    def step_back(self, n: int = 1) -> PhysicalState:
        """Step backward ``n`` frames in the replay buffer and pause."""
        self.pause()
        sample = self.replay_buffer.step_backward(n)
        return self._restore_sample(sample)

    def step_forward_replay(self, n: int = 1) -> PhysicalState:
        """Step forward ``n`` frames in the replay buffer."""
        sample = self.replay_buffer.step_forward(n)
        return self._restore_sample(sample)

    def seek_index(self, index: int) -> PhysicalState:
        """Seek directly to replay buffer index and restore that state."""
        self.pause()
        sample = self.replay_buffer.seek_index(index)
        return self._restore_sample(sample)

    def seek_time(self, timestamp: float) -> PhysicalState:
        """Seek to the closest sample in the replay buffer to ``timestamp``."""
        self.pause()
        sample = self.replay_buffer.seek_time(timestamp)
        return self._restore_sample(sample)

    def get_snapshot(self) -> dict[str, Any]:
        """Return a structured snapshot of current simulation and comparison state."""
        state_arr = self._state.as_array()
        energy = self._compute_energy_dict(state_arr, self.params)
        snap: dict[str, Any] = {
            "playback_state": self._playback_state.value,
            "sim_time": self._sim_time,
            "wall_time_elapsed": self._wall_time_elapsed,
            "last_step_wall_s": self._last_step_wall_s,
            "time_scale": self._time_scale,
            "state": self.state,
            "energy": energy,
            "replay_length": len(self.replay_buffer),
            "replay_cursor": self.replay_buffer.cursor,
            "comparison_enabled": self.comparison_enabled,
        }
        if self._comparison_params is not None and self._comparison_state is not None:
            comp_arr = self._comparison_state.as_array()
            comp_energy = self._compute_energy_dict(comp_arr, self._comparison_params)
            (_, (x2, y2)) = self._state.cartesian(self.params)
            (_, (cx2, cy2)) = self._comparison_state.cartesian(self._comparison_params)
            snap["comparison_state"] = self.comparison_state
            snap["comparison_energy"] = comp_energy
            snap["comparison_state_diff_norm"] = float(np.linalg.norm(comp_arr - state_arr))
            snap["comparison_tip_distance_m"] = float(math.hypot(cx2 - x2, cy2 - y2))
        return snap

"""Dual-mode coordinator separating Assimilated Twin from Open-Loop Forecast."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from chaoscam.contracts.observation import SampleStatus
from chaoscam.contracts.parameters import PendulumParameters, SolverConfig
from chaoscam.contracts.physical_state import PhysicalState
from chaoscam.core.exceptions import ForecastIntegrityError
from chaoscam.solvers.adaptive import solve_trajectory


class TwinMode(str, Enum):
    """Explicit separation between corrected digital twin and frozen forecast."""

    ASSIMILATED_TWIN = "assimilated_twin"
    OPEN_LOOP_FORECAST = "open_loop_forecast"


@dataclass(frozen=True)
class SyncEvent:
    """Audit record documenting every prediction, assimilation, freeze, or mode change."""

    timestamp: float
    mode: TwinMode
    kind: str  # "predict", "assimilate", "freeze", "reset", "mode_switch"
    correction_norm: float
    state_before: np.ndarray
    state_after: np.ndarray
    note: str = ""


@dataclass
class TwinStatus:
    """Current status summary for the dual-mode synchronization coordinator."""

    mode: TwinMode
    sim_time: float
    state: PhysicalState
    is_frozen: bool
    freeze_origin_time: float | None
    freeze_origin_state: PhysicalState | None
    last_correction_time: float | None
    last_correction_norm: float
    correction_count: int
    cumulative_correction_norm: float
    open_loop_elapsed_s: float


def _copy_state(state: PhysicalState) -> PhysicalState:
    return PhysicalState.from_array(
        state.timestamp,
        state.as_array(),
        status=state.status,
        covariance=state.covariance,
    )


class TwinSynchronizationCoordinator:
    """Coordinates an ``ASSIMILATED_TWIN`` and an isolated ``OPEN_LOOP_FORECAST``.

    Scientific Integrity Guarantee:
    - The ``ASSIMILATED_TWIN`` state is continuously updated by dynamics prediction
      and incoming measurement/filter corrections.
    - The ``OPEN_LOOP_FORECAST`` state is frozen as a deep copy at launch time and
      receives **zero** observation corrections forever.
    """

    def __init__(
        self,
        initial_state: PhysicalState,
        params: PendulumParameters,
        solver_config: SolverConfig | None = None,
        *,
        initial_mode: TwinMode = TwinMode.ASSIMILATED_TWIN,
        strict_mode: bool = True,
    ) -> None:
        params.validate()
        self.params = params
        self.solver_config = solver_config if solver_config is not None else SolverConfig()
        self.strict_mode = bool(strict_mode)

        self._mode: TwinMode = initial_mode
        self._assimilated_state: PhysicalState = _copy_state(initial_state)

        self._open_loop_state: PhysicalState | None = None
        self._open_loop_origin_state: PhysicalState | None = None
        self._open_loop_origin_time: float | None = None
        self._open_loop_params: PendulumParameters | None = None
        self._open_loop_solver_config: SolverConfig | None = None

        self._last_correction_time: float | None = None
        self._last_correction_norm: float = 0.0
        self._correction_count: int = 0
        self._cumulative_correction_norm: float = 0.0
        self._history: list[SyncEvent] = []

        if initial_mode == TwinMode.OPEN_LOOP_FORECAST:
            self.launch_open_loop_forecast(origin_state=initial_state)

    @property
    def mode(self) -> TwinMode:
        return self._mode

    @property
    def history(self) -> tuple[SyncEvent, ...]:
        """Immutable audit trail of synchronization events."""
        return tuple(self._history)

    @property
    def has_open_loop_forecast(self) -> bool:
        return self._open_loop_state is not None

    @property
    def open_loop_origin_time(self) -> float | None:
        return self._open_loop_origin_time

    def get_assimilated_state(self) -> PhysicalState:
        """Return a deep copy of the continuously corrected assimilated twin state."""
        return _copy_state(self._assimilated_state)

    def get_open_loop_state(self) -> PhysicalState | None:
        """Return a deep copy of the frozen-origin open-loop forecast state, if active."""
        if self._open_loop_state is None:
            return None
        return _copy_state(self._open_loop_state)

    def get_open_loop_origin_state(self) -> PhysicalState | None:
        """Return a deep copy of the frozen origin state of the open-loop forecast."""
        if self._open_loop_origin_state is None:
            return None
        return _copy_state(self._open_loop_origin_state)

    def get_active_state(self) -> PhysicalState:
        """Return a deep copy of the state corresponding to the current active mode."""
        if self._mode == TwinMode.OPEN_LOOP_FORECAST and self._open_loop_state is not None:
            return _copy_state(self._open_loop_state)
        return _copy_state(self._assimilated_state)

    def set_mode(self, mode: TwinMode, *, auto_freeze: bool = True) -> None:
        """Switch displayed active mode between ASSIMILATED_TWIN and OPEN_LOOP_FORECAST."""
        if not isinstance(mode, TwinMode):
            mode = TwinMode(mode)
        if mode == self._mode:
            return

        before = self.get_active_state().as_array()
        self._mode = mode
        if mode == TwinMode.OPEN_LOOP_FORECAST and self._open_loop_state is None and auto_freeze:
            self.launch_open_loop_forecast()
        after = self.get_active_state().as_array()
        self._history.append(
            SyncEvent(
                timestamp=self.get_active_state().timestamp,
                mode=self._mode,
                kind="mode_switch",
                correction_norm=0.0,
                state_before=before,
                state_after=after,
                note=f"Switched active mode to {self._mode.value}",
            )
        )

    def launch_open_loop_forecast(
        self,
        origin_state: PhysicalState | None = None,
        *,
        params: PendulumParameters | None = None,
        solver_config: SolverConfig | None = None,
        switch_mode: bool = True,
    ) -> PhysicalState:
        """Freeze a deep-copied state and launch an uncorrected open-loop forecast."""
        src = self._assimilated_state if origin_state is None else origin_state
        frozen = _copy_state(src)
        frozen.status = SampleStatus.ESTIMATED
        self._open_loop_origin_state = _copy_state(frozen)
        self._open_loop_origin_time = frozen.timestamp
        self._open_loop_state = _copy_state(frozen)
        self._open_loop_params = params if params is not None else self.params
        self._open_loop_params.validate()
        self._open_loop_solver_config = (
            solver_config if solver_config is not None else self.solver_config
        )

        if switch_mode:
            self._mode = TwinMode.OPEN_LOOP_FORECAST

        arr = frozen.as_array()
        self._history.append(
            SyncEvent(
                timestamp=frozen.timestamp,
                mode=TwinMode.OPEN_LOOP_FORECAST,
                kind="freeze",
                correction_norm=0.0,
                state_before=arr.copy(),
                state_after=arr.copy(),
                note=f"Froze open-loop forecast at t={frozen.timestamp:.6f}s",
            )
        )
        return _copy_state(self._open_loop_state)

    def clear_open_loop_forecast(self) -> None:
        """Discard the active open-loop forecast and return to ASSIMILATED_TWIN mode."""
        self._open_loop_state = None
        self._open_loop_origin_state = None
        self._open_loop_origin_time = None
        self._open_loop_params = None
        self._open_loop_solver_config = None
        self._mode = TwinMode.ASSIMILATED_TWIN

    def _integrate_single(
        self,
        state: PhysicalState,
        target_time: float,
        params: PendulumParameters,
        solver_config: SolverConfig,
    ) -> PhysicalState:
        t0 = state.timestamp
        if target_time == t0:
            return _copy_state(state)
        t_eval = np.array([t0, target_time], dtype=np.float64)
        traj = solve_trajectory(
            state.as_array(),
            (t0, target_time),
            params,
            config=solver_config,
            t_eval=t_eval,
            compute_energies=False,
        )
        return PhysicalState.from_array(
            target_time,
            traj.states[-1],
            status=state.status,
            covariance=state.covariance,
        )

    def advance_to(self, target_time: float) -> PhysicalState:
        """Advance the assimilated twin (and open-loop forecast if active) to ``target_time``."""
        t_target = float(target_time)
        if not math.isfinite(t_target):
            raise ValueError(f"target_time must be finite, got {target_time}")

        # Always advance assimilated twin independently
        before_twin = self._assimilated_state.as_array()
        self._assimilated_state = self._integrate_single(
            self._assimilated_state, t_target, self.params, self.solver_config
        )
        self._history.append(
            SyncEvent(
                timestamp=t_target,
                mode=TwinMode.ASSIMILATED_TWIN,
                kind="predict",
                correction_norm=0.0,
                state_before=before_twin,
                state_after=self._assimilated_state.as_array(),
            )
        )

        # Independently advance open-loop forecast from its own un-corrected state
        if self._open_loop_state is not None:
            before_ol = self._open_loop_state.as_array()
            ol_params = self._open_loop_params or self.params
            ol_cfg = self._open_loop_solver_config or self.solver_config
            self._open_loop_state = self._integrate_single(
                self._open_loop_state, t_target, ol_params, ol_cfg
            )
            self._history.append(
                SyncEvent(
                    timestamp=t_target,
                    mode=TwinMode.OPEN_LOOP_FORECAST,
                    kind="predict",
                    correction_norm=0.0,
                    state_before=before_ol,
                    state_after=self._open_loop_state.as_array(),
                )
            )

        return self.get_active_state()

    def assimilate(
        self,
        observed_state: PhysicalState,
        *,
        gain: float = 1.0,
        allow_background_twin_update: bool = False,
        note: str = "",
    ) -> PhysicalState:
        """Apply an observation/filter correction strictly to ``ASSIMILATED_TWIN``.

        Never touches ``OPEN_LOOP_FORECAST``. When ``strict_mode=True`` and active
        mode is ``OPEN_LOOP_FORECAST``, raises :class:`ForecastIntegrityError`
        unless ``allow_background_twin_update=True`` is explicitly requested.
        """
        if self._mode == TwinMode.OPEN_LOOP_FORECAST and self.strict_mode and not allow_background_twin_update:
            raise ForecastIntegrityError(
                "Refused to assimilate observation while active mode is OPEN_LOOP_FORECAST. "
                "Open-loop forecasts are strictly frozen with zero correction; pass "
                "allow_background_twin_update=True to update only the background ASSIMILATED_TWIN."
            )

        g = float(gain)
        if not math.isfinite(g) or g < 0.0 or g > 1.0:
            raise ValueError(f"gain must be in [0, 1], got {gain}")

        obs_arr = observed_state.as_array()
        if not np.all(np.isfinite(obs_arr)):
            raise ValueError(f"Cannot assimilate non-finite observed_state: {obs_arr}")

        # Advance twin to observation timestamp if needed before applying correction
        if observed_state.timestamp > self._assimilated_state.timestamp:
            self._assimilated_state = self._integrate_single(
                self._assimilated_state, observed_state.timestamp, self.params, self.solver_config
            )

        before = self._assimilated_state.as_array()
        corrected = before + g * (obs_arr - before)
        corr_norm = float(np.linalg.norm(corrected - before))

        cov = observed_state.covariance if g == 1.0 else self._assimilated_state.covariance
        self._assimilated_state = PhysicalState.from_array(
            observed_state.timestamp,
            corrected,
            status=SampleStatus.ESTIMATED,
            covariance=cov,
        )

        self._last_correction_time = observed_state.timestamp
        self._last_correction_norm = corr_norm
        self._correction_count += 1
        self._cumulative_correction_norm += corr_norm

        self._history.append(
            SyncEvent(
                timestamp=observed_state.timestamp,
                mode=TwinMode.ASSIMILATED_TWIN,
                kind="assimilate",
                correction_norm=corr_norm,
                state_before=before,
                state_after=corrected.copy(),
                note=note or f"gain={g:.3f}",
            )
        )
        return self.get_assimilated_state()

    def divergence_metrics(self) -> dict[str, float] | None:
        """Return divergence between ASSIMILATED_TWIN and OPEN_LOOP_FORECAST, if active."""
        if self._open_loop_state is None:
            return None
        a = self._assimilated_state.as_array()
        f = self._open_loop_state.as_array()
        diff = f - a
        _, (ax2, ay2) = self._assimilated_state.cartesian(self.params)
        _, (fx2, fy2) = self._open_loop_state.cartesian(self._open_loop_params or self.params)
        return {
            "state_l2_diff": float(np.linalg.norm(diff)),
            "angle_l2_diff_rad": float(np.linalg.norm(diff[[0, 2]])),
            "omega_l2_diff_rad_s": float(np.linalg.norm(diff[[1, 3]])),
            "tip_distance_m": float(math.hypot(fx2 - ax2, fy2 - ay2)),
            "time_diff_s": float(self._open_loop_state.timestamp - self._assimilated_state.timestamp),
        }

    def get_status(self) -> TwinStatus:
        """Return structured status snapshot for UI/diagnostics."""
        active = self.get_active_state()
        is_frozen = self._open_loop_state is not None
        elapsed = (
            float(self._open_loop_state.timestamp - self._open_loop_origin_time)
            if (self._open_loop_state is not None and self._open_loop_origin_time is not None)
            else 0.0
        )
        return TwinStatus(
            mode=self._mode,
            sim_time=active.timestamp,
            state=active,
            is_frozen=is_frozen,
            freeze_origin_time=self._open_loop_origin_time,
            freeze_origin_state=self.get_open_loop_origin_state(),
            last_correction_time=self._last_correction_time,
            last_correction_norm=self._last_correction_norm,
            correction_count=self._correction_count,
            cumulative_correction_norm=self._cumulative_correction_norm,
            open_loop_elapsed_s=elapsed,
        )

"""Bounded replay buffer with seek, step, and rewind navigation."""

from __future__ import annotations

from bisect import bisect_left
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from chaoscam.contracts.parameters import PendulumParameters
from chaoscam.contracts.physical_state import Trajectory


@dataclass
class ReplaySample:
    """Single immutable-array snapshot stored in a :class:`ReplayBuffer`."""

    timestamp: float
    state: np.ndarray  # shape (4,)
    energies: dict[str, float] | None = None
    comparison_state: np.ndarray | None = None  # optional shape (4,)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.timestamp = float(self.timestamp)
        arr = np.array(self.state, dtype=np.float64, copy=True).reshape(4)
        self.state = arr
        if self.comparison_state is not None:
            self.comparison_state = np.array(
                self.comparison_state, dtype=np.float64, copy=True
            ).reshape(4)
        if self.energies is not None:
            self.energies = {k: float(v) for k, v in self.energies.items()}


class ReplayBuffer:
    """Bounded FIFO buffer supporting random-access seek, step, and rewind."""

    def __init__(self, max_length: int = 10_000) -> None:
        if max_length < 1:
            raise ValueError(f"max_length must be >= 1, got {max_length}")
        self._max_length = int(max_length)
        self._samples: deque[ReplaySample] = deque(maxlen=self._max_length)
        self._cursor: int = -1

    @property
    def max_length(self) -> int:
        return self._max_length

    @property
    def cursor(self) -> int:
        return self._cursor

    @property
    def is_empty(self) -> bool:
        return len(self._samples) == 0

    @property
    def at_start(self) -> bool:
        return self._cursor <= 0

    @property
    def at_end(self) -> bool:
        return self.is_empty or self._cursor >= len(self._samples) - 1

    @property
    def time_range(self) -> tuple[float, float] | None:
        if self.is_empty:
            return None
        return self._samples[0].timestamp, self._samples[-1].timestamp

    @property
    def current(self) -> ReplaySample | None:
        if self.is_empty or self._cursor < 0:
            return None
        return self._samples[self._cursor]

    @property
    def latest(self) -> ReplaySample | None:
        if self.is_empty:
            return None
        return self._samples[-1]

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> ReplaySample:
        return self._samples[index]

    def append(self, sample: ReplaySample, *, follow: bool = True) -> None:
        """Append a sample to the buffer, evicting the oldest entry if full.

        When ``follow=True`` (default) and the cursor is at the end (or empty),
        the cursor advances to the newly appended sample. If the user has rewound
        to an earlier sample, ``follow=True`` preserves their viewed sample
        (decrementing its index when the oldest item is evicted).
        """
        was_at_end = self.at_end
        was_full = len(self._samples) == self._max_length
        self._samples.append(sample)

        if len(self._samples) == 1:
            self._cursor = 0
        elif follow and was_at_end:
            self._cursor = len(self._samples) - 1
        elif was_full:
            self._cursor = max(0, self._cursor - 1)

    def clear(self) -> None:
        """Remove all stored samples and reset cursor."""
        self._samples.clear()
        self._cursor = -1

    def seek_index(self, index: int, *, clamp: bool = True) -> ReplaySample:
        """Move cursor to ``index`` and return the corresponding sample."""
        if self.is_empty:
            raise IndexError("Cannot seek in an empty ReplayBuffer")
        if clamp:
            idx = max(0, min(int(index), len(self._samples) - 1))
        else:
            idx = int(index)
            if idx < 0 or idx >= len(self._samples):
                raise IndexError(f"Index {idx} out of bounds for buffer of length {len(self._samples)}")
        self._cursor = idx
        return self._samples[self._cursor]

    def seek_time(self, timestamp: float) -> ReplaySample:
        """Move cursor to the sample whose timestamp is closest to ``timestamp``."""
        if self.is_empty:
            raise IndexError("Cannot seek_time in an empty ReplayBuffer")
        target = float(timestamp)
        ts = [s.timestamp for s in self._samples]
        pos = bisect_left(ts, target)
        if pos == 0:
            self._cursor = 0
        elif pos >= len(ts):
            self._cursor = len(ts) - 1
        else:
            before_diff = abs(target - ts[pos - 1])
            after_diff = abs(ts[pos] - target)
            self._cursor = pos - 1 if before_diff <= after_diff else pos
        return self._samples[self._cursor]

    def step_forward(self, n: int = 1) -> ReplaySample:
        """Advance cursor forward by ``n`` samples (clamped to latest)."""
        if n < 0:
            return self.step_backward(-n)
        return self.seek_index(self._cursor + n, clamp=True)

    def step_backward(self, n: int = 1) -> ReplaySample:
        """Move cursor backward by ``n`` samples (clamped to index 0)."""
        if n < 0:
            return self.step_forward(-n)
        return self.seek_index(self._cursor - n, clamp=True)

    def rewind(self) -> ReplaySample:
        """Jump cursor back to the earliest stored sample."""
        return self.seek_index(0, clamp=True)

    def jump_to_end(self) -> ReplaySample:
        """Jump cursor to the most recent stored sample."""
        return self.seek_index(len(self._samples) - 1, clamp=True)

    @property
    def timestamps(self) -> np.ndarray:
        return np.array([s.timestamp for s in self._samples], dtype=np.float64)

    @property
    def states(self) -> np.ndarray:
        if self.is_empty:
            return np.empty((0, 4), dtype=np.float64)
        return np.stack([s.state for s in self._samples], axis=0)

    def to_trajectory(
        self,
        params: PendulumParameters,
        *,
        solver: str = "replay",
        label: str = "replay",
        is_synthetic: bool = True,
    ) -> Trajectory:
        """Export buffer contents as a :class:`~chaoscam.contracts.physical_state.Trajectory`."""
        ts = self.timestamps
        ys = self.states
        energies: np.ndarray | None = None
        if not self.is_empty and all(s.energies is not None and "total" in s.energies for s in self._samples):
            energies = np.array([s.energies["total"] for s in self._samples if s.energies is not None], dtype=np.float64)
        return Trajectory(
            timestamps=ts,
            states=ys,
            params=params,
            solver=solver,
            is_synthetic=is_synthetic,
            label=label,
            energies=energies,
            metadata={"cursor": self._cursor, "max_length": self._max_length},
        )

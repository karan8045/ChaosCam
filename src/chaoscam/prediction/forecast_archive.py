"""Immutable append-only archive for issued open-loop forecasts.

Guarantees that once a :class:`Forecast` is archived it cannot be overwritten,
deleted, or silently mutated. Raises :class:`ForecastIntegrityError` on any
attempted violation or checksum mismatch.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

from chaoscam.contracts.forecast import Forecast
from chaoscam.core.exceptions import ForecastIntegrityError


def _clone_forecast(forecast: Forecast) -> Forecast:
    """Return an isolated deep copy of a :class:`Forecast` with read-only arrays."""
    return Forecast.from_dict(forecast.to_dict())


def _compute_digest(forecast: Forecast) -> str:
    payload = json.dumps(forecast.to_dict(), sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


class ForecastArchive:
    """Append-only, integrity-checked archive of immutable :class:`Forecast` objects."""

    def __init__(self) -> None:
        self._records: dict[str, Forecast] = {}
        self._digests: dict[str, str] = {}
        self._order: list[str] = []

    def __len__(self) -> int:
        return len(self._order)

    def __contains__(self, forecast_id: object) -> bool:
        return forecast_id in self._records

    def __iter__(self) -> Iterator[Forecast]:
        for fid in self._order:
            yield self.get(fid)

    def __setitem__(self, key: str, value: Forecast) -> None:
        raise ForecastIntegrityError(
            "ForecastArchive is append-only; item assignment/overwrite is forbidden."
        )

    def __delitem__(self, key: str) -> None:
        raise ForecastIntegrityError(
            "ForecastArchive is append-only; deletion of archived forecasts is forbidden."
        )

    def append(self, forecast: Forecast) -> str:
        """Append a forecast to the archive. Raises on duplicate ``forecast_id``."""
        if not isinstance(forecast, Forecast):
            raise TypeError(f"Expected Forecast instance, got {type(forecast).__name__}")
        fid = forecast.forecast_id
        if fid in self._records:
            raise ForecastIntegrityError(
                f"Cannot overwrite existing archived forecast '{fid}'."
            )
        cloned = _clone_forecast(forecast)
        digest = _compute_digest(cloned)
        self._records[fid] = cloned
        self._digests[fid] = digest
        self._order.append(fid)
        return fid

    def add(self, forecast: Forecast) -> str:
        """Alias for :meth:`append`."""
        return self.append(forecast)

    def get(self, forecast_id: str) -> Forecast:
        """Return a verified defensive copy of the archived forecast."""
        if forecast_id not in self._records:
            raise KeyError(f"Forecast '{forecast_id}' not found in archive")
        stored = self._records[forecast_id]
        if _compute_digest(stored) != self._digests[forecast_id]:
            raise ForecastIntegrityError(
                f"Integrity checksum mismatch detected for archived forecast '{forecast_id}'."
            )
        return _clone_forecast(stored)

    def get_digest(self, forecast_id: str) -> str:
        """Return the SHA-256 integrity digest recorded at archive insertion."""
        if forecast_id not in self._digests:
            raise KeyError(f"Forecast '{forecast_id}' not found in archive")
        return self._digests[forecast_id]

    def verify_integrity(self) -> bool:
        """Verify SHA-256 integrity digests for every archived forecast."""
        for fid in self._order:
            if _compute_digest(self._records[fid]) != self._digests[fid]:
                raise ForecastIntegrityError(
                    f"Integrity check failed for archived forecast '{fid}'."
                )
        return True

    def clear(self) -> None:
        raise ForecastIntegrityError("ForecastArchive is immutable; clear() is forbidden.")

    def pop(self, *args, **kwargs):
        raise ForecastIntegrityError("ForecastArchive is immutable; pop() is forbidden.")

    def remove(self, *args, **kwargs):
        raise ForecastIntegrityError("ForecastArchive is immutable; remove() is forbidden.")

    def latest(self) -> Forecast | None:
        if not self._order:
            return None
        return self.get(self._order[-1])

    def by_origin_range(self, t_start: float, t_end: float) -> list[Forecast]:
        """Return verified copies of forecasts with ``t_start <= origin_time <= t_end``."""
        return [
            self.get(fid)
            for fid in self._order
            if t_start <= self._records[fid].origin_time <= t_end
        ]

    def to_list(self) -> list[Forecast]:
        """Return verified defensive copies of all archived forecasts in insertion order."""
        return [self.get(fid) for fid in self._order]

    def to_dict(self) -> dict:
        self.verify_integrity()
        return {
            "forecasts": [self._records[fid].to_dict() for fid in self._order],
            "digests": copy.deepcopy(self._digests),
        }

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load_json(cls, path: str | Path) -> ForecastArchive:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        archive = cls()
        stored_digests = data.get("digests", {})
        for rec in data.get("forecasts", []):
            fc = Forecast.from_dict(rec)
            fid = archive.append(fc)
            expected = stored_digests.get(fid)
            if expected is not None and archive.get_digest(fid) != expected:
                raise ForecastIntegrityError(
                    f"Loaded forecast '{fid}' failed stored digest verification."
                )
        return archive

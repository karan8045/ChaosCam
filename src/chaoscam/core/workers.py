"""Cancellable background task runner (pure stdlib, GUI-independent)."""

from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class CancelToken:
    """Cooperative cancellation flag."""

    _event: threading.Event = field(default_factory=threading.Event)

    def cancel(self) -> None:
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()


@dataclass
class CancellableTask:
    """Handle for a submitted background computation."""

    name: str
    future: Future[Any]
    cancel_token: CancelToken

    def cancel(self) -> None:
        self.cancel_token.cancel()
        self.future.cancel()

    @property
    def done(self) -> bool:
        return self.future.done()


class TaskRunner:
    """Bounded thread pool for non-blocking numerical/IO tasks."""

    def __init__(self, max_workers: int = 4) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="chaoscam-worker")

    def submit(self, name: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> CancellableTask:
        token = CancelToken()
        future = self._executor.submit(fn, *args, **kwargs)
        return CancellableTask(name=name, future=future, cancel_token=token)

    def shutdown(self, wait: bool = False) -> None:
        self._executor.shutdown(wait=wait)

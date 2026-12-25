"""Lightweight thread-safe publish/subscribe event bus."""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import Any, Callable

Callback = Callable[[Any], None]


class EventBus:
    """Thread-safe event bus decoupling scientific workers from UI."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._subscribers: dict[str, list[Callback]] = defaultdict(list)

    def subscribe(self, topic: str, callback: Callback) -> None:
        with self._lock:
            if callback not in self._subscribers[topic]:
                self._subscribers[topic].append(callback)

    def unsubscribe(self, topic: str, callback: Callback) -> None:
        with self._lock:
            if callback in self._subscribers[topic]:
                self._subscribers[topic].remove(callback)

    def publish(self, topic: str, payload: Any = None) -> None:
        with self._lock:
            callbacks = list(self._subscribers.get(topic, ()))
        for cb in callbacks:
            cb(payload)

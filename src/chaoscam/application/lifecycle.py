"""Application lifecycle management (logging, directories, worker pool)."""

from __future__ import annotations

import atexit
from pathlib import Path

from chaoscam.core.config import AppConfig, load_config
from chaoscam.core.events import EventBus
from chaoscam.core.logging import get_logger, setup_logging
from chaoscam.core.workers import TaskRunner

logger = get_logger("lifecycle")


class AppLifecycle:
    """Manages startup and clean teardown of shared ChaosCam resources."""

    def __init__(self, config: AppConfig | None = None, max_workers: int = 4) -> None:
        setup_logging()
        self.config = config or load_config()
        self.data_dir: Path = self.config.ensure_dirs()
        self.events = EventBus()
        self.tasks = TaskRunner(max_workers=max_workers)
        self._closed = False
        atexit.register(self.shutdown)
        logger.debug("AppLifecycle initialized (data_dir=%s)", self.data_dir)

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.tasks.shutdown(wait=False)
        logger.debug("AppLifecycle shutdown complete")

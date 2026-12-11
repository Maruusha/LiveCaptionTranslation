"""Small local logging setup for development and troubleshooting."""

from __future__ import annotations

import logging
import faulthandler
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sys

from app.core.paths import writable_directory


LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | [%(threadName)s] %(message)s"
LOG_BACKUP_COUNT = 3


def application_log_path() -> Path:
    return writable_directory() / "logs" / "application.log"


class DiagnosticFileHandler(RotatingFileHandler):
    """Keep native crash tracing attached to the current rotating log file."""

    def enable_crash_tracing(self) -> None:
        faulthandler.enable(file=self.stream, all_threads=True)

    def doRollover(self) -> None:
        faulthandler.disable()
        try:
            super().doRollover()
        finally:
            if self.stream is None:
                try:
                    self.stream = self._open()
                except OSError:
                    pass
            if self.stream is not None:
                self.enable_crash_tracing()

    def close(self) -> None:
        faulthandler.disable()
        super().close()


def configure_logging() -> Path:
    """Log to an available terminal and a bounded writable file."""
    log_file = application_log_path()

    root_logger = logging.getLogger()
    if getattr(root_logger, "_live_caption_configured", False):
        return log_file

    root_logger.setLevel(logging.INFO)
    formatter = logging.Formatter(LOG_FORMAT)

    if sys.stderr is not None:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)
    root_logger._live_caption_configured = True

    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = DiagnosticFileHandler(
            log_file, maxBytes=2 * 1024 * 1024, backupCount=LOG_BACKUP_COUNT, encoding="utf-8",
        )
    except OSError as error:
        root_logger.warning("Application log could not be opened (%s).", type(error).__name__)
        return log_file
    file_handler.setFormatter(formatter)
    file_handler.enable_crash_tracing()

    root_logger.addHandler(file_handler)
    return log_file

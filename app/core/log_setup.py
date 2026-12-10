"""Small local logging setup for development and troubleshooting."""

from __future__ import annotations

import logging
import faulthandler
from logging.handlers import RotatingFileHandler
from pathlib import Path


LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
LOG_FILE = Path(__file__).resolve().parents[2] / "logs" / "application.log"
LOG_BACKUP_COUNT = 3


class DiagnosticFileHandler(RotatingFileHandler):
    """Keep native crash tracing attached to the current rotating log file."""

    def enable_crash_tracing(self) -> None:
        faulthandler.enable(file=self.stream, all_threads=True)

    def doRollover(self) -> None:
        faulthandler.disable()
        super().doRollover()
        self.enable_crash_tracing()

    def close(self) -> None:
        faulthandler.disable()
        super().close()


def configure_logging() -> Path:
    """Log to the terminal and a bounded file inside the project."""
    log_file = LOG_FILE
    log_file.parent.mkdir(parents=True, exist_ok=True)

    root_logger = logging.getLogger()
    if getattr(root_logger, "_live_caption_configured", False):
        return log_file

    root_logger.setLevel(logging.INFO)
    formatter = logging.Formatter(LOG_FORMAT)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    file_handler = DiagnosticFileHandler(
        log_file,
        maxBytes=2 * 1024 * 1024,
        backupCount=LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.enable_crash_tracing()

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)
    root_logger._live_caption_configured = True
    return log_file


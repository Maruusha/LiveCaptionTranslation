"""Application entry point."""

from __future__ import annotations

import logging
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

# Direct execution puts app/ on the import path. Package imports need its parent.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import APP_NAME, APP_VERSION
from app.core.log_setup import configure_logging

if TYPE_CHECKING:
    from PySide6.QtWidgets import QApplication


logger = logging.getLogger(__name__)
_application_instance: QApplication | None = None


def create_application(arguments: Sequence[str] | None = None) -> QApplication:
    """Create the Qt application, or return the existing test instance."""
    from PySide6.QtWidgets import QApplication

    global _application_instance
    existing_application = QApplication.instance()
    if existing_application is not None:
        existing_application.setQuitOnLastWindowClosed(False)
        _application_instance = existing_application
        return existing_application

    application = QApplication(list(arguments) if arguments is not None else sys.argv)
    application.setApplicationName(APP_NAME)
    application.setApplicationVersion(APP_VERSION)
    application.setOrganizationName("LiveCaptionTranslation")
    # Only an accepted MainWindow close may end the process. Transient dialogs
    # closing during Stop must never make Qt quit the application.
    application.setQuitOnLastWindowClosed(False)
    _application_instance = application
    return application


def main(arguments: Sequence[str] | None = None) -> int:
    """Open the main window and run the desktop application."""
    log_file = configure_logging()
    logger.info("Application starting; log file: %s", log_file.name)
    try:
        from PySide6.QtWidgets import QMessageBox
        from app.ui.main_window import HistoryInUseError, MainWindow

        application = create_application(arguments)
    except Exception:
        logger.exception("Application components could not be initialized")
        return 1
    try:
        window = MainWindow()
    except HistoryInUseError as error:
        QMessageBox.information(None, "History already open", str(error))
        return 1
    except sqlite3.DatabaseError as error:
        logger.exception("History database could not be opened")
        QMessageBox.critical(
            None,
            "History database could not be opened",
            "The local history database is damaged or incompatible. It was "
            "not replaced. Restore a known-good backup or move the original "
            f"database aside before restarting.\n\n{error}",
        )
        return 1
    window.show()
    window.application_exit_requested.connect(application.quit)
    exit_code = application.exec()
    logger.info("Application stopped with exit code %s", exit_code)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())


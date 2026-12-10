import os
import gc
from time import monotonic, sleep

import pytest


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def isolated_test_window_lifetime(monkeypatch):
    """Keep test stores isolated and destroy windows on the GUI thread."""

    monkeypatch.setenv("LIVE_CAPTION_HISTORY_PATH", ":memory:")
    monkeypatch.setenv("LIVE_CAPTION_SETTINGS_PATH", ":memory:")
    yield

    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication
    from shiboken6 import isValid

    application = QApplication.instance()
    if application is None:
        gc.collect()
        return
    widgets = application.topLevelWidgets()
    for widget in widgets:
        if not isValid(widget):
            continue
        widget.close()
    deadline = monotonic() + 3.0
    while any(
        isValid(widget)
        and (session := getattr(widget, "_session", None)) is not None
        and (
            session.start_operation is not None
            or session.stop_operation is not None
            or session.saved_translation is not None
            or session.history_retry is not None
            or getattr(widget, "_history_operation", None) is not None
            or getattr(widget, "_waiting_for_history_close", False)
        )
        for widget in widgets
    ):
        application.processEvents()
        if monotonic() >= deadline:
            pytest.fail("A test left a background worker running")
        sleep(0.01)
    for widget in widgets:
        if isValid(widget):
            widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    application.processEvents()
    gc.collect()


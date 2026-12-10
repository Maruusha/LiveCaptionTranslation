"""A modeless reader for the live application log and its backups."""

from functools import partial
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, QSignalBlocker, QThreadPool, QTimer, Qt, Signal
from PySide6.QtGui import QCloseEvent, QFontDatabase, QShowEvent
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

from app.core.log_reader import LogPage, LogVersion, read_log_page
from app.core.log_setup import LOG_BACKUP_COUNT


class _LogRead(QObject):
    finished = Signal(int, object, object)

    def run(
        self, revision: int, path: Path, end: int | None, version: LogVersion | None, check_change: bool,
    ) -> None:
        try:
            page = read_log_page(path, end=end, previous=version, only_if_changed=check_change)
        except OSError as error:
            self.finished.emit(revision, None, error)
        else:
            self.finished.emit(revision, page, None)


class LogWindow(QWidget):
    def __init__(self, path: Path, parent: QWidget) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Application logs")
        self.resize(900, 520)
        self._file = QComboBox()
        self._file.addItem(f"Live log ({path.name})", path)
        for number in range(1, LOG_BACKUP_COUNT + 1):
            name = f"{path.name}.{number}"
            self._file.addItem(name, path.with_name(name))
        self.follow_live = QCheckBox("Follow live")
        self.follow_live.setChecked(True)
        self.older_button = QPushButton("Older")
        self.newer_button = QPushButton("Newer")
        self._status = QLabel()
        self._status.setTextFormat(Qt.TextFormat.PlainText)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.text.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        toolbar = QHBoxLayout()
        toolbar.addWidget(self._file, stretch=1)
        toolbar.addWidget(self.follow_live)
        toolbar.addWidget(self.older_button)
        toolbar.addWidget(self.newer_button)
        layout = QVBoxLayout(self)
        layout.addLayout(toolbar)
        layout.addWidget(self.text, stretch=1)
        layout.addWidget(self._status)

        self._end: int | None = None
        self._newer: list[int | None] = []
        self._page: LogPage | None = None
        self._revision = 0
        self._job: _LogRead | None = None
        self._refresh_pending = False
        self._timer = QTimer(self)
        self._timer.setInterval(1_000)
        self._timer.timeout.connect(lambda: self._request(check_change=True))
        self._file.currentIndexChanged.connect(self._select_file)
        self.follow_live.toggled.connect(self._toggle_follow)
        self.older_button.clicked.connect(self._older)
        self.newer_button.clicked.connect(self._go_newer)
        self._update_navigation()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._sync_timer()
        self._request()

    def closeEvent(self, event: QCloseEvent) -> None:
        self._timer.stop()
        self._revision += 1
        self._refresh_pending = False
        super().closeEvent(event)

    def _select_file(self, index: int) -> None:
        with QSignalBlocker(self.follow_live):
            self.follow_live.setEnabled(index == 0)
            self.follow_live.setChecked(index == 0)
        self._page = None
        self.text.clear()
        self._go_to_latest()

    def _toggle_follow(self, follow: bool) -> None:
        if follow:
            self._go_to_latest()
        else:
            self._sync_timer()
            if self._page is not None and not self._refresh_pending:
                self._revision += 1

    def _go_to_latest(self) -> None:
        self._end = None
        self._newer.clear()
        self._sync_timer()
        self._navigate()

    def _older(self) -> None:
        if self._page is None or self._page.start == 0:
            return
        self.follow_live.setChecked(False)
        self._newer.append(self._end)
        self._end = self._page.start
        self._navigate()

    def _go_newer(self) -> None:
        if self._newer:
            self._end = self._newer.pop()
            self._navigate()

    def _navigate(self) -> None:
        self._revision += 1
        self._status.setText("Loading log…")
        self._update_navigation()
        self._request()

    def _sync_timer(self) -> None:
        if self.isVisible() and self.follow_live.isChecked():
            self._timer.start()
        else:
            self._timer.stop()

    def _request(self, *, check_change: bool = False) -> None:
        if not self.isVisible():
            return
        if self._job is not None:
            self._refresh_pending |= not check_change
            return
        job = self._job = _LogRead()
        job.finished.connect(self._loaded, Qt.ConnectionType.QueuedConnection)
        read = partial(
            job.run, self._revision, self._file.currentData(), self._end,
            self._page.version if self._page is not None else None, check_change,
        )
        QThreadPool.globalInstance().start(QRunnable.create(read))
        self._update_navigation()

    def _loaded(self, revision: int, page: LogPage | None, error: OSError | None) -> None:
        self._job = None
        retry = self._refresh_pending
        self._refresh_pending = False
        if not self.isVisible():
            return
        if revision != self._revision:
            if retry:
                self._request()
            else:
                self._update_navigation()
            return
        if error is not None:
            self._status.setText("This log file is unavailable. Select another file or reopen the window to retry.")
        elif page is not None:
            if page.rotated:
                self._end = None
                self._newer.clear()
            self._page = page
            if self.text.toPlainText() != page.text:
                self.text.setPlainText(page.text)
                if self.follow_live.isChecked():
                    bar = self.text.verticalScrollBar()
                    bar.setValue(bar.maximum())
            self._status.setText(
                "Log rotated. Showing latest entries." if page.rotated else
                "This log is empty." if not page.text else ""
            )
        self._update_navigation()

    def _update_navigation(self) -> None:
        ready = self._job is None and self._page is not None
        self.older_button.setEnabled(ready and self._page.start > 0)
        self.newer_button.setEnabled(ready and bool(self._newer))

"""Coalesce history reads and return their results to the Qt thread."""

from collections.abc import Callable
from dataclasses import dataclass
import logging

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Qt, Signal

from app.history.database import HistoryDatabase


logger = logging.getLogger(__name__)


@dataclass(eq=False)
class HistoryRead:
    key: str
    query: Callable[[HistoryDatabase], object]
    ready: Callable
    use_writer: bool = False


class HistoryReader(QObject):
    idle = Signal()
    _finished = Signal(object, object, bool)

    def __init__(self, history: HistoryDatabase, parent: QObject) -> None:
        super().__init__(parent)
        self._history = history
        self._finished.connect(self._complete, Qt.ConnectionType.QueuedConnection)
        self._requests: dict[str, HistoryRead] = {}
        self._active: HistoryRead | None = None
        self._stopping = False

    def request(self, key: str, query: Callable, ready: Callable, *, use_writer: bool = False) -> None:
        if self._stopping:
            return
        self._requests[key] = HistoryRead(key, query, ready, use_writer)
        self._start_next()

    def cancel(self, key: str) -> None:
        self._requests.pop(key, None)

    def stop(self) -> bool:
        self._stopping = True
        self._requests.clear()
        return self._active is None

    def resume(self) -> None:
        self._stopping = False

    def _start_next(self) -> None:
        if self._active is None and self._requests:
            read = next(iter(self._requests.values()))
            self._active = read
            QThreadPool.globalInstance().start(QRunnable.create(lambda: self._run(read)))

    def _run(self, read: HistoryRead) -> None:
        try:
            if read.use_writer:
                result = read.query(self._history)
            else:
                with self._history.reader() as history:
                    result = read.query(history)
        except Exception:
            logger.exception("Could not read conversation history")
            self._finished.emit(read, None, False)
        else:
            self._finished.emit(read, result, True)

    def _complete(self, read: HistoryRead, result: object, ok: bool) -> None:
        # Keep the active slot reserved while the callback schedules related reads.
        try:
            if self._requests.get(read.key) is read:
                del self._requests[read.key]
                read.ready(result if ok else None)
        finally:
            self._active = None
            self._start_next()
            if self._active is None:
                self.idle.emit()

"""Chat-style presentation for completed live captions."""

from __future__ import annotations

from bisect import bisect_right
from datetime import datetime

from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid


def format_caption_text(
    *,
    original_text: str,
    source_language: str | None,
    translated_text: str | None,
    target_language: str | None,
    mode: str,
    translation_state: str = "none",
) -> str:
    """Format one caption consistently for the chat and compact overlay."""
    if mode not in {"both", "original", "translation"}:
        raise ValueError(f"Unknown caption display mode: {mode}")
    source = (source_language or "unknown").upper()
    target = (target_language or "unknown").upper()
    original_line = f"{source}: {original_text}"
    translated_line = (
        f"{target}: {translated_text}"
        if translated_text
        else {
            "pending": "Translation pending",
            "failed": "Translation failed",
            "skipped": "Translation skipped",
        }.get(translation_state, "Translation unavailable")
    )
    if mode == "original":
        return original_line
    if mode == "translation":
        return translated_line if target_language is not None else original_line
    if target_language is None and not translated_text:
        return original_line
    return f"{original_line}\n{translated_line}"


class CaptionMessageBubble(QFrame):
    """One completed caption and its optional translation."""

    remember_requested = Signal(int)

    def __init__(
        self,
        *,
        speaker: str,
        original_text: str,
        source_language: str | None,
        translated_text: str | None,
        target_language: str | None,
        timestamp: str,
        warning: bool = False,
        session_person_id: int | None = None,
        translation_state: str = "none",
        unsaved: bool = False,
        display_mode: str = "both",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.original_text = original_text
        self.source_language = source_language
        self.translated_text = translated_text
        self.target_language = target_language
        self.translation_state = translation_state
        self.session_person_id = session_person_id

        self.setObjectName("captionMessageBubble")
        self.setMaximumWidth(720)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self.set_warning(warning)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._open_context_menu)

        self.speaker_label = QLabel(speaker)
        self.speaker_label.setTextFormat(Qt.TextFormat.PlainText)
        self.speaker_label.setObjectName("captionSpeaker")
        speaker_font = self.speaker_label.font()
        speaker_font.setBold(True)
        self.speaker_label.setFont(speaker_font)

        self.time_label = QLabel(timestamp)
        self.time_label.setObjectName("captionTime")
        self.time_label.setStyleSheet("color: #667781;")

        header = QHBoxLayout()
        header.addWidget(self.speaker_label)
        header.addStretch()
        header.addWidget(self.time_label)

        self.message_label = QLabel()
        self.message_label.setTextFormat(Qt.TextFormat.PlainText)
        self.message_label.setObjectName("captionMessageText")
        self.message_label.setWordWrap(True)
        self.message_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 9)
        layout.setSpacing(5)
        layout.addLayout(header)
        layout.addWidget(self.message_label)
        if unsaved:
            save_status = QLabel("Unsaved")
            save_status.setObjectName("captionSaveStatus")
            save_status.setStyleSheet("color: #9c2c1a; font-weight: bold;")
            layout.addWidget(save_status)
        self.set_display_mode(display_mode)

    def set_warning(self, warning: bool) -> None:
        self.warning = warning
        background = "#fff3cd" if warning else "#ffffff"
        border = "#e0b84f" if warning else "#d8d8d8"
        self.setStyleSheet(
            "QFrame#captionMessageBubble {"
            f"background-color: {background};"
            f"border: 1px solid {border};"
            "border-radius: 10px;"
            "}"
        )

    def set_display_mode(self, mode: str) -> None:
        self.message_label.setText(
            format_caption_text(
                original_text=self.original_text,
                source_language=self.source_language,
                translated_text=self.translated_text,
                target_language=self.target_language,
                mode=mode,
                translation_state=self.translation_state,
            )
        )

    def _open_context_menu(self, position: QPoint) -> None:
        if self.session_person_id is None:
            return
        menu = QMenu(self)
        remember = menu.addAction("Remember or rename speaker…")
        if menu.exec(self.mapToGlobal(position)) is remember:
            self.remember_requested.emit(self.session_person_id)


class CaptionChatView(QScrollArea):
    """Scrollable caption bubbles that remain still while reading older text."""

    remember_requested = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("captionChatView")
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setMinimumHeight(240)
        self.setStyleSheet(
            "QScrollArea#captionChatView {"
            "background-color: #efeae2;"
            "border: 1px solid #d6d1ca;"
            "border-radius: 8px;"
            "}"
        )

        self._display_mode = "both"
        self._loading = False
        self._scroll_target: int | None = None
        self._scroll_anchor: tuple[QWidget, int] | None = None
        self._reload_pending = False
        self._scroll_timer = QTimer(self)
        self._scroll_timer.setSingleShot(True)
        self._scroll_timer.timeout.connect(self._apply_pending_scroll)
        self._bubbles_by_id: dict[int | str, CaptionMessageBubble] = {}
        self._event_ids: set[int] = set()
        self._rows: list[tuple[tuple[float, int, int], QWidget, CaptionMessageBubble | None]] = []
        self._content = QWidget()
        self._content.setObjectName("captionChatContent")
        self._content.setStyleSheet(
            "QWidget#captionChatContent { background-color: #efeae2; }"
        )
        self._layout = QVBoxLayout(self._content)
        self._layout.setContentsMargins(14, 14, 14, 14)
        self._layout.setSpacing(10)

        self._placeholder = QLabel("Completed captions will appear here.")
        self._placeholder.setObjectName("captionChatPlaceholder")
        self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._placeholder.setStyleSheet("color: #667781; padding: 24px;")
        self._layout.addWidget(self._placeholder)
        # Keep short chats at the top without constraining the wrapped height of long chats.
        self._layout.addStretch()
        self.setWidget(self._content)

    @property
    def messages(self) -> tuple[CaptionMessageBubble, ...]:
        return tuple(bubble for _, _, bubble in self._rows if bubble is not None)

    def add_message(
        self,
        *,
        original_text: str,
        source_language: str | None,
        translated_text: str | None = None,
        target_language: str | None = None,
        speaker: str = "Speaker",
        timestamp: str | None = None,
        warning: bool = False,
        session_person_id: int | None = None,
        message_id: int | None = None,
        translation_state: str = "none",
        save_key: str | None = None,
        timeline_time: float | None = None,
    ) -> CaptionMessageBubble:
        bubble_key = message_id if message_id is not None else save_key
        if bubble_key is not None and bubble_key in self._bubbles_by_id:
            return self._bubbles_by_id[bubble_key]
        was_at_bottom = self.is_at_bottom()
        self._placeholder.hide()

        bubble = CaptionMessageBubble(
            speaker=speaker,
            original_text=original_text,
            source_language=source_language,
            translated_text=translated_text,
            target_language=target_language,
            timestamp=timestamp or datetime.now().strftime("%H:%M:%S"),
            warning=warning,
            session_person_id=session_person_id,
            translation_state=translation_state,
            unsaved=save_key is not None,
            display_mode=self._display_mode,
        )
        bubble.setProperty("historyMessageId", message_id)
        bubble.remember_requested.connect(self.remember_requested.emit)

        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addWidget(bubble)
        row_layout.addStretch()
        time = datetime.now().timestamp() if timeline_time is None else timeline_time
        self._insert_timeline_row((time, 1, message_id or 0), row, bubble)
        if bubble_key is not None:
            self._bubbles_by_id[bubble_key] = bubble

        if was_at_bottom and not self._loading:
            self._schedule_scroll_to_bottom()
        return bubble

    def update_translation(
        self, message_id: int, text: str | None, state: str, warning: bool
    ) -> None:
        bubble = self._bubbles_by_id.get(message_id)
        if bubble is None:
            return
        was_at_bottom = self.is_at_bottom()
        bubble.translated_text = text
        bubble.translation_state = state
        if bubble.warning != warning:
            bubble.set_warning(warning)
        bubble.set_display_mode(self._display_mode)
        if was_at_bottom and not self._loading and not self._reload_pending:
            self._schedule_scroll_to_bottom()

    def update_speaker(
        self, message_id: int, speaker: str, session_person_id: int | None
    ) -> None:
        bubble = self._bubbles_by_id.get(message_id)
        if bubble is not None:
            bubble.speaker_label.setText(speaker)
            bubble.session_person_id = session_person_id

    def add_event(
        self, text: str, timestamp: str = "", *, timeline_key: tuple[float, int] | None = None,
        event_id: int | None = None,
    ) -> QLabel | None:
        """Add a centered saved-session event such as Pause or Resume."""

        if event_id is not None:
            if event_id in self._event_ids:
                return None
            self._event_ids.add(event_id)
        was_at_bottom = self.is_at_bottom()
        self._placeholder.hide()
        label = QLabel(f"{text}  ·  {timestamp}" if timestamp else text)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setObjectName("conversationEvent")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setStyleSheet(
            "color: #667781; background: #f0f2f5; border-radius: 9px; "
            "padding: 4px 10px;"
        )
        time, priority = timeline_key or (datetime.now().timestamp(), 2)
        self._insert_timeline_row((time, priority, event_id or 0), label)
        self._layout.setAlignment(label, Qt.AlignmentFlag.AlignHCenter)
        if was_at_bottom and not self._loading:
            self._schedule_scroll_to_bottom()
        return label

    def _insert_timeline_row(
        self, key: tuple[float, int, int], row: QWidget, bubble: CaptionMessageBubble | None = None
    ) -> None:
        index = len(self._rows)
        if self._rows and self._rows[-1][0] > key:
            index = bisect_right(self._rows, key, key=lambda entry: entry[0])
        self._layout.insertWidget(index + 1, row)
        self._rows.insert(index, (key, row, bubble))

    def _schedule_scroll_to_bottom(self) -> None:
        self._scroll_target = None
        self._scroll_anchor = None
        self._scroll_timer.start(0)

    def begin_reload(self) -> None:
        """Avoid a deferred auto-scroll for every saved message being rebuilt."""
        self._loading = True
        self.clear_messages()

    def begin_insert(self) -> None:
        self._loading = True
        self._scroll_timer.stop()

    def cancel_auto_scroll(self) -> None:
        if not self._reload_pending:
            self._scroll_timer.stop()

    def finish_reload(self, scroll_position: int | None = None, *, anchor=None) -> None:
        self._loading = False
        self._reload_pending = True
        self._scroll_target = scroll_position
        self._scroll_anchor = anchor
        self._scroll_timer.start(0)

    def _apply_pending_scroll(self) -> None:
        if self._reload_pending:
            self._reload_pending = False
            self._layout.activate()
            self._content.adjustSize()
        scrollbar = self.verticalScrollBar()
        anchor, self._scroll_anchor = self._scroll_anchor, None
        if anchor is not None:
            row, offset = anchor
            if isValid(row) and row.isVisibleTo(self._content):
                scrollbar.setValue(row.y() + min(offset, row.height() - 1))
                return
        scrollbar.setValue(
            scrollbar.maximum() if self._scroll_target is None else self._scroll_target
        )

    def set_display_mode(self, mode: str) -> None:
        if mode not in {"both", "original", "translation"}:
            raise ValueError(f"Unknown caption display mode: {mode}")
        if mode == self._display_mode:
            return
        preserve_position = bool(self._rows) and not (self._loading or self._reload_pending)
        anchor = self.reading_anchor() if preserve_position and not self.is_at_bottom() else None
        position = self.verticalScrollBar().value() if anchor is not None else None
        self._display_mode = mode
        for _, _, bubble in self._rows:
            if bubble is not None:
                bubble.set_display_mode(mode)
        if preserve_position:
            self.finish_reload(position, anchor=anchor)

    def clear_messages(self) -> None:
        self._scroll_timer.stop()
        self._reload_pending = False
        self._scroll_anchor = None
        for _, row, _ in self._rows:
            self._layout.removeWidget(row)
            row.hide()
            row.deleteLater()
        self._rows.clear()
        self._bubbles_by_id.clear()
        self._event_ids.clear()
        self._placeholder.show()

    def _visible_row_index(self) -> int:
        top = self.verticalScrollBar().value()
        return bisect_right(self._rows, top - 1, key=lambda entry: entry[1].geometry().bottom())

    def visible_message_ids(self) -> tuple[int, ...]:
        bottom = self.verticalScrollBar().value() + self.viewport().height()
        index = self._visible_row_index()
        visible = []
        while index < len(self._rows):
            _, row, bubble = self._rows[index]
            if row.y() >= bottom:
                break
            message_id = bubble.property("historyMessageId") if bubble is not None else None
            if message_id is not None:
                visible.append(message_id)
            index += 1
        return tuple(visible)

    def reading_anchor(self):
        index = self._visible_row_index()
        if index < len(self._rows):
            row = self._rows[index][1]
            return row, self.verticalScrollBar().value() - row.y()
        return None

    def message_anchor(self, message_id: int):
        bubble = self._bubbles_by_id.get(message_id)
        return (bubble.parentWidget(), 0) if bubble is not None else None

    def discard_saved_drafts(self, pending_keys: set[str]) -> None:
        for key in tuple(self._bubbles_by_id):
            if isinstance(key, str) and key not in pending_keys:
                bubble = self._bubbles_by_id.pop(key)
                row = bubble.parentWidget()
                self._rows = [entry for entry in self._rows if entry[1] is not row]
                self._layout.removeWidget(row)
                row.hide()
                row.deleteLater()

    def has_message(self, message_id: int) -> bool:
        return message_id in self._bubbles_by_id

    def message_id_bounds(self) -> tuple[int, int] | None:
        ids = [key for key in self._bubbles_by_id if isinstance(key, int)]
        return (min(ids), max(ids)) if ids else None

    def is_at_bottom(self) -> bool:
        bar = self.verticalScrollBar()
        return bar.value() >= bar.maximum() - 4

    def scroll_to_bottom(self) -> None:
        """Move the conversation view to its newest message."""
        if not isValid(self):
            return
        scrollbar = self.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())


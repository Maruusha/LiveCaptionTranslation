"""Left-side list of live and saved caption conversations."""

from __future__ import annotations

from datetime import datetime

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.history.database import HistorySession, MessageMatch


LIVE_ITEM_KEY = "live"
MESSAGE_MATCH_ROLE = Qt.ItemDataRole.UserRole + 1


def message_result_item(match: MessageMatch, *, show_title: bool) -> QListWidgetItem:
    try:
        timestamp = datetime.fromisoformat(match.timestamp).astimezone().strftime("%d %b %Y %H:%M:%S")
    except ValueError:
        timestamp = match.timestamp
    snippet = " ".join(match.snippet.split())
    preview = f"{snippet[:117]}…" if len(snippet) > 120 else snippet
    heading = f"{match.title}  ·  {timestamp}" if show_title else timestamp
    item = QListWidgetItem(f"{heading}\n{preview}")
    item.setToolTip(snippet)
    item.setData(MESSAGE_MATCH_ROLE, match)
    return item


class ConversationSidebar(QWidget):
    """Compact conversation list similar to a normal chat application."""

    live_selected = Signal()
    session_selected = Signal(int)
    search_changed = Signal(str)
    message_selected = Signal(object)
    rename_requested = Signal(int)
    delete_requested = Signal(int)
    delete_all_requested = Signal()
    maintenance_requested = Signal()
    backup_requested = Signal()
    restore_requested = Signal()
    hide_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("conversationSidebar")
        self.setMinimumWidth(230)
        self.setMaximumWidth(320)
        self._loading = False

        heading = QLabel("Conversations")
        heading.setObjectName("conversationSidebarHeading")
        heading_font = heading.font()
        heading_font.setPointSize(14)
        heading_font.setBold(True)
        heading.setFont(heading_font)
        self.hide_button = QPushButton("Hide")
        self.hide_button.setObjectName("hideConversationsButton")
        self.hide_button.setAccessibleName("Hide conversations")
        self.hide_button.setToolTip("Hide conversations")
        self.hide_button.clicked.connect(self.hide_requested.emit)
        heading_layout = QHBoxLayout()
        heading_layout.addWidget(heading, stretch=1)
        heading_layout.addWidget(self.hide_button)

        self.search_edit = QLineEdit()
        self.search_edit.setObjectName("conversationSearch")
        self.search_edit.setPlaceholderText("Search conversations and messages")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.textChanged.connect(self.search_changed.emit)

        self.database_warning = QLabel()
        self.database_warning.setObjectName("historyDatabaseWarning")
        self.database_warning.setWordWrap(True)
        self.database_warning.setStyleSheet(
            "color: #8a3b12; background: #fff3cd; border: 1px solid #f0c36d; "
            "border-radius: 6px; padding: 6px;"
        )
        self.database_warning.hide()

        self.list_widget = QListWidget()
        self.list_widget.setObjectName("conversationList")
        self.list_widget.setWordWrap(True)
        self.list_widget.setSpacing(3)
        self.list_widget.setStyleSheet(
            "QListWidget#conversationList {"
            "background: #ffffff; border: 1px solid #d6d1ca; border-radius: 8px;"
            "}"
            "QListWidget#conversationList::item {"
            "padding: 10px; border-bottom: 1px solid #eeeeee;"
            "}"
            "QListWidget#conversationList::item:selected {"
            "background: #d9fdd3; color: #111111;"
            "}"
        )
        self.list_widget.currentItemChanged.connect(self._selection_changed)
        self.list_widget.itemClicked.connect(self._open_message)
        self.list_widget.itemActivated.connect(self._open_message)
        self.list_widget.setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu
        )
        self.list_widget.customContextMenuRequested.connect(
            self._open_context_menu
        )

        self.rename_button = QPushButton("Rename")
        self.rename_button.setObjectName("renameConversationButton")
        self.rename_button.clicked.connect(self._request_rename)
        self.delete_button = QPushButton("Delete")
        self.delete_button.setObjectName("deleteConversationButton")
        self.delete_button.clicked.connect(self._request_delete)
        selected_actions = QHBoxLayout()
        selected_actions.setSpacing(6)
        selected_actions.addWidget(self.rename_button)
        selected_actions.addWidget(self.delete_button)

        self.delete_all_button = QPushButton("Delete all")
        self.delete_all_button.setObjectName("deleteAllHistoryButton")
        self.delete_all_button.clicked.connect(self.delete_all_requested.emit)
        self.maintenance_button = QPushButton("Maintain")
        self.maintenance_button.setObjectName("maintainHistoryButton")
        self.maintenance_button.setToolTip(
            "Check the history database and reclaim unused space."
        )
        self.maintenance_button.clicked.connect(self.maintenance_requested.emit)
        database_actions = QHBoxLayout()
        database_actions.setSpacing(6)
        database_actions.addWidget(self.delete_all_button)
        database_actions.addWidget(self.maintenance_button)

        self.backup_button = QPushButton("Back up…")
        self.backup_button.clicked.connect(self.backup_requested.emit)
        self.restore_button = QPushButton("Restore copy…")
        self.restore_button.clicked.connect(self.restore_requested.emit)
        copy_actions = QHBoxLayout()
        copy_actions.setSpacing(6)
        copy_actions.addWidget(self.backup_button)
        copy_actions.addWidget(self.restore_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addLayout(heading_layout)
        layout.addWidget(self.search_edit)
        layout.addWidget(self.database_warning)
        layout.addWidget(self.list_widget, stretch=1)
        layout.addLayout(selected_actions)
        layout.addLayout(database_actions)
        layout.addLayout(copy_actions)
        self._update_action_buttons()

    def set_database_warning(self, message: str | None) -> None:
        self.database_warning.setText(message or "")
        self.database_warning.setVisible(bool(message))

    def set_sessions(
        self,
        sessions: list[HistorySession],
        *,
        show_live: bool,
        live_status: str = "Listening now",
        selected_key: str | int | None = None,
        has_saved_sessions: bool | None = None,
        matches: list[MessageMatch] | None = None,
    ) -> None:
        self._loading = True
        self.list_widget.clear()
        if show_live:
            live_item = QListWidgetItem(f"Live conversation\n{live_status}")
            live_item.setData(Qt.ItemDataRole.UserRole, LIVE_ITEM_KEY)
            self.list_widget.addItem(live_item)

        if matches is not None and sessions:
            self._add_heading("Conversations")
        previous_group = ""
        for session in sessions:
            group = self._date_group(session.started_at)
            if matches is None and group != previous_group:
                self._add_heading(group)
                previous_group = group
            status = session.status.capitalize()
            preview = " ".join(session.preview.split())
            if len(preview) > 46:
                preview = f"{preview[:43]}…"
            text = (
                f"{session.title}    {self._display_time(session.started_at)}\n"
                f"{preview}  ·  {status}"
            )
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, session.id)
            item.setToolTip(session.title)
            self.list_widget.addItem(item)

        if matches:
            self._add_heading("Messages")
            for match in matches:
                self.list_widget.addItem(message_result_item(match, show_title=True))
        elif matches is not None and not sessions and not show_live:
            self._add_heading("No matches")

        self._select_key(selected_key, fallback=matches is None)
        self._loading = False
        self.delete_all_button.setEnabled(
            bool(sessions)
            if has_saved_sessions is None
            else has_saved_sessions
        )
        self._update_action_buttons()

    def selected_key(self) -> str | int | None:
        item = self.list_widget.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None

    def select_session(self, session_id: int) -> None:
        self._select_key(session_id)

    def _add_heading(self, text: str) -> None:
        item = QListWidgetItem(text)
        item.setFlags(Qt.ItemFlag.NoItemFlags)
        font = item.font()
        font.setBold(True)
        item.setFont(font)
        self.list_widget.addItem(item)

    def _open_message(self, item: QListWidgetItem) -> None:
        match = item.data(MESSAGE_MATCH_ROLE)
        if isinstance(match, MessageMatch):
            self.message_selected.emit(match)

    def _select_key(self, key: str | int | None, *, fallback: bool = True) -> None:
        if key is not None:
            for row in range(self.list_widget.count()):
                item = self.list_widget.item(row)
                if item.data(Qt.ItemDataRole.UserRole) == key:
                    self.list_widget.setCurrentItem(item)
                    return
        if fallback:
            for row in range(self.list_widget.count()):
                item = self.list_widget.item(row)
                if item.data(Qt.ItemDataRole.UserRole) is not None:
                    self.list_widget.setCurrentItem(item)
                    return

    def _selection_changed(
        self,
        current: QListWidgetItem | None,
        _previous: QListWidgetItem | None,
    ) -> None:
        if self._loading or current is None:
            return
        self._update_action_buttons()
        key = current.data(Qt.ItemDataRole.UserRole)
        if key == LIVE_ITEM_KEY:
            self.live_selected.emit()
        elif isinstance(key, int):
            self.session_selected.emit(key)

    def _request_rename(self) -> None:
        key = self.selected_key()
        if isinstance(key, int):
            self.rename_requested.emit(key)

    def _request_delete(self) -> None:
        key = self.selected_key()
        if isinstance(key, int):
            self.delete_requested.emit(key)

    def _update_action_buttons(self) -> None:
        saved_session_selected = isinstance(self.selected_key(), int)
        self.rename_button.setEnabled(saved_session_selected)
        self.delete_button.setEnabled(saved_session_selected)

    def _open_context_menu(self, position: QPoint) -> None:
        item = self.list_widget.itemAt(position)
        if item is None:
            return
        key = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(key, int):
            return
        self.list_widget.setCurrentItem(item)
        menu = QMenu(self)
        rename_action = menu.addAction("Rename conversation")
        delete_action = menu.addAction("Delete conversation")
        chosen = menu.exec(self.list_widget.mapToGlobal(position))
        if chosen is rename_action:
            self.rename_requested.emit(key)
        elif chosen is delete_action:
            self.delete_requested.emit(key)

    @staticmethod
    def _display_time(timestamp: str) -> str:
        try:
            value = datetime.fromisoformat(timestamp)
        except ValueError:
            return timestamp
        now = datetime.now().astimezone()
        if value.astimezone().date() == now.date():
            return value.astimezone().strftime("%H:%M")
        return value.astimezone().strftime("%d %b")

    @staticmethod
    def _date_group(timestamp: str) -> str:
        try:
            value = datetime.fromisoformat(timestamp).astimezone().date()
        except ValueError:
            return "Older"
        today = datetime.now().astimezone().date()
        days_ago = (today - value).days
        if days_ago <= 0:
            return "Today"
        if days_ago == 1:
            return "Yesterday"
        return "Older"


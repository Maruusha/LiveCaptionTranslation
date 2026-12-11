"""Main desktop window for the application shell."""

from collections import OrderedDict
from collections.abc import Callable
from datetime import datetime
from functools import partial
import logging
from pathlib import Path
import sqlite3
from unicodedata import normalize

import numpy as np
from PySide6.QtCore import QLockFile, QSettings, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QFont, QResizeEvent
from PySide6.QtMultimedia import QMediaDevices
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLayout,
    QInputDialog,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from app import APP_NAME
from app.audio.devices import (
    AudioDevice,
    DeviceDiscoveryError,
    list_input_devices,
    refresh_input_devices,
)
from app.audio.microphone import MicrophoneLevelMonitor
from app.audio.pipeline import CaptureSource, MicrophoneCaptureError
from app.audio.loopback import (
    LoopbackCaptureMonitor,
    LoopbackStartError,
    OutputAudioDevice,
    list_output_devices,
    refresh_output_devices,
)
from app.core.log_setup import application_log_path
from app.core.performance import CaptureMetrics, PerformanceReport, format_mebibytes
from app.core.session import (
    CAPTION_VIEW_BATCH,
    ActiveCapture,
    CaptionAdded,
    CaptionHistoryRefresh,
    CaptionSpeakerChanged,
    CaptionTranslated,
    CaptureEnded,
    CapturePreparing,
    CaptureStart,
    CaptureStarted,
    CaptureStop,
    CaptureStopping,
    ChangedMessageIds,
    SavedTranslationRun,
    SessionEvent,
    SessionNotice,
    SessionService,
    StopRequest,
)
from app.core.state import CaptureControls, RuntimeState, WorkerFailure
from app.history.database import (
    DatabaseMaintenanceResult, HistoryDatabase, HistoryEvent, HistoryMessage, HistorySession,
    MessageMatch, PersonVoiceSignature,
    TimelineKey, TimelinePage,
    configured_history_path,
)
from app.speech.recognition import RecognitionStats
from app.speakers.diarization import person_index
from app.speakers.identification import (
    SPEAKER_MODEL_NAME,
    SPEAKER_MODEL_VERSION,
    RememberedSpeakerProfile,
    SessionSpeakerProfile,
    SpeakerIdentificationStats,
)
from app.speech.vad import (
    SpeechEvent,
    SpeechSegment,
    VoiceActivityStats,
)
from app.translation.translator import TranslationResult, TranslationStats
from app.ui.caption_overlay import CaptionOverlay
from app.ui.chat_view import CaptionChatView
from app.ui.finishing_dialog import FinishingCaptionsDialog
from app.ui.history_sidebar import (
    ConversationSidebar, LIVE_ITEM_KEY, MESSAGE_MATCH_ROLE, message_result_item,
)
from app.ui.history_reader import HistoryReader
from app.ui.log_window import LogWindow
from app.ui.overlay_settings import (
    OverlaySettingsDialog,
    SettingsBackend,
    create_interface_settings,
    load_overlay_appearance,
    load_overlay_geometry,
    save_overlay_appearance,
    save_overlay_geometry,
    stored_bool,
    stored_int,
)
from app.ui.people_dialog import RememberedPeopleDialog
from app.ui.performance_window import PerformanceWindow


MonitorFactory = Callable[
    [
        int | tuple[int, ...],
        Callable[[float], None],
        Callable[[str], None],
        Callable[[SpeechEvent], None],
        Callable[[SpeechSegment], None],
        Callable[[TranslationResult], None],
        str | None,
        float,
        float,
    ],
    MicrophoneLevelMonitor,
]
LoopbackMonitorFactory = Callable[
    [
        OutputAudioDevice,
        Callable[[float], None],
        Callable[[str], None],
        Callable[[SpeechEvent], None],
        Callable[[SpeechSegment], None],
        Callable[[TranslationResult], None],
        str | None,
        float,
        float,
    ],
    LoopbackCaptureMonitor,
]

logger = logging.getLogger(__name__)
HISTORY_PAGE_SIZE = 64
HISTORY_PAGE_CACHE_SIZE = 12
SIDEBAR_PAGE_SIZE = 80
HISTORY_SEARCH_DELAY_MS = 250


class HistoryInUseError(RuntimeError):
    """Another application instance owns the history database."""


class _PerformanceDetails(QScrollArea):
    """Reserve room for wrapped stats and scroll when the window is too short."""

    def __init__(self, summary: QLabel) -> None:
        super().__init__()
        self._summary = summary
        summary.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.setWidget(summary)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMinimumHeight(summary.fontMetrics().height())

    def sizeHint(self) -> QSize:
        hint = super().sizeHint()
        # Reserve scrollbar width so an extra wrapped line can fit as the panel grows.
        width = self.maximumViewportSize().width() - self.verticalScrollBar().sizeHint().width()
        hint.setHeight(self._summary.heightForWidth(max(1, width)))
        return hint

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if event.oldSize().width() != event.size().width():
            self.updateGeometry()

    def set_summary(self, text: str) -> None:
        if self._summary.text() != text:
            self._summary.setText(text)
            self.updateGeometry()


class MainWindow(QMainWindow):
    """Application shell for local microphone captions and translation."""

    microphone_level_received = Signal(float)
    microphone_warning_received = Signal(str)
    worker_failure_received = Signal(object, object)
    capture_start_finished = Signal(object)
    speech_event_received = Signal(object)
    speech_segment_received = Signal(object)
    caption_received = Signal(object)
    queued_captions_ready = Signal()
    history_retry_finished = Signal(int)
    saved_translation_updated = Signal(int, int, object, str, bool)
    saved_translation_finished = Signal(object, int, int, bool)
    application_exit_requested = Signal()

    def __init__(
        self,
        device_provider: Callable[[], list[AudioDevice]] | None = None,
        monitor_factory: MonitorFactory | None = None,
        connected_name_provider: Callable[[], set[str]] | None = None,
        output_device_provider: Callable[[], list[OutputAudioDevice]] | None = None,
        loopback_monitor_factory: LoopbackMonitorFactory | None = None,
        history_database: HistoryDatabase | None = None,
        interface_settings: SettingsBackend | None = None,
    ) -> None:
        super().__init__()
        self._owns_history = history_database is None
        path = configured_history_path() if history_database is None else history_database.path
        self._history_lock: QLockFile | None = None
        if path and path != ":memory:":
            database_path = Path(path).resolve()
            try:
                database_path.parent.mkdir(parents=True, exist_ok=True)
            except OSError as error:
                raise sqlite3.OperationalError(str(error)) from error
            lock = QLockFile(f"{database_path}.lock")
            lock.setStaleLockTime(0)
            if not lock.tryLock(0):
                if lock.error() == QLockFile.LockError.LockFailedError:
                    raise HistoryInUseError("Another instance is using this conversation history.")
                raise sqlite3.OperationalError(f"Could not lock the history file {database_path}")
            self._history_lock = lock
        history = history_database
        try:
            if history is None:
                history = HistoryDatabase()
            recovered_sessions = history.recover_interrupted_sessions()
        except Exception:
            if self._owns_history and history is not None:
                history.close()
            if self._history_lock is not None:
                self._history_lock.unlock()
            raise
        self._history = history
        self._close_completed = False
        self._close_after_history_retry = False
        self._unsaved_close_dialog: QMessageBox | None = None
        self._discard_history_on_close = False
        self._performance_metrics: CaptureMetrics | None = None
        self._performance_window: PerformanceWindow | None = None
        self._log_window: LogWindow | None = None
        self._interface_settings = interface_settings or create_interface_settings()
        if recovered_sessions:
            logger.info(
                "Recovered %d interrupted caption session(s)",
                recovered_sessions,
            )
        self._viewing_history_session_id: int | None = None
        self._showing_live_conversation = False
        self._live_has_audio_gaps = False
        self._overlay_caption_time: float | None = None
        self._history_reader = HistoryReader(self._history, self)
        self._history_operation: str | None = None
        self._close_after_history_operation = False
        self._waiting_for_history_close = False
        self._history_reader.idle.connect(self._finish_close_after_history)
        self._timeline_session_id: int | None = None
        self._timeline_pending = False
        self._older_timeline: TimelineKey | None = None
        self._newer_timeline: TimelineKey | None = None
        self._timeline_cache: OrderedDict[tuple[int, TimelineKey | None], TimelinePage] = OrderedDict()
        self._view_revision = 0
        self._sidebar_revision = 0
        self._sidebar_rows: list[HistorySession] = []
        self._sidebar_before: tuple[str, int] | None = None
        self._sidebar_matches: list[MessageMatch] = []
        self._sidebar_match_before: TimelineKey | None = None
        self._sidebar_pending = False
        self._sidebar_has_saved_sessions = False
        self._caption_refreshes: dict[int, CaptionHistoryRefresh] = {}
        self._checked_caption_ids: dict[int, set[int]] = {}
        self._caption_refresh_timer = QTimer(self)
        self._caption_refresh_timer.setSingleShot(True)
        self._caption_refresh_timer.timeout.connect(self._read_changed_captions)
        self._caption_updates_pending = False
        self._caption_updates_revision = 0
        self._overlay_session_id: int | None = None
        self._history_search_text = ""
        self._history_search_timer = QTimer(self)
        self._history_search_timer.setSingleShot(True)
        self._history_search_timer.setInterval(HISTORY_SEARCH_DELAY_MS)
        self._history_search_timer.timeout.connect(self._run_conversation_search)
        self._chat_search_before: TimelineKey | None = None
        self._chat_search_timer = QTimer(self)
        self._chat_search_timer.setSingleShot(True)
        self._chat_search_timer.setInterval(HISTORY_SEARCH_DELAY_MS)
        self._chat_search_timer.timeout.connect(self._run_chat_search)
        self._device_provider = device_provider or list_input_devices
        self._refresh_device_provider = device_provider or refresh_input_devices
        self._monitor_factory = monitor_factory or MicrophoneLevelMonitor
        self._output_device_provider = output_device_provider or list_output_devices
        self._refresh_output_device_provider = (
            output_device_provider or refresh_output_devices
        )
        self._loopback_monitor_factory = (
            loopback_monitor_factory or LoopbackCaptureMonitor
        )
        self._connected_name_provider = (
            connected_name_provider or self._qt_connected_microphone_names
        )
        self._device_refresh_pending = False
        self._outputs_loaded = False
        self._completed_speech_chunks = 0
        self._finishing_dialog: FinishingCaptionsDialog | None = None
        self._session = SessionService(
            self._history,
            self._present_session_event,
            self.capture_start_finished.emit,
            self.worker_failure_received.emit,
            self.queued_captions_ready.emit,
        )

        self.microphone_level_received.connect(self._set_microphone_level)
        self.microphone_warning_received.connect(self._show_microphone_warning)
        self.worker_failure_received.connect(
            self._show_worker_failure, Qt.ConnectionType.QueuedConnection
        )
        self.capture_start_finished.connect(
            self._finish_capture_start, Qt.ConnectionType.QueuedConnection
        )
        self.speech_event_received.connect(self._show_speech_event)
        self.speech_segment_received.connect(self._show_speech_segment)
        self.caption_received.connect(self._show_caption)
        self.queued_captions_ready.connect(
            self._drain_queued_captions, Qt.ConnectionType.QueuedConnection
        )
        self.history_retry_finished.connect(
            self._finish_history_retry, Qt.ConnectionType.QueuedConnection
        )
        self.saved_translation_updated.connect(
            self._update_visible_translation, Qt.ConnectionType.QueuedConnection
        )
        self.saved_translation_finished.connect(
            self._finish_saved_translation, Qt.ConnectionType.QueuedConnection
        )

        self._media_devices = QMediaDevices(self)
        input_refresh = QTimer(self, singleShot=True, interval=150)
        input_refresh.timeout.connect(self._handle_connected_microphones_changed)
        self._media_devices.audioInputsChanged.connect(input_refresh.start)
        output_refresh = QTimer(self, singleShot=True, interval=150)
        output_refresh.timeout.connect(self._handle_connected_outputs_changed)
        self._media_devices.audioOutputsChanged.connect(output_refresh.start)

        self.setObjectName("mainWindow")
        self.setWindowTitle(APP_NAME)
        self.setMinimumSize(900, 640)
        self.resize(1050, 760)

        title = QLabel(APP_NAME)
        title.setObjectName("applicationTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)

        title_font = QFont(title.font())
        title_font.setPointSize(18)
        title_font.setBold(True)
        title.setFont(title_font)

        message = QLabel("Choose where the live speech will come from.")
        message.setObjectName("welcomeMessage")
        message.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.microphone_source_button = QRadioButton("Microphone")
        self.microphone_source_button.setObjectName("microphoneSourceButton")
        self.computer_audio_source_button = QRadioButton("Computer audio")
        self.computer_audio_source_button.setObjectName("computerAudioSourceButton")
        self.microphone_source_button.setChecked(True)
        self.source_button_group = QButtonGroup(self)
        self.source_button_group.addButton(self.microphone_source_button)
        self.source_button_group.addButton(self.computer_audio_source_button)
        self.source_button_group.buttonToggled.connect(self._handle_source_changed)

        source_layout = QHBoxLayout()
        source_layout.addWidget(QLabel("Audio source:"))
        source_layout.addWidget(self.microphone_source_button)
        source_layout.addWidget(self.computer_audio_source_button)
        source_layout.addStretch()

        self.microphone_selector = QComboBox()
        self.microphone_selector.setObjectName("microphoneSelector")
        self.microphone_selector.setMinimumWidth(360)

        self.output_selector = QComboBox()
        self.output_selector.setObjectName("computerAudioSelector")
        self.output_selector.setMinimumWidth(360)
        self.output_selector.addItem("Select Computer audio to load devices")
        self.output_selector.setEnabled(False)
        self.output_selector.setVisible(False)

        self.refresh_devices_button = QPushButton("Refresh")
        self.refresh_devices_button.setObjectName("refreshMicrophonesButton")
        self.refresh_devices_button.clicked.connect(self.refresh_selected_devices)

        selector_layout = QHBoxLayout()
        selector_layout.addWidget(self.microphone_selector, stretch=1)
        selector_layout.addWidget(self.output_selector, stretch=1)
        selector_layout.addWidget(self.refresh_devices_button)

        self.device_status = QLabel()
        self.device_status.setTextFormat(Qt.TextFormat.PlainText)
        self.device_status.setObjectName("microphoneStatus")
        self.device_status.setWordWrap(True)

        self.input_level = QProgressBar()
        self.input_level.setObjectName("microphoneInputLevel")
        self.input_level.setRange(0, 100)
        self.input_level.setValue(0)
        self.input_level.setFormat("Input level: %p%")

        self.speech_status = QLabel("Speech detection: stopped")
        self.speech_status.setObjectName("speechDetectionStatus")

        self.speech_turn_status = QLabel("Completed speech chunks: 0")
        self.speech_turn_status.setObjectName("speechTurnStatus")
        self.caption_queue_status = QLabel()
        self.caption_queue_status.setObjectName("captionQueueStatus")
        self.caption_queue_status.setToolTip(
            "Speech chunks waiting for Whisper, including older chunks kept for later."
        )
        self.translation_queue_status = QLabel()
        self.translation_queue_status.setObjectName("translationQueueStatus")
        self.translation_queue_status.setToolTip("Captions waiting for live translation.")
        self._show_processing_queues()

        self.language_selector = QComboBox()
        self.language_selector.setObjectName("speechLanguageSelector")
        self.language_selector.addItem("Automatic", userData=None)
        self.language_selector.addItem("French", userData="fr")
        self.language_selector.addItem("English", userData="en")
        self.language_selector.setToolTip(
            "Automatic uses French or English after five confident detections in a row "
            "and checks the language again regularly."
        )

        self.caption_view_selector = QComboBox()
        self.caption_view_selector.setObjectName("captionViewSelector")
        self.caption_view_selector.addItem("Original and translation", userData="both")
        self.caption_view_selector.addItem("Original only", userData="original")
        self.caption_view_selector.addItem("Translation only", userData="translation")

        language_layout = QHBoxLayout()
        language_layout.addWidget(QLabel("Spoken language:"))
        language_layout.addWidget(self.language_selector, stretch=1)

        caption_view_layout = QHBoxLayout()
        caption_view_layout.addWidget(QLabel("Caption view:"))
        caption_view_layout.addWidget(self.caption_view_selector, stretch=1)

        self.speech_sensitivity_slider = QSlider(Qt.Orientation.Horizontal)
        self.speech_sensitivity_slider.setObjectName("speechSensitivitySlider")
        self.speech_sensitivity_slider.setRange(1, 9)
        self.speech_sensitivity_slider.setValue(5)
        self.speech_sensitivity_slider.setTickInterval(1)
        self.speech_sensitivity_slider.setTickPosition(
            QSlider.TickPosition.TicksBelow
        )
        self.speech_sensitivity_slider.setToolTip(
            "Higher sensitivity accepts quieter speech but may accept more noise."
        )
        self.speech_sensitivity_label = QLabel()
        self.speech_sensitivity_label.setObjectName("speechSensitivityLabel")
        self.speech_sensitivity_slider.valueChanged.connect(
            self._update_speech_sensitivity_label
        )
        self._update_speech_sensitivity_label()

        sensitivity_layout = QHBoxLayout()
        sensitivity_layout.addWidget(self.speech_sensitivity_label)
        sensitivity_layout.addWidget(self.speech_sensitivity_slider, stretch=1)

        self.speaker_identification_checkbox = QCheckBox(
            "Detect speakers (right-click a message to remember)"
        )
        self.speaker_identification_checkbox.setObjectName(
            "speakerIdentificationCheckbox"
        )
        self.speaker_identification_checkbox.setToolTip(
            "Uses additional CPU. Voice signatures stay session-only unless "
            "you explicitly remember a speaker from a message bubble."
        )
        self.speaker_identification_checkbox.toggled.connect(
            self._render_capture_controls
        )
        self.speaker_match_slider = QSlider(Qt.Orientation.Horizontal)
        self.speaker_match_slider.setObjectName("speakerMatchSlider")
        self.speaker_match_slider.setRange(1, 9)
        self.speaker_match_slider.setValue(5)
        self.speaker_match_slider.setTickInterval(1)
        self.speaker_match_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.speaker_match_slider.setToolTip(
            "Stricter matching reduces wrong remembered names but may miss "
            "the same person more often."
        )
        self.speaker_match_label = QLabel()
        self.speaker_match_slider.valueChanged.connect(
            self._update_speaker_match_label
        )
        self._update_speaker_match_label()
        speaker_match_layout = QHBoxLayout()
        speaker_match_layout.addWidget(self.speaker_match_label)
        speaker_match_layout.addWidget(self.speaker_match_slider, stretch=1)

        self.speech_chunk_duration_slider = QSlider(
            Qt.Orientation.Horizontal
        )
        self.speech_chunk_duration_slider.setObjectName(
            "speechChunkDurationSlider"
        )
        self.speech_chunk_duration_slider.setRange(5, 60)
        self.speech_chunk_duration_slider.setSingleStep(5)
        self.speech_chunk_duration_slider.setPageStep(5)
        self.speech_chunk_duration_slider.setTickInterval(5)
        self.speech_chunk_duration_slider.setTickPosition(
            QSlider.TickPosition.TicksBelow
        )
        self.speech_chunk_duration_slider.setValue(30)
        self.speech_chunk_duration_slider.setToolTip(
            "Maximum length of uninterrupted speech. Silence can end a chunk earlier."
        )
        self.speech_chunk_duration_label = QLabel()
        self.speech_chunk_duration_label.setObjectName(
            "speechChunkDurationLabel"
        )
        self.speech_chunk_duration_slider.valueChanged.connect(
            self._update_speech_chunk_duration_label
        )
        self._update_speech_chunk_duration_label()

        chunk_duration_layout = QHBoxLayout()
        chunk_duration_layout.addWidget(self.speech_chunk_duration_label)
        chunk_duration_layout.addWidget(
            self.speech_chunk_duration_slider,
            stretch=1,
        )

        self.start_stop_button = QPushButton("Start microphone")
        self.start_stop_button.setObjectName("startStopMicrophoneButton")
        self.start_stop_button.setMinimumHeight(48)
        self.start_stop_button.clicked.connect(self.toggle_microphone)
        self.pause_resume_button = QPushButton("Pause")
        self.pause_resume_button.setObjectName("pauseResumeButton")
        self.pause_resume_button.setMinimumHeight(48)
        self.pause_resume_button.setVisible(False)
        self.pause_resume_button.clicked.connect(self._toggle_pause_resume)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setObjectName("stopCaptureButton")
        self.stop_button.setMinimumHeight(48)
        self.stop_button.setVisible(False)
        self.stop_button.clicked.connect(self._stop_session)

        live_control_layout = QHBoxLayout()
        live_control_layout.setSpacing(8)
        live_control_layout.addWidget(self.start_stop_button, stretch=1)
        live_control_layout.addWidget(self.pause_resume_button, stretch=1)
        live_control_layout.addWidget(self.stop_button, stretch=1)

        self.microphone_group = QGroupBox("Live audio")
        self.microphone_group.setObjectName("liveAudioGroup")
        microphone_layout = QVBoxLayout()
        microphone_layout.setContentsMargins(12, 18, 12, 12)
        microphone_layout.setSpacing(5)
        microphone_layout.addLayout(source_layout)
        microphone_layout.addLayout(language_layout)
        microphone_layout.addLayout(caption_view_layout)
        microphone_layout.addLayout(selector_layout)
        microphone_layout.addWidget(self.device_status)
        microphone_layout.addWidget(self.input_level)
        speech_summary_layout = QHBoxLayout()
        speech_summary_layout.addWidget(self.speech_status)
        speech_summary_layout.addStretch()
        speech_summary_layout.addWidget(self.speech_turn_status)
        microphone_layout.addLayout(speech_summary_layout)
        microphone_layout.addWidget(self.caption_queue_status)
        microphone_layout.addWidget(self.translation_queue_status)
        microphone_layout.addLayout(live_control_layout)
        self.microphone_group.setLayout(microphone_layout)
        self.microphone_group.setMinimumHeight(
            self.microphone_group.minimumSizeHint().height()
        )

        self.caption_chat = CaptionChatView()
        self.caption_chat.verticalScrollBar().valueChanged.connect(self._chat_position_changed)
        self.caption_chat.verticalScrollBar().rangeChanged.connect(self._schedule_visible_caption_refresh)
        self.caption_chat.remember_requested.connect(self._remember_speaker)
        self.caption_overlay = CaptionOverlay(self)
        self.caption_overlay.apply_appearance(
            load_overlay_appearance(self._interface_settings)
        )
        overlay_geometry = load_overlay_geometry(self._interface_settings)
        if overlay_geometry is not None:
            self.caption_overlay.restoreGeometry(overlay_geometry)
        self.caption_overlay.hidden_by_user.connect(
            self._handle_overlay_hidden_by_user
        )
        self.caption_view_selector.currentIndexChanged.connect(
            self._update_caption_display_mode
        )
        self.overlay_toggle_button = QPushButton("Show overlay")
        self.overlay_toggle_button.setObjectName("overlayToggleButton")
        self.overlay_toggle_button.setCheckable(True)
        self.overlay_toggle_button.toggled.connect(self._toggle_caption_overlay)
        self.overlay_settings_button = QPushButton("Overlay settings")
        self.overlay_settings_button.setObjectName("overlaySettingsButton")
        self.overlay_settings_button.clicked.connect(self._open_overlay_settings)
        self.remembered_people_button = QPushButton("Remembered people")
        self.remembered_people_button.setObjectName("rememberedPeopleButton")
        self.remembered_people_button.clicked.connect(
            self._open_remembered_people
        )
        self.to_bottom_button = QPushButton("To bottom")
        self.to_bottom_button.setObjectName("toBottomButton")
        self.to_bottom_button.clicked.connect(self._show_latest_captions)
        self.refresh_chat_button = QPushButton("Refresh chat")
        self.refresh_chat_button.setObjectName("refreshChatButton")
        self.refresh_chat_button.setToolTip(
            "Reload this chat and update the conversation list"
        )
        self.refresh_chat_button.clicked.connect(self._refresh_conversations_by_user)
        self.show_conversations_button = QPushButton("Show conversations")
        self.show_conversations_button.setObjectName("showConversationsButton")
        self.show_conversations_button.clicked.connect(
            lambda: self._set_conversation_sidebar_visible(True)
        )
        self.show_conversations_button.hide()

        chat_actions = QHBoxLayout()
        chat_actions.addWidget(self.show_conversations_button)
        chat_actions.addWidget(self.overlay_toggle_button)
        chat_actions.addWidget(self.overlay_settings_button)
        chat_actions.addWidget(self.remembered_people_button)
        chat_actions.addStretch()
        chat_actions.addWidget(self.refresh_chat_button)
        chat_actions.addWidget(self.to_bottom_button)

        self.chat_group = QGroupBox("Live conversation")
        chat_layout = QVBoxLayout(self.chat_group)
        chat_layout.addLayout(chat_actions)
        self.search_chat_button = QPushButton("Search this chat")
        self.search_chat_button.setCheckable(True)
        self.search_chat_button.setEnabled(False)
        self.search_chat_button.toggled.connect(self._toggle_chat_search)
        self.finish_pending_translations_button = QPushButton(
            "Finish pending translate captions"
        )
        self.finish_pending_translations_button.setObjectName(
            "finishPendingTranslationsButton"
        )
        self.finish_pending_translations_button.clicked.connect(
            self._start_saved_translation
        )
        self.finish_pending_translations_button.hide()
        chat_tools = QHBoxLayout()
        chat_tools.addWidget(self.search_chat_button)
        chat_tools.addWidget(self.finish_pending_translations_button)
        chat_tools.addStretch()
        chat_layout.addLayout(chat_tools)
        self._chat_search_panel = QWidget()
        search_layout = QVBoxLayout(self._chat_search_panel)
        search_layout.setContentsMargins(0, 0, 0, 0)
        self.chat_search_edit = QLineEdit()
        self.chat_search_edit.setPlaceholderText("Search captions and translations in this chat")
        self.chat_search_edit.setClearButtonEnabled(True)
        self.chat_search_edit.textChanged.connect(self._chat_search_changed)
        self.chat_search_results = QListWidget()
        self.chat_search_results.setWordWrap(True)
        self.chat_search_results.setMaximumHeight(150)
        self.chat_search_results.hide()
        self.chat_search_results.itemClicked.connect(self._open_chat_search_item)
        self.chat_search_results.itemActivated.connect(self._open_chat_search_item)
        self._chat_search_more = QPushButton("More results")
        self._chat_search_more.clicked.connect(lambda: self._run_chat_search(more=True))
        self._chat_search_more.hide()
        search_layout.addWidget(self.chat_search_edit)
        search_layout.addWidget(self.chat_search_results)
        search_layout.addWidget(self._chat_search_more, alignment=Qt.AlignmentFlag.AlignLeft)
        self._chat_search_panel.hide()
        chat_layout.addWidget(self._chat_search_panel)
        self.history_save_status = QLabel()
        self.history_save_status.setWordWrap(True)
        self.history_save_status.hide()
        chat_layout.addWidget(self.history_save_status)
        self.retry_history_button = QPushButton("Retry saving history")
        self.retry_history_button.clicked.connect(self._start_history_retry)
        self.retry_history_button.hide()
        chat_layout.addWidget(self.retry_history_button, alignment=Qt.AlignmentFlag.AlignLeft)
        chat_layout.addWidget(self.caption_chat, stretch=1)

        self.conversation_sidebar = ConversationSidebar()
        self.conversation_sidebar.message_selected.connect(self._open_message_match)
        self.conversation_sidebar.hide_requested.connect(
            lambda: self._set_conversation_sidebar_visible(False)
        )
        self.conversation_sidebar.list_widget.verticalScrollBar().valueChanged.connect(self._load_older_sidebar)
        self.conversation_sidebar.live_selected.connect(
            self._show_live_conversation
        )
        self.conversation_sidebar.session_selected.connect(
            self._show_saved_conversation
        )
        self.conversation_sidebar.search_changed.connect(
            self._search_conversations
        )
        self.conversation_sidebar.rename_requested.connect(
            self._rename_conversation
        )
        self.conversation_sidebar.delete_requested.connect(
            self._delete_conversation
        )
        self.conversation_sidebar.delete_all_requested.connect(
            self._delete_all_conversations
        )
        self.conversation_sidebar.maintenance_requested.connect(
            self._maintain_history_database
        )
        self.conversation_sidebar.backup_requested.connect(self._backup_history)
        self.conversation_sidebar.restore_requested.connect(self._restore_history_copy)
        self.conversation_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.conversation_splitter.setObjectName("conversationSplitter")
        self.conversation_splitter.setChildrenCollapsible(False)
        self.conversation_splitter.addWidget(self.conversation_sidebar)
        self.conversation_splitter.addWidget(self.chat_group)
        self.conversation_splitter.setStretchFactor(0, 0)
        self.conversation_splitter.setStretchFactor(1, 1)
        self.conversation_splitter.setSizes([260, 790])
        self._expanded_sidebar_width = 260

        self.performance_view_selector = QComboBox()
        self.performance_view_selector.setObjectName("performanceViewSelector")
        self.performance_view_selector.addItem("Simple stats")
        self.performance_view_selector.addItem("Graphs and detailed metrics")
        self.performance_view_selector.currentIndexChanged.connect(self._select_performance_view)
        self.open_logs_button = QPushButton("Open logs")
        self.open_logs_button.clicked.connect(self._open_log_window)

        self.performance_summary = QLabel("No capture measured yet.")
        self.performance_summary.setObjectName("performanceSummary")
        self.performance_summary.setWordWrap(True)
        self._performance_details = _PerformanceDetails(self.performance_summary)

        performance_selector_layout = QHBoxLayout()
        performance_selector_layout.addWidget(QLabel("View:"))
        performance_selector_layout.addWidget(
            self.performance_view_selector,
            stretch=1,
        )
        performance_selector_layout.addWidget(self.open_logs_button)

        performance_group = QGroupBox("Processing settings and performance")
        performance_layout = QVBoxLayout()
        performance_layout.addLayout(chunk_duration_layout)
        performance_layout.addLayout(sensitivity_layout)
        performance_layout.addWidget(self.speaker_identification_checkbox)
        performance_layout.addLayout(speaker_match_layout)
        performance_layout.addLayout(performance_selector_layout)
        performance_layout.addWidget(self._performance_details)
        performance_layout.addStretch()
        performance_group.setLayout(performance_layout)

        self._performance_timer = QTimer(self)
        self._performance_timer.setInterval(1_000)
        self._performance_timer.timeout.connect(self._update_performance_stats)

        self._stop_poll_timer = QTimer(self)
        self._stop_poll_timer.setInterval(200)
        self._stop_poll_timer.timeout.connect(self._poll_microphone_stop)

        panels_layout = QHBoxLayout()
        panels_layout.setSpacing(16)
        panels_layout.addWidget(
            self.microphone_group,
            stretch=3,
            alignment=Qt.AlignmentFlag.AlignTop,
        )
        panels_layout.addWidget(
            performance_group,
            stretch=2,
            alignment=Qt.AlignmentFlag.AlignTop,
        )

        layout = QVBoxLayout()
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(12)
        layout.addWidget(title)
        layout.addWidget(message)
        layout.addSpacing(4)
        layout.addLayout(panels_layout)
        layout.addWidget(self.conversation_splitter, stretch=1)
        layout.setSizeConstraints(
            QLayout.SizeConstraint.SetNoConstraint, QLayout.SizeConstraint.SetMinimumSize
        )

        content = QWidget()
        content.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        content.setLayout(layout)
        window_scroll = QScrollArea()
        window_scroll.setObjectName("mainContentScrollArea")
        window_scroll.setFrameShape(QFrame.Shape.NoFrame)
        window_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        window_scroll.setWidgetResizable(True)
        window_scroll.setWidget(content)
        self.setCentralWidget(window_scroll)

        self.refresh_microphones()
        self._restore_interface_settings()
        self._restore_device_selections()
        self._settings_save_timer = QTimer(self, singleShot=True, interval=250)
        self._settings_save_timer.timeout.connect(self._save_interface_settings)
        for changed in (
            self.caption_view_selector.currentIndexChanged,
            self.language_selector.currentIndexChanged,
            self.microphone_selector.activated,
            self.output_selector.activated,
            self.computer_audio_source_button.toggled,
            self.speech_chunk_duration_slider.valueChanged,
            self.speech_sensitivity_slider.valueChanged,
            self.speaker_identification_checkbox.toggled,
            self.speaker_match_slider.valueChanged,
            self.overlay_toggle_button.toggled,
            self.conversation_splitter.splitterMoved,
            self.conversation_sidebar.hide_button.clicked,
            self.show_conversations_button.clicked,
        ):
            changed.connect(self._schedule_interface_settings_save)
        self._render_capture_controls()
        self._refresh_conversation_sidebar()
        if self._history.startup_integrity != ("ok",):
            details = "; ".join(self._history.startup_integrity)
            logger.error("History database integrity warning: %s", details)
            self.conversation_sidebar.set_database_warning(
                "History database problem detected. The original database was "
                "kept. Open Maintain for details."
            )
            self.statusBar().showMessage("History database needs attention")

    @property
    def runtime_state(self) -> RuntimeState:
        """Return the current processing state for UI and diagnostics."""
        return self._session.state

    def _capture_controls(self) -> CaptureControls:
        device_available = (
            isinstance(self.output_selector.currentData(), OutputAudioDevice)
            if self.computer_audio_source_button.isChecked()
            else isinstance(self.microphone_selector.currentData(), AudioDevice)
        )
        return self._session.controls(device_available=device_available)

    def _render_capture_controls(self) -> None:
        controls = self._capture_controls()
        state = controls.state
        configurable = controls.can_configure
        computer_audio = self.computer_audio_source_button.isChecked()
        for widget in (
            self.microphone_source_button,
            self.computer_audio_source_button,
            self.language_selector,
            self.speech_chunk_duration_slider,
            self.speech_sensitivity_slider,
            self.speaker_identification_checkbox,
            self.refresh_devices_button,
        ):
            widget.setEnabled(configurable)
        self.microphone_selector.setVisible(not computer_audio)
        self.output_selector.setVisible(computer_audio)
        self.microphone_selector.setEnabled(controls.can_start and not computer_audio)
        self.output_selector.setEnabled(controls.can_start and computer_audio)
        self.speaker_match_slider.setEnabled(
            configurable and self.speaker_identification_checkbox.isChecked()
        )
        self.remembered_people_button.setEnabled(controls.can_manage_people)

        self.start_stop_button.setText(
            "Start computer audio" if computer_audio else "Start microphone"
        )
        self.start_stop_button.setVisible(configurable)
        self.start_stop_button.setEnabled(controls.can_start)
        self.pause_resume_button.setVisible(
            state in {RuntimeState.LIVE, RuntimeState.PAUSING, RuntimeState.PAUSED, RuntimeState.RESUMING}
            or (state is RuntimeState.STOPPING and self._session.history_session_id is not None)
        )
        self.pause_resume_button.setEnabled(controls.can_pause_or_resume)
        pause_text = {
            RuntimeState.PAUSING: "Pausing…",
            RuntimeState.PAUSED: "Resume",
            RuntimeState.RESUMING: "Resume",
        }.get(state, "Pause")
        self.pause_resume_button.setText(pause_text)
        self.stop_button.setVisible(not configurable)
        self.stop_button.setEnabled(controls.can_stop)
        stop_text = {
            RuntimeState.STARTING: "Cancel",
            RuntimeState.STOPPING: "Stopping…",
            RuntimeState.ERROR: "Retry Stop",
        }.get(state, "Stop")
        self.stop_button.setText("Cancelling…" if controls.cancelling else stop_text)
        self._render_saved_translation_button()
        self._render_history_retry()

    def _render_capture_state(self) -> None:
        status = {
            RuntimeState.STARTING: "preparing…",
            RuntimeState.RESUMING: "preparing…",
            RuntimeState.LIVE: "listening…",
            RuntimeState.PAUSING: "pausing capture…",
            RuntimeState.PAUSED: "paused",
            RuntimeState.STOPPING: "finishing captions…",
        }.get(self.runtime_state, "stopped")
        self.speech_status.setText(f"Speech detection: {status}")

    def _refresh_conversation_sidebar(
        self, selected_key: str | int | None = None, *,
        reload_selected: bool = False, sidebar_position: int | None = None,
    ) -> None:
        self._history_search_timer.stop()
        self._sidebar_revision += 1
        self._sidebar_before = None
        self._sidebar_match_before = None
        if selected_key is None:
            selected_key = self.conversation_sidebar.selected_key()
            if selected_key is None:
                selected_key = LIVE_ITEM_KEY if self._showing_live_conversation else self._viewing_history_session_id
        self._request_sidebar_page(
            selected_key,
            reload_selected=reload_selected, sidebar_position=sidebar_position,
        )

    def _request_sidebar_page(
        self, selected: str | int | None, *, older: bool = False,
        reload_selected: bool = False, sidebar_position: int | None = None,
    ) -> None:
        before = self._sidebar_before if older else None
        match_before = self._sidebar_match_before if older else None
        search = self._history_search_text
        active_id = self._session.history_session_id
        selection_at_request = self._viewing_history_session_id
        revision = self._sidebar_revision
        limit = max(SIDEBAR_PAGE_SIZE, len(self._sidebar_rows)) if reload_selected else SIDEBAR_PAGE_SIZE
        self._sidebar_pending = True

        def query(history):
            rows = history.list_sessions(
                search, before=before, limit=limit + 1, excluding=active_id, titles_only=True,
            ) if not older or before is not None else []
            next_page = None
            if len(rows) > limit:
                rows.pop()
                next_page = (rows[-1].started_at, rows[-1].id)
            pinned = []
            if not older and isinstance(selected, int) and all(row.id != selected for row in rows):
                pinned = history.list_sessions(search, only_id=selected, excluding=active_id, titles_only=True)
            has_saved = any(row.status in {"completed", "incomplete"} for row in rows + pinned)
            if not has_saved and (search or next_page):
                has_saved = history.has_closed_sessions(excluding=active_id)
            matches = history.search_messages(search, before=match_before, limit=SIDEBAR_PAGE_SIZE + 1) if (
                search and (not older or match_before is not None)
            ) else []
            next_match = None
            if len(matches) > SIDEBAR_PAGE_SIZE:
                matches.pop()
                next_match = matches[-1].key
            return rows, pinned, next_page, has_saved, matches, next_match

        def ready(result):
            try:
                if revision != self._sidebar_revision:
                    return
                if result is None:
                    self.statusBar().showMessage("Could not load conversations. Try Refresh.")
                    return
                rows, pinned, self._sidebar_before, has_saved, matches, self._sidebar_match_before = result
                if older:
                    sessions = {row.id: row for row in self._sidebar_rows}
                    sessions.update((row.id, row) for row in rows)
                    self._sidebar_rows = sorted(
                        sessions.values(), key=lambda row: (row.started_at, row.id), reverse=True
                    )
                    has_saved = has_saved or self._sidebar_has_saved_sessions
                    self._sidebar_matches.extend(matches)
                else:
                    self._sidebar_rows = rows + pinned
                    self._sidebar_matches = matches
                self._sidebar_has_saved_sessions = has_saved
                current = self.conversation_sidebar.selected_key()
                preferred = current if selection_at_request != self._viewing_history_session_id else selected
                self._render_sidebar_rows(preferred)
                if sidebar_position is not None:
                    self.conversation_sidebar.list_widget.verticalScrollBar().setValue(sidebar_position)
                if search:
                    if self._viewing_history_session_id is None and self._timeline_session_id is not None:
                        if active_id is not None:
                            self._show_live_conversation()
                        else:
                            self._show_selected_conversation()
                    elif reload_selected and self._viewing_history_session_id is not None:
                        self._load_history_messages(
                            self._viewing_history_session_id,
                            scroll_position=self.caption_chat.verticalScrollBar().value(),
                        )
                else:
                    self._sync_sidebar_selection(reload_selected and current == preferred)
            finally:
                self._sidebar_pending = False

        self._history_reader.request("sidebar", query, ready)

    def _render_sidebar_rows(self, selected: str | int | None) -> None:
        active_id = self._session.history_session_id
        searching = bool(self._history_search_text)
        self.conversation_sidebar.set_sessions(
            [row for row in self._sidebar_rows if row.id != active_id],
            show_live=active_id is not None and not searching,
            live_status=("Paused" if self.runtime_state in
                         {RuntimeState.PAUSING, RuntimeState.PAUSED} else "Listening now"),
            selected_key=selected,
            has_saved_sessions=self._sidebar_has_saved_sessions,
            matches=self._sidebar_matches if searching else None,
        )

    def _load_older_sidebar(self, position: int) -> None:
        bar = self.conversation_sidebar.list_widget.verticalScrollBar()
        if (
            (self._sidebar_before is not None or self._sidebar_match_before is not None)
            and not self._sidebar_pending and position == bar.maximum()
        ):
            self._request_sidebar_page(
                self.conversation_sidebar.selected_key(), older=True, sidebar_position=position,
            )

    def _sync_sidebar_selection(self, reload_selected: bool) -> None:
        selected = self.conversation_sidebar.selected_key()
        if selected == LIVE_ITEM_KEY and self._showing_live_conversation:
            if reload_selected:
                self._show_live_conversation(scroll_position=self.caption_chat.verticalScrollBar().value())
        elif isinstance(selected, int) and selected == self._viewing_history_session_id:
            self._set_saved_conversation_title(selected)
            if reload_selected:
                self._load_history_messages(selected, scroll_position=self.caption_chat.verticalScrollBar().value())
        else:
            self._show_selected_conversation()

    def _show_live_conversation(self, *, scroll_position: int | None = None) -> None:
        session_id = self._session.history_session_id
        if session_id is None:
            return
        self._showing_live_conversation = True
        self._viewing_history_session_id = session_id
        self.chat_group.setTitle(
            "Live conversation · Paused"
            if self.runtime_state is RuntimeState.PAUSED
            else "Live conversation"
        )
        self._load_history_messages(session_id, scroll_position=scroll_position)

    def _set_saved_conversation_title(self, session_id: int) -> None:
        for session in self._sidebar_rows:
            if session.id == session_id:
                self.chat_group.setTitle(f"{session.title} · {session.status.capitalize()}")
                return

    def _show_saved_conversation(
        self, session_id: int, *, scroll_position: int | None = None
    ) -> None:
        self._showing_live_conversation = False
        self._viewing_history_session_id = session_id
        self._set_saved_conversation_title(session_id)
        self._load_history_messages(session_id, scroll_position=scroll_position)

    def _invalidate_history_pages(self, session_id: int | None) -> None:
        if session_id == self._viewing_history_session_id:
            self._view_revision += 1
        for key in tuple(self._timeline_cache):
            if key[0] == session_id:
                del self._timeline_cache[key]

    def _load_history_messages(
        self, session_id: int, *, scroll_position: int | None = None, latest: bool = False,
    ) -> None:
        changed_chat = self._timeline_session_id != session_id
        if changed_chat:
            self._reset_chat_search()
            self._refresh_saved_performance()
        self.search_chat_button.setEnabled(True)
        replacing = changed_chat or latest
        if replacing:
            self.caption_chat.clear_messages()
            self._older_timeline = None
            self._newer_timeline = None
            self._timeline_session_id = session_id
        else:
            bounds = self.caption_chat.message_id_bounds()
            if bounds is not None:
                self._refresh_live_captions_from_history(CaptionHistoryRefresh(
                    session_id, changes=ChangedMessageIds(*bounds, exact=None)
                ))
            else:
                self._invalidate_history_pages(session_id)
            if self._newer_timeline is not None:
                return
        self._read_timeline_page(
            session_id, before=None, scroll_position=scroll_position, replacing=replacing,
        )

    def _read_timeline_page(
        self, session_id: int, *, before: TimelineKey | None,
        replacing: bool = False, scroll_position: int | None = None,
        after: TimelineKey | None = None, match: MessageMatch | None = None,
    ) -> None:
        key = (session_id, before)
        cacheable = after is None and match is None
        revision = self._view_revision
        self._timeline_pending = True
        limit = HISTORY_PAGE_SIZE
        self._history_reader.cancel("timeline")

        def ready(page: TimelinePage | None) -> None:
            if session_id != self._viewing_history_session_id:
                self._timeline_pending = False
                return
            if page is None:
                self._timeline_pending = False
                self.statusBar().showMessage("Could not load captions. Try Refresh.")
                return
            fresh = revision == self._view_revision
            if fresh and cacheable:
                self._timeline_cache[key] = page
                self._timeline_cache.move_to_end(key)
                if len(self._timeline_cache) > HISTORY_PAGE_CACHE_SIZE:
                    self._timeline_cache.popitem(last=False)
            bar = self.caption_chat.verticalScrollBar()
            preserve = before is not None or after is not None or scroll_position is not None or not self.caption_chat.is_at_bottom()
            anchor = self.caption_chat.reading_anchor() if preserve and not replacing else None
            if match is not None:
                self.caption_chat.begin_reload()
            else:
                self.caption_chat.begin_insert()
            unsaved = {
                caption.save_key: caption for caption in self._session.unsaved_captions(session_id)
            }
            fetched = set()
            self.caption_chat.discard_saved_drafts(set(unsaved))
            for (timestamp, priority, entry_id), entry in page.entries:
                if isinstance(entry, HistoryEvent):
                    self.caption_chat.add_event(
                        self._history_event_label(entry), self._history_message_time(timestamp),
                        timeline_key=(self._history_sort_time(timestamp), priority), event_id=entry_id,
                    )
                else:
                    fetched.add(entry.id)
                    unsaved.pop(entry.live_chunk_key, None)
                    if fresh or not self.caption_chat.has_message(entry.id):
                        self._append_history_message(entry)
                    if not fresh:
                        self._mark_caption_dirty(session_id, entry.id)
            pending = self._caption_refreshes.get(session_id)
            if fresh and pending is not None:
                pending.changes.discard_exact(fetched)
                pending.added.discard_exact(fetched)
                if pending.changes.exact is None:
                    self._checked_caption_ids.setdefault(session_id, set()).update(fetched)
            if replacing or before is not None:
                self._older_timeline = page.older
            if replacing or after is not None:
                self._newer_timeline = page.newer
            if self._newer_timeline is None:
                for caption in unsaved.values():
                    self._present_caption(caption, history_reload=True)
            if match is not None:
                anchor = self.caption_chat.message_anchor(match.message_id)
                if anchor is None:
                    self.statusBar().showMessage("That message is no longer available.")
            self.caption_chat.finish_reload(
                None if replacing else (scroll_position if scroll_position is not None else bar.value()),
                anchor=anchor,
            )
            self._timeline_pending = False
            self._render_saved_translation_button()
            self._schedule_visible_caption_refresh()

        cached = self._timeline_cache.get(key) if cacheable else None
        if cached is not None:
            ready(cached)
        else:
            def query(history):
                if match is not None:
                    return history.get_timeline_context(match, limit=limit)
                return history.get_timeline_page(session_id, before=before, after=after, limit=limit)

            self._history_reader.request("timeline", query, ready)

    def _chat_position_changed(self, position: int) -> None:
        self._schedule_visible_caption_refresh()
        session_id = self._viewing_history_session_id
        if self._timeline_pending or session_id is None:
            return
        if position == 0 and self._older_timeline is not None:
            self.caption_chat.cancel_auto_scroll()
            self._read_timeline_page(session_id, before=self._older_timeline)
        elif self._newer_timeline is not None and position == self.caption_chat.verticalScrollBar().maximum():
            self._read_timeline_page(session_id, before=None, after=self._newer_timeline)

    def _show_latest_captions(self) -> None:
        session_id = self._viewing_history_session_id
        if session_id is not None and self._newer_timeline is not None:
            self._load_history_messages(session_id, latest=True)
        else:
            self.caption_chat.scroll_to_bottom()

    def _append_history_message(self, message: HistoryMessage, *, refresh: bool = True) -> None:
        bubble = self.caption_chat.add_message(
            original_text=message.original_text,
            source_language=message.source_language,
            translated_text=message.translated_text,
            target_language=message.target_language,
            speaker=message.speaker_label,
            timestamp=self._history_message_time(message.capture_started_at or message.created_at),
            warning=message.warning,
            session_person_id=message.session_person_id,
            message_id=message.id,
            translation_state=message.translation_state,
            timeline_time=self._history_sort_time(message.capture_started_at or message.created_at),
        )
        if not refresh:
            self._record_chat_timing(message.id, translated=bool(bubble.translated_text))
            return
        if (
            bubble.translated_text != message.translated_text
            or bubble.translation_state != message.translation_state
            or bubble.warning != message.warning
        ):
            self.caption_chat.update_translation(
                message.id, message.translated_text, message.translation_state, message.warning
            )
        if (
            bubble.session_person_id != message.session_person_id
            or bubble.speaker_label.text() != message.speaker_label
        ):
            self.caption_chat.update_speaker(
                message.id, message.speaker_label, message.session_person_id
            )
        self._record_chat_timing(message.id, translated=bool(bubble.translated_text))

    @staticmethod
    def _history_event_label(event: HistoryEvent) -> str:
        if event.event_type == "audio_gap":
            assert event.start_offset_seconds is not None and event.end_offset_seconds is not None
            return f"Audio gap ({event.end_offset_seconds - event.start_offset_seconds:.2f} s)"
        return "Paused" if event.event_type == "pause" else "Resumed"

    def _render_saved_translation_button(self) -> None:
        session_id = self._viewing_history_session_id
        saved = session_id is not None and not self._showing_live_conversation
        button = self.finish_pending_translations_button
        button.setVisible(saved)
        if self.centralWidget().isEnabled():
            button.setEnabled(saved and self._session.can_translate_saved(session_id))

    def _render_history_retry(self) -> None:
        pending, lost = self._session.pending_history_counts()
        saving = self._session.history_retry is not None
        status = []
        if pending:
            if saving:
                status.append("Retrying history saves…")
            else:
                status.append(f"Unsaved history changes: {pending}. Retry before closing the app.")
        if lost:
            status.append(f"Could not keep {lost} history changes because the retry buffer was full.")
        self.history_save_status.setText(" ".join(status))
        self.history_save_status.setVisible(bool(status))
        self.retry_history_button.setVisible(bool(pending))
        self.retry_history_button.setEnabled(
            not saving and self._session.capture is None and self._session.saved_translation is None
        )

    def _start_history_retry(self) -> None:
        if self._session.start_history_retry(self.history_retry_finished.emit):
            self._render_capture_controls()

    def _finish_history_retry(self, saved: int) -> None:
        self._session.finish_history_retry()
        session_id = self._viewing_history_session_id
        if saved:
            self._timeline_cache.clear()
            self._refresh_saved_performance()
            position = self.caption_chat.verticalScrollBar().value()
            self._refresh_conversation_sidebar(self.conversation_sidebar.selected_key())
            if session_id is not None:
                self._show_saved_conversation(session_id, scroll_position=position)
        self._render_capture_controls()
        pending, _ = self._session.pending_history_counts()
        self.statusBar().showMessage(
            "Some history changes still need to be saved." if pending else "History saved."
        )
        if self._close_after_history_retry:
            self._close_after_history_retry = False
            if not pending:
                self.close()

    def _start_saved_translation(self) -> None:
        session_id = self._viewing_history_session_id
        if session_id is None or self._showing_live_conversation:
            return
        if self._session.start_saved_translation(
            session_id,
            self.saved_translation_updated.emit,
            self.saved_translation_finished.emit,
        ):
            self._render_capture_controls()
            self.statusBar().showMessage("Translating saved captions…")

    def _finish_saved_translation(
        self, run: SavedTranslationRun, completed: int, failed: int, database_error: bool
    ) -> None:
        if not self._session.finish_saved_translation(run):
            return
        if run.cancelled.is_set():
            self.close()
            return
        self._render_capture_controls()
        if database_error:
            status = "Could not finish translating saved captions."
        elif failed:
            status = f"Translated {completed} captions. {failed} still need translation."
        else:
            status = f"Translated {completed} saved captions."
        self.statusBar().showMessage(status)

    @staticmethod
    def _history_message_time(timestamp: str) -> str:
        try:
            return datetime.fromisoformat(timestamp).astimezone().strftime("%H:%M:%S")
        except ValueError:
            return timestamp

    @staticmethod
    def _history_sort_time(timestamp: str) -> float:
        try:
            return datetime.fromisoformat(timestamp).timestamp()
        except ValueError:
            return 0.0

    def _search_conversations(self, search_text: str) -> None:
        self._history_search_text = search_text.strip()
        self._sidebar_revision += 1
        self._sidebar_before = None
        self._sidebar_match_before = None
        self._history_reader.cancel("sidebar")
        self._history_search_timer.start()

    def _run_conversation_search(self) -> None:
        self._refresh_conversation_sidebar()

    def _toggle_chat_search(self, opened: bool) -> None:
        self._chat_search_panel.setVisible(opened)
        if opened:
            self.chat_search_edit.setFocus()
            self._chat_search_changed(self.chat_search_edit.text())
        else:
            self._chat_search_timer.stop()
            self._history_reader.cancel("chat search")

    def _reset_chat_search(self) -> None:
        self.search_chat_button.setChecked(False)
        self.chat_search_edit.clear()

    def _chat_search_changed(self, text: str) -> None:
        self._chat_search_timer.stop()
        self._history_reader.cancel("chat search")
        self._chat_search_before = None
        self.chat_search_results.clear()
        self.chat_search_results.hide()
        self._chat_search_more.hide()
        if text.strip() and self.search_chat_button.isChecked():
            self._chat_search_timer.start()

    def _run_chat_search(self, *, more: bool = False) -> None:
        session_id = self._viewing_history_session_id
        text = self.chat_search_edit.text().strip()
        before = self._chat_search_before if more else None
        if session_id is None or not text or (more and before is None):
            return
        self._chat_search_more.setEnabled(False)

        def ready(matches: list[MessageMatch] | None) -> None:
            if session_id != self._viewing_history_session_id:
                return
            if matches is None:
                self.statusBar().showMessage("Could not search this chat.")
                self._chat_search_more.setEnabled(True)
                return
            self._chat_search_before = None
            if len(matches) > HISTORY_PAGE_SIZE:
                matches.pop()
                self._chat_search_before = matches[-1].key
            if not more:
                self.chat_search_results.clear()
                if not matches:
                    self.chat_search_results.addItem("No matching messages")
                    self.chat_search_results.item(0).setFlags(Qt.ItemFlag.NoItemFlags)
            for match in matches:
                self.chat_search_results.addItem(message_result_item(match, show_title=False))
            self.chat_search_results.show()
            self._chat_search_more.setVisible(self._chat_search_before is not None)
            self._chat_search_more.setEnabled(True)

        self._history_reader.request(
            "chat search", lambda history: history.search_messages(
                text, session_id=session_id, before=before, limit=HISTORY_PAGE_SIZE + 1,
            ), ready,
        )

    def _open_chat_search_item(self, item) -> None:
        match = item.data(MESSAGE_MATCH_ROLE)
        if isinstance(match, MessageMatch):
            self._open_message_match(match)

    def _open_message_match(self, match: MessageMatch) -> None:
        session_id = match.session_id
        if self._viewing_history_session_id != session_id:
            self._reset_chat_search()
            self.caption_chat.clear_messages()
            self._older_timeline = None
            self._newer_timeline = None
        self.search_chat_button.setChecked(False)
        self.search_chat_button.setEnabled(True)
        self._showing_live_conversation = self._session.history_session_id == session_id
        self._viewing_history_session_id = session_id
        self._timeline_session_id = session_id
        self.chat_group.setTitle("Live conversation" if self._showing_live_conversation else match.title)
        if not self._showing_live_conversation:
            self._set_saved_conversation_title(session_id)
        self._render_saved_translation_button()
        self._refresh_saved_performance()
        self._read_timeline_page(session_id, before=None, replacing=True, match=match)

    def _refresh_conversations_by_user(self) -> None:
        self._history_search_timer.stop()
        self._drain_queued_captions()
        self._refresh_saved_performance()
        self._refresh_conversation_sidebar(
            reload_selected=True,
            sidebar_position=self.conversation_sidebar.list_widget.verticalScrollBar().value(),
        )
        if self.search_chat_button.isChecked():
            self._chat_search_changed(self.chat_search_edit.text())
        logger.info("Conversation history refreshed manually")

    def _show_selected_conversation(self, *, scroll_position: int | None = None) -> None:
        selected_key = self.conversation_sidebar.selected_key()
        if selected_key == LIVE_ITEM_KEY:
            self._show_live_conversation(scroll_position=scroll_position)
        elif isinstance(selected_key, int):
            self._show_saved_conversation(selected_key, scroll_position=scroll_position)
        else:
            self._showing_live_conversation = False
            self._viewing_history_session_id = None
            self.chat_group.setTitle("Conversation history")
            self._history_reader.cancel("timeline")
            self._timeline_pending = False
            self._timeline_session_id = None
            self._older_timeline = None
            self._newer_timeline = None
            self._reset_chat_search()
            self.search_chat_button.setEnabled(False)
            self.caption_chat.clear_messages()
            self._render_saved_translation_button()
            self._refresh_saved_performance()

    def _rename_conversation(self, session_id: int) -> None:
        session = self._history.get_session(session_id)
        if session is None:
            return
        title, accepted = QInputDialog.getText(
            self,
            "Rename conversation",
            "Conversation title:",
            text=session.title,
        )
        if not accepted:
            return
        try:
            self._history.rename_session(session_id, title)
        except (sqlite3.Error, ValueError) as error:
            QMessageBox.warning(self, "Rename failed", str(error))
            return
        self._refresh_conversation_sidebar(session_id)
        if self._viewing_history_session_id == session_id:
            self._show_saved_conversation(session_id)
        logger.info("Conversation %d renamed", session_id)
        self.statusBar().showMessage("Conversation renamed")

    def _delete_conversation(self, session_id: int) -> None:
        if self._session.history_retry is not None:
            return
        session = self._history.get_session(session_id)
        if session is None:
            return
        choice = QMessageBox.question(
            self,
            "Delete conversation",
            f'Delete "{session.title}" and all of its captions?\n\n'
            "This cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if choice != QMessageBox.StandardButton.Yes:
            return
        try:
            self._history.delete_session(session_id)
        except (sqlite3.Error, ValueError) as error:
            QMessageBox.warning(self, "Delete failed", str(error))
            return
        self._invalidate_history_pages(session_id)
        self._session.discard_pending_history({session_id})
        self._render_history_retry()
        if self._viewing_history_session_id == session_id:
            self._viewing_history_session_id = None
            self._showing_live_conversation = False
        preferred_key = (
            LIVE_ITEM_KEY if self._session.history_session_id is not None else None
        )
        self._refresh_conversation_sidebar(preferred_key)
        logger.info("Conversation %d deleted", session_id)
        self.statusBar().showMessage("Conversation deleted")

    def _delete_all_conversations(self) -> None:
        if self._session.history_retry is not None:
            return
        choice = QMessageBox.question(
            self,
            "Delete all history",
            "Delete every completed and incomplete conversation?\n\n"
            "An active live or paused conversation will be kept. "
            "This cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if choice != QMessageBox.StandardButton.Yes:
            return
        try:
            closed = {
                session.id for session in self._history.list_sessions()
                if session.status in {"completed", "incomplete"}
            }
            deleted = self._history.delete_all_closed_sessions()
        except sqlite3.Error as error:
            QMessageBox.warning(self, "Delete failed", str(error))
            return
        self._timeline_cache.clear()
        self._session.discard_pending_history(closed)
        self._render_history_retry()
        if (
            self._viewing_history_session_id is not None
            and self._viewing_history_session_id != self._session.history_session_id
        ):
            self._viewing_history_session_id = None
            self._showing_live_conversation = False
        preferred_key = (
            LIVE_ITEM_KEY if self._session.history_session_id is not None else None
        )
        self._refresh_conversation_sidebar(preferred_key)
        logger.info("Deleted %d saved conversation(s)", deleted)
        self.statusBar().showMessage(f"Deleted {deleted} conversation(s)")

    def _maintain_history_database(self) -> None:
        if self._history_operation is not None:
            return
        if (
            self.runtime_state not in {RuntimeState.IDLE, RuntimeState.PAUSED}
            or self._session.saved_translation is not None
            or self._session.history_retry is not None
            or self._session.caption_work_pending()
        ):
            self.statusBar().showMessage(
                "Wait for caption processing or history writes to finish before database maintenance"
            )
            return
        self._run_history_operation(
            "Maintenance", "Checking conversation history…",
            lambda history: history.maintain(), self._show_history_maintenance_report,
            exclusive=True,
        )

    def _show_history_maintenance_report(self, report: DatabaseMaintenanceResult) -> None:
        if not report.integrity_ok:
            details = "\n".join(report.integrity_details)
            QMessageBox.warning(
                self,
                "History database problem",
                "The integrity check reported a problem. No automatic repair "
                f"was attempted and the original database was kept.\n\n{details}",
            )
            return
        QMessageBox.information(
            self,
            "History database is healthy",
            "The integrity check passed and unused database space was "
            f"reclaimed.\n\nBefore: {format_mebibytes(report.size_before_bytes)}\n"
            f"After: {format_mebibytes(report.size_after_bytes)}\n"
            f"Reclaimed: {format_mebibytes(report.reclaimed_bytes)}",
        )
        logger.info(
            "History maintenance completed: before=%d, after=%d, reclaimed=%d",
            report.size_before_bytes,
            report.size_after_bytes,
            report.reclaimed_bytes,
        )
        self.statusBar().showMessage("History database is healthy")

    def _backup_history(self) -> None:
        if self._history_operation is not None:
            return
        destination, _ = QFileDialog.getSaveFileName(
            self, "Back up conversation history", "history-backup.sqlite3",
            "SQLite databases (*.sqlite3 *.db)", options=QFileDialog.Option.DontConfirmOverwrite,
        )
        if destination:
            self._run_history_operation(
                "Backup", "Backing up conversation history…",
                lambda history: history.backup_to(destination),
                lambda path: self.statusBar().showMessage(f"History backup saved to {path}"),
            )

    def _restore_history_copy(self) -> None:
        if self._history_operation is not None:
            return
        source, _ = QFileDialog.getOpenFileName(
            self, "Choose a history backup", "", "SQLite databases (*.sqlite3 *.db)",
        )
        if not source:
            return
        destination, _ = QFileDialog.getSaveFileName(
            self, "Restore history to a new file", "history-restored.sqlite3",
            "SQLite databases (*.sqlite3 *.db)", options=QFileDialog.Option.DontConfirmOverwrite,
        )
        if destination:
            self._run_history_operation(
                "Restore", "Checking and restoring the history backup…",
                lambda history: history.restore_backup(source, destination),
                lambda path: self.statusBar().showMessage(f"Restored history copy saved to {path}"),
            )

    def _run_history_operation(
        self, name: str, progress: str,
        operation: Callable[[HistoryDatabase], object], present: Callable, *, exclusive: bool = False,
    ) -> None:
        self._history_operation = name
        if exclusive:
            self.centralWidget().setEnabled(False)
        for button in (
            self.conversation_sidebar.maintenance_button,
            self.conversation_sidebar.backup_button,
            self.conversation_sidebar.restore_button,
        ):
            button.setEnabled(False)
        self.statusBar().showMessage(progress)

        def run(history: HistoryDatabase) -> object:
            try:
                return operation(history)
            except (OSError, sqlite3.Error, ValueError) as error:
                return error

        def ready(result: object) -> None:
            self._history_operation = None
            if exclusive:
                self.centralWidget().setEnabled(True)
            for button in (
                self.conversation_sidebar.maintenance_button,
                self.conversation_sidebar.backup_button,
                self.conversation_sidebar.restore_button,
            ):
                button.setEnabled(True)
            if self._close_after_history_operation:
                self._close_after_history_operation = False
                if result is not None and not isinstance(result, Exception):
                    # The history reader must release its active slot before closing.
                    QTimer.singleShot(0, self.close)
                    return
            if result is None or isinstance(result, Exception):
                message = str(result) if result is not None else "The history operation could not finish."
                self.statusBar().showMessage(f"{name} failed. {message}")
                if self.isVisible():
                    QMessageBox.warning(self, f"{name} failed", message)
            else:
                present(result)

        self._history_reader.request("history operation", run, ready, use_writer=True)

    def refresh_microphones(
        self,
        provider: Callable[[], list[AudioDevice]] | None = None,
        refreshed: bool = False,
    ) -> None:
        """Reload microphones and keep audio-driver errors inside the UI."""
        if not self._capture_controls().can_configure:
            return
        selected_device = self.microphone_selector.currentData()
        selected_key = (
            self._device_selection_key(selected_device)
            if isinstance(selected_device, AudioDevice)
            else None
        )
        self.microphone_selector.clear()

        try:
            devices = (provider or self._device_provider)()
        except DeviceDiscoveryError as error:
            logger.exception("Microphone discovery failed")
            self.microphone_selector.addItem("Microphone check failed")
            self._render_capture_controls()
            self.device_status.setText(str(error))
            self.statusBar().showMessage("Microphone discovery failed")
            return

        if not devices:
            logger.info("Microphone list refreshed: no connected microphones")
            self.microphone_selector.addItem("No microphones found")
            self._render_capture_controls()
            self.device_status.setText(
                "Connect a microphone, check Windows privacy settings, then refresh."
            )
            self.statusBar().showMessage("No microphone found")
            return

        for device in devices:
            self.microphone_selector.addItem(device.display_name, userData=device)

        matching = [index for index, device in enumerate(devices)
                    if self._device_selection_key(device) == selected_key]
        if len(matching) == 1:
            self.microphone_selector.setCurrentIndex(matching[0])

        self._render_capture_controls()
        noun = "microphone" if len(devices) == 1 else "microphones"
        self.device_status.setText(f"Found {len(devices)} connected {noun}.")
        self.statusBar().showMessage("Ready")
        if selected_key is not None and len(matching) != 1:
            message = (
                "The previous microphone is unavailable or ambiguous. "
                f"Selected {self.microphone_selector.currentText()}."
            )
            self.device_status.setText(message)
            self.statusBar().showMessage(message)
        if refreshed:
            logger.info(
                "Microphone list refreshed: %d connected device(s): %s",
                len(devices),
                ", ".join(device.name for device in devices),
            )

    def refresh_connected_microphones(self) -> None:
        """Restart device discovery and rebuild the visible microphone list."""
        self.refresh_microphones(provider=self._refresh_device_provider, refreshed=True)

    def refresh_outputs(
        self,
        provider: Callable[[], list[OutputAudioDevice]] | None = None,
        refreshed: bool = False,
    ) -> None:
        """Reload connected Windows speaker and headphone endpoints."""
        if not self._capture_controls().can_configure:
            return
        selected = self.output_selector.currentData()
        selected_id = (
            selected.id if isinstance(selected, OutputAudioDevice)
            else self._interface_settings.value("ui/output_device_id")
        )
        saved_name = (
            "" if isinstance(selected, OutputAudioDevice)
            else self._normalized_device_name(str(self._interface_settings.value("ui/output_device_name", "")))
        )
        self.output_selector.clear()
        try:
            devices = (provider or self._output_device_provider)()
        except MicrophoneCaptureError as error:
            logger.exception("Computer audio device discovery failed")
            self.output_selector.addItem("Computer audio check failed")
            self._render_capture_controls()
            self.device_status.setText(str(error))
            self.statusBar().showMessage("Computer audio discovery failed")
            self._outputs_loaded = True
            return

        self._outputs_loaded = True
        if not devices:
            self.output_selector.addItem("No output devices found")
            self._render_capture_controls()
            self.device_status.setText(
                "Connect speakers or headphones, then refresh."
            )
            self.statusBar().showMessage("No computer audio device found")
            return

        for device in devices:
            self.output_selector.addItem(device.display_name, userData=device)
        retained = next((index for index, device in enumerate(devices) if device.id == selected_id), None)
        if retained is None and saved_name:
            matches = [
                index for index, device in enumerate(devices)
                if self._normalized_device_name(device.name) == saved_name
            ]
            if len(matches) == 1:
                retained = matches[0]
        if retained is not None:
            self.output_selector.setCurrentIndex(retained)

        self._render_capture_controls()
        noun = "device" if len(devices) == 1 else "devices"
        self.device_status.setText(
            f"Found {len(devices)} connected computer audio {noun}."
        )
        self.statusBar().showMessage("Ready")
        if (selected_id or saved_name) and retained is None:
            message = (
                f"The previous output is unavailable. Selected {self.output_selector.currentText()}."
            )
            self.device_status.setText(message)
            self.statusBar().showMessage(message)
        if refreshed:
            logger.info(
                "Computer audio list refreshed: %d connected device(s): %s",
                len(devices),
                ", ".join(device.name for device in devices),
            )

    def refresh_connected_outputs(self) -> None:
        self.refresh_outputs(provider=self._refresh_output_device_provider, refreshed=True)

    def refresh_selected_devices(self) -> None:
        if self.computer_audio_source_button.isChecked():
            self.refresh_connected_outputs()
        else:
            self.refresh_connected_microphones()

    def _handle_source_changed(self, _button, checked: bool) -> None:
        controls = self._capture_controls()
        if not checked or not controls.can_configure:
            return
        computer_audio = self.computer_audio_source_button.isChecked()
        if computer_audio and not self._outputs_loaded:
            self.refresh_outputs()
            return
        if not controls.device_available:
            selector = self.output_selector if computer_audio else self.microphone_selector
            message = selector.currentText()
            self.device_status.setText(message)
            self.statusBar().showMessage(message)
        elif computer_audio:
            self.device_status.setText(
                f"Selected computer audio: {self.output_selector.currentText()}."
            )
            self.statusBar().showMessage("Ready")
        else:
            self.device_status.setText(
                f"Found {self.microphone_selector.count()} connected "
                f"{'microphone' if self.microphone_selector.count() == 1 else 'microphones'}."
            )
            self.statusBar().showMessage("Ready")
        self._render_capture_controls()

    def _update_speech_chunk_duration_label(self, _value: int | None = None) -> None:
        seconds = self.speech_chunk_duration_slider.value()
        self.speech_chunk_duration_label.setText(
            f"Maximum speech chunk: {seconds} seconds"
        )

    def _update_speech_sensitivity_label(self, _value: int | None = None) -> None:
        value = self.speech_sensitivity_slider.value()
        if value < 5:
            description = "Less sensitive"
        elif value > 5:
            description = "More sensitive"
        else:
            description = "Balanced"
        self.speech_sensitivity_label.setText(
            f"Speech sensitivity: {value}/9 ({description})"
        )

    def _speech_threshold(self) -> float:
        # Keep Silero's exit threshold (speech threshold - 0.15) positive.
        return round(0.875 - self.speech_sensitivity_slider.value() * 0.075, 3)

    def _update_speaker_match_label(self, _value: int | None = None) -> None:
        value = self.speaker_match_slider.value()
        description = "Balanced"
        if value < 5:
            description = "Looser"
        elif value > 5:
            description = "Stricter"
        self.speaker_match_label.setText(
            f"Voice match: {value}/9 ({description})"
        )

    def _speaker_match_threshold(self) -> float:
        return round(0.45 + self.speaker_match_slider.value() * 0.04, 2)

    @staticmethod
    def _compatible_embeddings(signatures: tuple[PersonVoiceSignature, ...]) -> tuple[np.ndarray, ...]:
        return tuple(
            np.frombuffer(signature.embedding, dtype="<f4")
            for signature in signatures
            if signature.model_name == SPEAKER_MODEL_NAME
            and signature.model_version == SPEAKER_MODEL_VERSION
        )

    def _remembered_speaker_profiles(
        self,
    ) -> tuple[RememberedSpeakerProfile, ...]:
        profiles = []
        for profile in self._history.list_person_profiles():
            embeddings = self._compatible_embeddings(profile.signatures)
            if embeddings:
                profiles.append(
                    RememberedSpeakerProfile(
                        profile.id,
                        profile.name,
                        embeddings,
                    )
                )
        return tuple(profiles)

    def _current_session_speaker_profiles(
        self,
    ) -> tuple[SessionSpeakerProfile, ...]:
        session_id = self._session.history_session_id
        if session_id is None:
            return ()
        profiles = []
        for profile in self._history.list_session_speaker_profiles(session_id):
            try:
                speaker_index = person_index(profile.session_label)
            except ValueError:
                logger.warning("Ignoring invalid speaker label in session %d", session_id)
                continue
            profiles.append(
                SessionSpeakerProfile(
                    speaker_index,
                    profile.person_id,
                    profile.display_name,
                    self._compatible_embeddings(profile.signatures),
                )
            )
        return tuple(profiles)

    def _create_selected_capture(self) -> ActiveCapture:
        """Build a fresh capture pipeline for the currently selected source."""

        computer_audio = self.computer_audio_source_button.isChecked()
        speaker_profiles = (
            self._remembered_speaker_profiles()
            if self.speaker_identification_checkbox.isChecked()
            else None
        )
        generation = object()
        common_arguments = (
            self.microphone_level_received.emit,
            self.microphone_warning_received.emit,
            self.speech_event_received.emit,
            self.speech_segment_received.emit,
            partial(self._session.queue_caption, generation=generation),
            self.language_selector.currentData(),
            float(self.speech_chunk_duration_slider.value()),
            self._speech_threshold(),
        )
        speaker_options = {}
        if speaker_profiles is not None:
            speaker_options = {
                "speaker_profiles": speaker_profiles,
                "session_speaker_profiles": self._current_session_speaker_profiles(),
                "speaker_match_threshold": self._speaker_match_threshold(),
            }
        if computer_audio:
            device = self.output_selector.currentData()
            if not isinstance(device, OutputAudioDevice):
                raise MicrophoneCaptureError(
                    "Select a computer audio device first."
                )
            monitor = self._loopback_monitor_factory(
                device, *common_arguments, **speaker_options
            )
        else:
            device = self.microphone_selector.currentData()
            if not isinstance(device, AudioDevice):
                raise MicrophoneCaptureError("Select a microphone first.")
            monitor = self._monitor_factory(device.input_indices, *common_arguments, **speaker_options)
        return ActiveCapture(device, monitor, generation=generation)

    def toggle_microphone(self) -> None:
        """Start a new caption session for the selected audio source."""
        if not self._capture_controls().can_start:
            return

        try:
            capture = self._create_selected_capture()
        except MicrophoneCaptureError as error:
            self.statusBar().showMessage(str(error))
            return

        self._session.start(capture, self.language_selector.currentData())

    def _finish_capture_start(self, attempt: CaptureStart) -> None:
        self._session.finish_preparation(attempt)
        if self.runtime_state is RuntimeState.LIVE:
            self._update_performance_stats()

    def _toggle_pause_resume(self) -> None:
        self._session.toggle_pause()

    def _stop_session(self) -> None:
        if self._capture_controls().can_stop:
            self._stop_microphone()

    def _stop_microphone(self, request: StopRequest | None = None) -> None:
        self._session.request_stop(request)
        stop = self._session.stop_operation
        if stop is not None and self._finishing_dialog is not None:
            self._finishing_dialog.set_closing_application(stop.request.close_window)

    def _present_session_event(self, event: SessionEvent) -> None:
        if isinstance(event, SessionNotice):
            self._render_history_retry()
            if event.device is not None:
                self.device_status.setText(event.device)
            if event.status is not None:
                self.statusBar().showMessage(event.status)
            if event.controls_changed:
                self._render_capture_controls()
                if self._session.is_waiting_for_stop:
                    self._stop_poll_timer.start()
        elif isinstance(event, CaptionAdded):
            self._invalidate_history_pages(self._session.history_session_id)
            self._present_caption(event)
        elif isinstance(event, CaptionHistoryRefresh):
            self._refresh_live_captions_from_history(event)
        elif isinstance(event, CaptionTranslated):
            self._update_visible_translation(
                event.session_id, event.message_id, event.text, event.state, event.warning
            )
            self.caption_overlay.update_translation(
                event.message_id, event.text, event.state, event.warning
            )
        elif isinstance(event, CaptionSpeakerChanged):
            self._invalidate_history_pages(event.session_id)
            if self._viewing_history_session_id == event.session_id:
                self.caption_chat.update_speaker(
                    event.message_id, event.label, event.session_person_id
                )
            self.caption_overlay.update_speaker(event.message_id, event.label)
        elif isinstance(event, HistoryEvent):
            self._live_has_audio_gaps = True
            self.statusBar().showMessage(self._history_event_label(event))
        else:
            self._render_capture_state()
            if isinstance(event, CapturePreparing):
                self._render_capture_controls()
                self.device_status.setText(f"Preparing captions for {event.capture.device.name}…")
                self.statusBar().showMessage("Preparing captions…")
            elif isinstance(event, CaptureStarted):
                self._present_capture_started(event)
            elif isinstance(event, CaptureStopping):
                self._present_capture_stopping(event)
            elif isinstance(event, CaptureEnded):
                self._present_capture_ended(event)

    def _present_capture_started(self, event: CaptureStarted) -> None:
        capture = event.capture
        self._showing_live_conversation = True
        self._viewing_history_session_id = self._session.history_session_id
        self._overlay_session_id = self._viewing_history_session_id
        self._performance_metrics = capture.performance
        self.search_chat_button.setEnabled(self._viewing_history_session_id is not None)
        if not event.resumed:
            self._reset_chat_search()
            self._history_reader.cancel("timeline")
            self._timeline_session_id = self._viewing_history_session_id
            self._timeline_pending = False
            self._older_timeline = None
            self._newer_timeline = None
        self.chat_group.setTitle("Live conversation")
        self._render_sidebar_rows(LIVE_ITEM_KEY)
        self._refresh_conversation_sidebar(LIVE_ITEM_KEY)
        self._render_capture_controls()
        self.device_status.setText(f"Listening to {capture.device.name}. Audio is not saved.")
        self.statusBar().showMessage(f"{capture.label} active")
        if event.resumed:
            if self._viewing_history_session_id is not None and self._timeline_session_id != self._viewing_history_session_id:
                self._load_history_messages(self._viewing_history_session_id)
            self.caption_overlay.set_paused(False)
        else:
            self._completed_speech_chunks = 0
            self._live_has_audio_gaps = False
            self.speech_turn_status.setText("Completed speech chunks: 0")
            self.caption_chat.clear_messages()
            self.caption_overlay.clear_message()
            self._overlay_caption_time = None
            self._performance_details.set_summary("Measuring performance…")
        self._performance_timer.start()
        self._refresh_saved_performance()
        self._render_performance_window()

    def _present_capture_stopping(self, event: CaptureStopping) -> None:
        self.input_level.setValue(0)
        self._render_capture_controls()
        self.statusBar().showMessage(
            "Pausing audio capture… queued captions will keep processing."
            if event.pausing
            else "Finishing accepted captions…"
        )
        monitor = event.capture.monitor
        if isinstance(monitor, LoopbackCaptureMonitor) and monitor.is_running:
            self.statusBar().showMessage(
                "Releasing the computer audio device and finishing accepted captions…"
            )
        self._stop_poll_timer.start()
        if not event.pausing:
            stop = event.operation
            QTimer.singleShot(200, self, lambda: self._show_finishing_dialog_if_needed(stop))

    def _show_finishing_dialog_if_needed(self, stop: CaptureStop) -> None:
        if (
            stop is not self._session.stop_operation
            or not stop.thread.is_alive()
            or self._finishing_dialog is not None
        ):
            return
        dialog = FinishingCaptionsDialog(
            self,
            closing_application=stop.request.close_window,
            can_defer_translation=callable(
                getattr(self._session.capture.pipeline, "defer_pending_translations", None)
            ) if self._session.capture is not None else False,
        )
        dialog.finish_now_requested.connect(self._skip_remaining_captions)
        dialog.defer_translation_requested.connect(self._defer_pending_translations)
        self._finishing_dialog = dialog
        self._update_finishing_dialog()
        dialog.open()

    def _poll_microphone_stop(self) -> None:
        self._session.poll_stop()
        if not self._session.is_waiting_for_stop:
            self._stop_poll_timer.stop()
        else:
            self._update_finishing_dialog()

    def _update_finishing_dialog(self) -> None:
        dialog = self._finishing_dialog
        capture = self._session.capture
        if capture is None:
            return
        pipeline = capture.pipeline
        recognition_stats = getattr(pipeline, "recognition_stats", None)
        translation_stats = getattr(pipeline, "translation_stats", None)
        self._show_processing_queues(recognition_stats, translation_stats)
        if dialog is None:
            return
        monitor = capture.monitor
        stop = self._session.stop_operation
        releasing_device = getattr(monitor, "is_releasing_device", False)
        if stop is not None and stop.wait_notice_shown:
            dialog.show_cleanup_wait(releasing_device=releasing_device)
            return
        if releasing_device:
            dialog.update_progress(remaining_captions=0, estimated_seconds=None)
            return
        recognition_remaining, recognition_estimate, _ = self._queue_progress(
            recognition_stats,
            queued_name="queued_segments",
            active_name="active_segments",
            elapsed_name="active_elapsed_seconds",
            completed_name="completed_segments",
            failed_name="failed_segments",
            default_seconds=10.0,
        )
        translation_remaining, translation_estimate, translation_average = (
            self._queue_progress(
                translation_stats,
                queued_name="queued_captions",
                active_name="active_captions",
                elapsed_name="active_elapsed_seconds",
                completed_name="completed_captions",
                failed_name="failed_captions",
                default_seconds=5.0,
            )
        )
        speaker_remaining, speaker_estimate, _ = self._queue_progress(
            getattr(pipeline, "speaker_identification_stats", None),
            queued_name="queued_segments",
            active_name="active_segments",
            elapsed_name="active_elapsed_seconds",
            completed_name="completed_segments",
            failed_name="failed_segments",
            default_seconds=1.0,
        )
        remaining = recognition_remaining + translation_remaining
        if not (dialog.translations_deferred or dialog.captions_skipped):
            translation_estimate += recognition_remaining * translation_average
        dialog.update_progress(
            remaining_captions=remaining,
            estimated_seconds=max(recognition_estimate + translation_estimate, speaker_estimate),
            remaining_speaker_checks=speaker_remaining,
        )

    @staticmethod
    def _queue_progress(
        stats: object | None,
        *,
        queued_name: str,
        active_name: str,
        elapsed_name: str,
        completed_name: str,
        failed_name: str,
        default_seconds: float,
    ) -> tuple[int, float, float]:
        if stats is None:
            return 0, 0.0, default_seconds
        queued = int(getattr(stats, queued_name, 0))
        active = int(getattr(stats, active_name, 0))
        remaining = queued + active
        completed = int(getattr(stats, completed_name, 0))
        failed = int(getattr(stats, failed_name, 0))
        processing_seconds = float(getattr(stats, "processing_seconds", 0.0))
        processed = completed + failed
        average_seconds = (
            processing_seconds / processed if processed else default_seconds
        )
        average_seconds = max(1.0, average_seconds)
        active_elapsed = float(getattr(stats, elapsed_name, 0.0))
        active_remaining = (
            max(float(active), active * average_seconds - active_elapsed)
            if active
            else 0.0
        )
        return remaining, queued * average_seconds + active_remaining, average_seconds

    def _skip_remaining_captions(self) -> None:
        if self._session.skip_remaining() and self._finishing_dialog is not None:
            self._finishing_dialog.show_finishing_current_caption()

    def _defer_pending_translations(self) -> None:
        if self._session.defer_translation() and self._finishing_dialog is not None:
            self._finishing_dialog.show_translations_deferred()

    def _present_capture_ended(self, event: CaptureEnded) -> None:
        dialog = self._finishing_dialog
        self._finishing_dialog = None
        if dialog is not None:
            dialog.accept()
            dialog.deleteLater()

        if event.retry_required:
            self.device_status.setText(str(event.error))
            self.statusBar().showMessage("Audio resources are still in use. Choose Retry Stop.")
            self._render_capture_controls()
            return

        if event.paused:
            self.device_status.setText(
                "Paused. New audio is not captured; queued captions are still processing."
            )
            self.statusBar().showMessage("Caption session paused")
            self.chat_group.setTitle("Live conversation · Paused")
            self.caption_overlay.set_paused(True)
            self._render_capture_controls()
            self._refresh_conversation_sidebar(LIVE_ITEM_KEY)
            return

        self._performance_timer.stop()
        self._show_processing_queues()
        pipeline = event.capture.pipeline
        self._show_performance_report(
            pipeline.performance_report,
            pipeline.voice_activity_stats,
            pipeline.recognition_stats,
            pipeline.translation_stats,
            getattr(pipeline, "speaker_identification_stats", None),
        )
        if event.session_id is not None:
            if self._showing_live_conversation:
                self._showing_live_conversation = False
                self._viewing_history_session_id = event.session_id
                session = self._history.get_session(event.session_id)
                if session is not None:
                    self.chat_group.setTitle(f"{session.title} · {session.status.capitalize()}")
                    if not self._history_search_text:
                        self._sidebar_rows.insert(0, session)
                        self._sidebar_has_saved_sessions = True
                        self._render_sidebar_rows(event.session_id)
                if self._live_has_audio_gaps:
                    self._load_history_messages(
                        event.session_id,
                        scroll_position=self.caption_chat.verticalScrollBar().value(),
                    )
            self._refresh_conversation_sidebar(self._viewing_history_session_id)
        self._refresh_saved_performance()
        self._render_performance_window()

        request = event.operation.request
        show_ready = not request.close_window and request.after_stop is None
        error = event.error
        if error is not None:
            self.device_status.setText(str(error))
            if isinstance(error, LoopbackStartError) and event.operation.origin is RuntimeState.STARTING:
                status = "Computer audio could not start"
            elif event.operation.origin is RuntimeState.STARTING:
                status = "Audio capture could not start"
            elif event.operation.origin is RuntimeState.RESUMING:
                status = "Audio capture could not resume"
            else:
                status = f"{event.capture.label} stop warning"
            self.statusBar().showMessage(status)
        elif show_ready:
            if event.operation.origin is RuntimeState.STARTING:
                self.device_status.setText("Audio preparation cancelled.")
                self.statusBar().showMessage("Audio preparation cancelled")
            else:
                self.device_status.setText("Audio capture stopped. Audio was not saved.")
                self.statusBar().showMessage("Ready")
        self._render_capture_controls()

        if self._device_refresh_pending:
            self._device_refresh_pending = False
            if show_ready:
                self.refresh_selected_devices()
        if request.after_stop is not None:
            request.after_stop()
        if event.worker_failure is not None:
            self.device_status.setText(event.worker_failure.description)
            self.statusBar().showMessage(event.worker_failure.summary)
        if request.close_window:
            self.close()

    def _set_microphone_level(self, level: float) -> None:
        if self.runtime_state is RuntimeState.LIVE:
            self.input_level.setValue(int(round(level)))

    def _show_microphone_warning(self, warning: str) -> None:
        capture = self._session.capture
        if capture is None:
            return
        source_name = capture.label
        logger.warning("%s pipeline warning: %s", source_name, warning)
        self.statusBar().showMessage(f"{source_name} warning: {warning}")

    def _show_worker_failure(
        self, monitor: CaptureSource, failure: WorkerFailure
    ) -> None:
        self._session.handle_worker_failure(monitor, failure)

    def _show_speech_event(self, event: object) -> None:
        kind = getattr(event, "kind", None)
        audio_seconds = float(getattr(event, "audio_seconds", 0.0))
        if kind == "speech_start":
            if self.runtime_state is RuntimeState.LIVE:
                self.speech_status.setText("Speech detection: speech")
            logger.info("Speech started at %.3fs", audio_seconds)
        elif kind == "speech_end":
            if self.runtime_state is RuntimeState.LIVE:
                self.speech_status.setText("Speech detection: silence")
            logger.info("Speech ended at %.3fs", audio_seconds)

    def _show_speech_segment(self, segment: object) -> None:
        duration_seconds = float(getattr(segment, "duration_seconds", 0.0))
        forced_split = bool(getattr(segment, "forced_split", False))
        self._completed_speech_chunks += 1
        split_note = (
            f" ({self.speech_chunk_duration_slider.value()}-second split)"
            if forced_split
            else ""
        )
        self.speech_turn_status.setText(
            f"Completed speech chunks: {self._completed_speech_chunks}  |  "
            f"Last turn: {duration_seconds:.1f}s{split_note}"
        )
        logger.info(
            "Temporary speech segment completed: duration=%.3fs, forced split=%s",
            duration_seconds,
            forced_split,
        )

    def _drain_queued_captions(self) -> None:
        if not self._close_completed and self._session.drain_captions():
            QTimer.singleShot(0, self, self._drain_queued_captions)

    def _show_caption(self, result: TranslationResult) -> None:
        self._session.queue_caption(result)
        self._drain_queued_captions()

    def _refresh_live_captions_from_history(self, event: CaptionHistoryRefresh) -> None:
        self._invalidate_history_pages(event.session_id)
        pending = self._caption_refreshes.setdefault(event.session_id, CaptionHistoryRefresh(event.session_id))
        pending.changes.merge(event.changes)
        pending.added.merge(event.added)
        self._checked_caption_ids.pop(event.session_id, None)
        self._caption_updates_revision += 1
        if event.has_audio_gaps and self._session.history_session_id == event.session_id:
            self._live_has_audio_gaps = True
            self.statusBar().showMessage("Audio gaps recorded in conversation history")
        self._schedule_visible_caption_refresh()

    def _mark_caption_dirty(self, session_id: int, message_id: int) -> None:
        pending = self._caption_refreshes.setdefault(session_id, CaptionHistoryRefresh(session_id))
        pending.changes.add(message_id)
        self._checked_caption_ids.setdefault(session_id, set()).discard(message_id)
        self._caption_updates_revision += 1

    def _schedule_visible_caption_refresh(self, *_scroll_range) -> None:
        if self._caption_refreshes and not self._caption_updates_pending:
            self._caption_refresh_timer.start(0)

    @staticmethod
    def _message_spans(ids: set[int]) -> tuple[tuple[int, int], ...]:
        spans = []
        for message_id in sorted(ids):
            if spans and message_id == spans[-1][1] + 1:
                spans[-1] = (spans[-1][0], message_id)
            else:
                spans.append((message_id, message_id))
        return tuple(spans)

    def _read_changed_captions(self) -> None:
        if self._caption_updates_pending or self._waiting_for_history_close:
            return
        selected = self._viewing_history_session_id
        overlay_session = self._overlay_session_id
        for session_id in tuple(self._caption_refreshes):
            if session_id not in {selected, overlay_session}:
                del self._caption_refreshes[session_id]
                self._checked_caption_ids.pop(session_id, None)
        if selected is not None and self._read_caption_changes(selected):
            return
        if overlay_session is not None and overlay_session != selected:
            self._read_caption_changes(overlay_session)

    def _read_caption_changes(self, session_id: int) -> bool:
        pending = self._caption_refreshes.get(session_id)
        if pending is None:
            return False
        relevant = list(self.caption_chat.visible_message_ids()) if session_id == self._viewing_history_session_id else []
        overlay_id = self.caption_overlay.message_id
        if overlay_id is not None and session_id == self._overlay_session_id:
            relevant.insert(0, overlay_id)
        checked = self._checked_caption_ids.setdefault(session_id, set())
        visible = {message_id for message_id in relevant if pending.changes.contains(message_id)
                   and message_id not in checked}
        visible = set(sorted(visible)[:CAPTION_VIEW_BATCH])
        added = pending.added
        # Visible edits come first. New originals also need a row even when off screen.
        exact = set()
        dense = None
        if not visible:
            if added.exact is not None:
                exact = set(sorted(added.exact)[:CAPTION_VIEW_BATCH])
            elif added.first is not None and added.last is not None:
                dense = (added.first, added.last)
        if not (visible or exact or dense):
            if pending.changes.first is None and added.first is None:
                del self._caption_refreshes[session_id]
                self._checked_caption_ids.pop(session_id, None)
            return False
        spans = self._message_spans(visible | exact)
        revision = self._caption_updates_revision
        view_revision = self._view_revision
        self._caption_updates_pending = True

        def query(history):
            if dense is not None:
                return history.get_message_range(session_id, *dense, limit=CAPTION_VIEW_BATCH)
            return history.get_messages_by_spans(session_id, spans)

        def ready(messages: list[HistoryMessage] | None) -> None:
            self._caption_updates_pending = False
            if messages is None:
                self.statusBar().showMessage("Could not load caption updates. Try Refresh.")
                return
            current = session_id == self._viewing_history_session_id
            display_fresh = view_revision == self._view_revision
            unchanged = revision == self._caption_updates_revision
            anchor = None
            if current and not self.caption_chat.is_at_bottom():
                anchor = self.caption_chat.reading_anchor()
            if anchor is not None:
                self.caption_chat.begin_insert()
            for message in messages:
                existing = current and self.caption_chat.has_message(message.id)
                is_new = added.contains(message.id)
                if current and (
                    (existing and display_fresh) or
                    (is_new and self._in_loaded_timeline(message))
                ):
                    self._append_history_message(message, refresh=display_fresh)
                if session_id == self._overlay_session_id and display_fresh:
                    self._show_history_message_on_overlay(message)
            if anchor is not None:
                self.caption_chat.finish_reload(anchor=anchor)
            if unchanged and (display_fresh or not current):
                processed = visible | exact | {message.id for message in messages}
                if pending.changes.exact is not None:
                    pending.changes.discard_exact(processed)
                else:
                    if len(checked) > HISTORY_PAGE_SIZE * 8:
                        checked.intersection_update(relevant)
                    checked.update(processed)
                if added.exact is not None:
                    added.discard_exact(processed)
                elif dense is not None:
                    if len(messages) < CAPTION_VIEW_BATCH or messages[-1].id >= dense[1]:
                        pending.added = ChangedMessageIds()
                    else:
                        added.first = messages[-1].id + 1
            self._schedule_visible_caption_refresh()

        self._history_reader.request("caption updates", query, ready)
        return True

    def _in_loaded_timeline(self, message: HistoryMessage) -> bool:
        return self._timeline_contains((message.capture_started_at or message.created_at, 1, message.id))

    def _timeline_contains(self, key: TimelineKey) -> bool:
        return (self._older_timeline is None or key >= self._older_timeline) and (
            self._newer_timeline is None or key <= self._newer_timeline
        )

    def _show_history_message_on_overlay(self, message: HistoryMessage) -> None:
        caption_time = self._history_sort_time(message.capture_started_at or message.created_at)
        if self._overlay_caption_time is not None:
            if caption_time < self._overlay_caption_time:
                return
            current_id = self.caption_overlay.message_id
            if caption_time == self._overlay_caption_time and current_id is not None and message.id < current_id:
                return
        self._overlay_caption_time = caption_time
        self.caption_overlay.set_message(
            original_text=message.original_text, source_language=message.source_language,
            translated_text=message.translated_text, target_language=message.target_language,
            speaker=message.speaker_label,
            timestamp=self._history_message_time(message.capture_started_at or message.created_at),
            warning=message.warning, message_id=message.id, translation_state=message.translation_state,
        )

    def _present_caption(self, event: CaptionAdded, *, history_reload: bool = False) -> None:
        caption_time = self._history_sort_time(event.capture_started_at or event.created_at)
        message = dict(
            original_text=event.original_text,
            source_language=event.source_language,
            translated_text=event.translated_text,
            target_language=event.target_language,
            speaker=event.speaker,
            timestamp=self._history_message_time(event.capture_started_at or event.created_at),
            warning=event.warning,
            message_id=event.message_id,
            translation_state=event.translation_state,
        )
        loaded = self._timeline_contains((event.capture_started_at or event.created_at, 1, event.message_id or 0))
        if (self._showing_live_conversation and loaded) or history_reload:
            bubble = self.caption_chat.add_message(
                **message, session_person_id=event.session_person_id, save_key=event.save_key,
                timeline_time=caption_time,
            )
            if event.message_id is not None:
                self._record_chat_timing(event.message_id, translated=bool(bubble.translated_text))
        if history_reload:
            return
        current_overlay_id = self.caption_overlay.message_id
        if (
            self._overlay_caption_time is None or caption_time > self._overlay_caption_time
            or (
                caption_time == self._overlay_caption_time
                and (event.message_id is None or current_overlay_id is None
                     or event.message_id > current_overlay_id)
            )
        ):
            self._overlay_caption_time = caption_time
            self.caption_overlay.set_message(**message)

    def _update_visible_translation(
        self, session_id: int, message_id: int, text: str | None, state: str, warning: bool
    ) -> None:
        self._invalidate_history_pages(session_id)
        if self._viewing_history_session_id == session_id:
            self.caption_chat.update_translation(message_id, text, state, warning)
            if text and self.caption_chat.has_message(message_id):
                self._record_chat_timing(message_id, translated=True)

    def _record_chat_timing(self, message_id: int, *, translated: bool) -> None:
        capture = self._session.capture
        if (
            capture is not None and self._showing_live_conversation
            and self._viewing_history_session_id == self._session.history_session_id
        ):
            capture.performance.mark_chat_update(message_id, translated=translated)

    def _remember_speaker(self, session_person_id: int) -> None:
        session_person = self._history.get_session_person(session_person_id)
        if session_person is None:
            self.statusBar().showMessage("Speaker is no longer available")
            return
        name, accepted = QInputDialog.getText(
            self,
            "Remember speaker",
            "Name for this voice:",
            text=session_person.display_name or "",
        )
        if not accepted:
            return
        try:
            self._history.remember_session_person(session_person_id, name)
        except (sqlite3.Error, ValueError) as error:
            QMessageBox.warning(self, "Remember speaker failed", str(error))
            return
        self._timeline_cache.clear()
        if self._viewing_history_session_id == session_person.session_id:
            self._load_history_messages(session_person.session_id)
        self._refresh_conversation_sidebar(
            LIVE_ITEM_KEY
            if self._showing_live_conversation
            else self._viewing_history_session_id
        )
        logger.info("Session speaker remembered with user-approved name")
        self.statusBar().showMessage("Speaker remembered for future sessions")

    def _open_remembered_people(self) -> None:
        controls = self._capture_controls()
        if not controls.can_manage_people:
            if controls.captions_pending:
                self.statusBar().showMessage(
                    "Wait for queued captions to finish before managing people"
                )
            return
        self._drain_queued_captions()
        dialog = RememberedPeopleDialog(self._history, self)
        dialog.exec()
        self._timeline_cache.clear()
        capture = self._session.capture
        speaker_worker = getattr(capture.pipeline, "speaker_worker", None) if capture else None
        if speaker_worker is not None:
            speaker_worker.refresh_profiles(
                self._remembered_speaker_profiles(),
                self._current_session_speaker_profiles(),
            )
        if self._viewing_history_session_id is not None:
            self._load_history_messages(self._viewing_history_session_id)
        self._refresh_conversation_sidebar(
            LIVE_ITEM_KEY
            if self._showing_live_conversation
            else self._viewing_history_session_id
        )

    def _update_caption_display_mode(self) -> None:
        mode = str(self.caption_view_selector.currentData())
        self.caption_chat.set_display_mode(mode)
        self.caption_overlay.set_display_mode(mode)

    def _toggle_caption_overlay(self, visible: bool) -> None:
        self.overlay_toggle_button.setText(
            "Hide overlay" if visible else "Show overlay"
        )
        if visible:
            self.caption_overlay.ensure_visible_on_screen()
            self.caption_overlay.show()
            self.caption_overlay.raise_()
        else:
            self._save_overlay_settings()
            self.caption_overlay.hide()

    def _open_overlay_settings(self) -> None:
        dialog = OverlaySettingsDialog(self.caption_overlay.appearance, self)
        if not dialog.exec():
            return
        self.caption_overlay.apply_appearance(dialog.appearance)
        if dialog.reset_position.isChecked():
            self.caption_overlay.reset_position()
        self._save_overlay_settings()

    def _save_overlay_settings(self) -> None:
        save_overlay_appearance(
            self._interface_settings,
            self.caption_overlay.appearance,
        )
        save_overlay_geometry(
            self._interface_settings,
            self.caption_overlay.saveGeometry(),
        )
        self._sync_interface_settings()

    def _sync_interface_settings(self) -> None:
        settings = self._interface_settings
        settings.sync()
        if isinstance(settings, QSettings) and settings.status() != QSettings.Status.NoError:
            logger.warning("Interface settings could not be saved: %s", settings.status().name)
            self.statusBar().showMessage("Could not save interface settings")

    def _schedule_interface_settings_save(self) -> None:
        self._settings_save_timer.start()

    def _handle_overlay_hidden_by_user(self) -> None:
        self.overlay_toggle_button.setChecked(False)

    def _set_conversation_sidebar_visible(self, visible: bool, *, remember_width: bool = True) -> None:
        hide_button = self.conversation_sidebar.hide_button
        if visible:
            move_focus = self.show_conversations_button.hasFocus()
            self.show_conversations_button.hide()
            self.conversation_sidebar.show()
            available_width = sum(self.conversation_splitter.sizes())
            sidebar_width = self._expanded_sidebar_width
            self.conversation_splitter.setSizes(
                [sidebar_width, max(1, available_width - sidebar_width)]
            )
            if move_focus:
                hide_button.setFocus()
            return

        move_focus = hide_button.hasFocus()
        sizes = self.conversation_splitter.sizes()
        if remember_width and sizes and sizes[0] > 0:
            self._expanded_sidebar_width = sizes[0]
        self.conversation_sidebar.hide()
        self.show_conversations_button.show()
        if move_focus:
            self.show_conversations_button.setFocus()

    def _restore_interface_settings(self) -> None:
        geometry = self._interface_settings.value("ui/main_geometry")
        if hasattr(geometry, "isEmpty") and not geometry.isEmpty():
            self.restoreGeometry(geometry)

        caption_mode = self._interface_settings.value("ui/caption_view", "both")
        caption_index = self.caption_view_selector.findData(caption_mode)
        if caption_index >= 0:
            self.caption_view_selector.setCurrentIndex(caption_index)

        language = self._interface_settings.value("ui/spoken_language", None)
        language_index = self.language_selector.findData(language)
        if language_index >= 0:
            self.language_selector.setCurrentIndex(language_index)

        self.speech_chunk_duration_slider.setValue(
            stored_int(
                self._interface_settings.value("ui/max_speech_chunk", 30),
                30,
            )
        )
        self.speech_sensitivity_slider.setValue(
            stored_int(
                self._interface_settings.value("ui/speech_sensitivity", 5),
                5,
            )
        )
        self.speaker_identification_checkbox.setChecked(
            stored_bool(
                self._interface_settings.value(
                    "ui/speaker_identification",
                    False,
                ),
                False,
            )
        )
        self.speaker_match_slider.setValue(
            stored_int(
                self._interface_settings.value("ui/speaker_match", 5),
                5,
            )
        )
        audio_source = str(
            self._interface_settings.value("ui/audio_source", "microphone")
        )
        if audio_source == "computer_audio":
            self.computer_audio_source_button.setChecked(True)
        else:
            self.microphone_source_button.setChecked(True)

        overlay_visible = stored_bool(
            self._interface_settings.value("ui/overlay_visible", False),
            False,
        )
        self.overlay_toggle_button.setChecked(overlay_visible)
        self._expanded_sidebar_width = max(
            230,
            min(
                320,
                stored_int(
                    self._interface_settings.value("ui/sidebar_width", 260),
                    260,
                ),
            ),
        )
        sidebar_visible = stored_bool(
            self._interface_settings.value("ui/sidebar_visible", True),
            True,
        )
        self._set_conversation_sidebar_visible(sidebar_visible, remember_width=False)

    def _restore_device_selections(self) -> None:
        """Restore connected devices without selecting stale endpoints."""
        microphone_name = self._normalized_device_name(
            str(self._interface_settings.value("ui/microphone_name", ""))
        )
        microphone_host_api = self._normalized_device_name(
            str(self._interface_settings.value("ui/microphone_host_api", ""))
        )
        if microphone_name:
            matching = []
            for index in range(self.microphone_selector.count()):
                device = self.microphone_selector.itemData(index)
                if not isinstance(device, AudioDevice):
                    continue
                name, host_api = self._device_selection_key(device)
                if name == microphone_name and (
                    not microphone_host_api or host_api == microphone_host_api
                ):
                    matching.append(index)
            if len(matching) == 1:
                self.microphone_selector.setCurrentIndex(matching[0])

            elif self.microphone_selector.currentData() and self.microphone_source_button.isChecked():
                message = (
                    "The saved microphone is unavailable or ambiguous. "
                    f"Selected {self.microphone_selector.currentText()}."
                )
                self.device_status.setText(message)
                self.statusBar().showMessage(message)

    def _save_interface_settings(self) -> None:
        sizes = self.conversation_splitter.sizes()
        sidebar_visible = not self.conversation_sidebar.isHidden()
        if self.conversation_sidebar.isVisible() and sizes and sizes[0] > 0:
            self._expanded_sidebar_width = sizes[0]
        self._interface_settings.setValue("ui/main_geometry", self.saveGeometry())
        self._interface_settings.setValue(
            "ui/caption_view", self.caption_view_selector.currentData()
        )
        self._interface_settings.setValue(
            "ui/spoken_language", self.language_selector.currentData()
        )
        self._interface_settings.setValue(
            "ui/audio_source",
            "computer_audio"
            if self.computer_audio_source_button.isChecked()
            else "microphone",
        )
        selected_microphone = self.microphone_selector.currentData()
        if isinstance(selected_microphone, AudioDevice):
            self._interface_settings.setValue(
                "ui/microphone_name", selected_microphone.name
            )
            self._interface_settings.setValue(
                "ui/microphone_host_api", selected_microphone.host_api
            )
        selected_output = self.output_selector.currentData()
        if isinstance(selected_output, OutputAudioDevice):
            self._interface_settings.setValue(
                "ui/output_device_id", selected_output.id
            )
            self._interface_settings.setValue(
                "ui/output_device_name", selected_output.name
            )
        self._interface_settings.setValue(
            "ui/max_speech_chunk", self.speech_chunk_duration_slider.value()
        )
        self._interface_settings.setValue(
            "ui/speech_sensitivity", self.speech_sensitivity_slider.value()
        )
        self._interface_settings.setValue(
            "ui/speaker_identification",
            self.speaker_identification_checkbox.isChecked(),
        )
        self._interface_settings.setValue(
            "ui/speaker_match", self.speaker_match_slider.value()
        )
        self._interface_settings.setValue(
            "ui/sidebar_width", self._expanded_sidebar_width
        )
        self._interface_settings.setValue(
            "ui/sidebar_visible", sidebar_visible
        )
        self._interface_settings.setValue(
            "ui/overlay_visible", self.overlay_toggle_button.isChecked()
        )
        self._save_overlay_settings()

    def _update_performance_stats(self) -> None:
        capture = self._session.capture
        if capture is None:
            return
        pipeline = capture.pipeline
        self._session.check_worker_health()
        if self.runtime_state is RuntimeState.PAUSED:
            self._render_capture_controls()
        recognition_stats = pipeline.recognition_stats
        translation_stats = pipeline.translation_stats
        report = pipeline.performance_report
        capture.record_performance(report, recognition_stats, translation_stats)
        self._show_processing_queues(recognition_stats, translation_stats)
        self._show_performance_report(
            report,
            pipeline.voice_activity_stats,
            recognition_stats,
            translation_stats,
            getattr(pipeline, "speaker_identification_stats", None),
        )
        self._render_performance_window()

    def _select_performance_view(self, index: int) -> None:
        window = self._performance_window
        if index == 0:
            if window is not None:
                window.hide()
            self._history_reader.cancel("performance summary")
            return
        if window is None:
            window = self._performance_window = PerformanceWindow(self)
            window.closed.connect(lambda: self.performance_view_selector.setCurrentIndex(0))
            window.source.currentIndexChanged.connect(self._change_performance_source)
        window.show()
        window.raise_()
        window.activateWindow()
        self._change_performance_source()

    def _change_performance_source(self) -> None:
        self._refresh_saved_performance()
        self._render_performance_window()

    def _render_performance_window(self) -> None:
        window = self._performance_window
        if window is not None and window.isVisible() and not window.isMinimized() and not window.viewing_saved:
            state = "Latest recording" if self._session.capture is None else self.runtime_state.name.capitalize()
            window.set_live(self._performance_metrics, state)

    def _refresh_saved_performance(self) -> None:
        self._history_reader.cancel("performance summary")
        window = self._performance_window
        if window is None or not window.isVisible() or not window.viewing_saved:
            return
        session_id = self._viewing_history_session_id
        if session_id is None or self._showing_live_conversation:
            window.set_saved("Select a saved conversation to view its performance summary.")
            return
        window.set_saved("Loading performance summary…")

        def ready(result):
            if result is None:
                window.set_saved("Could not load the performance summary.")
            elif result[0] is None:
                window.set_saved("No performance summary recorded")
            else:
                window.set_saved(self.chat_group.title(), result[0])

        self._history_reader.request(
            "performance summary", lambda history: (history.get_session_performance(session_id),), ready,
        )

    def _open_log_window(self) -> None:
        if self._log_window is None:
            self._log_window = LogWindow(application_log_path(), self)
        self._log_window.show()
        self._log_window.raise_()
        self._log_window.activateWindow()

    def _show_processing_queues(
        self,
        recognition: RecognitionStats | None = None,
        translation: TranslationStats | None = None,
    ) -> None:
        caption_waiting = recognition.queued_segments if recognition is not None else 0
        caption_processing = recognition.active_segments if recognition is not None else 0
        self.caption_queue_status.setText(
            f"Caption queue: {caption_waiting} waiting  ·  {caption_processing} processing"
        )
        translation_waiting = translation.queued_captions if translation is not None else 0
        translation_processing = translation.active_captions if translation is not None else 0
        self.translation_queue_status.setText(
            f"Translation queue: {translation_waiting} waiting  ·  {translation_processing} processing"
        )

    def _show_performance_report(
        self,
        report: PerformanceReport | None,
        vad_stats: VoiceActivityStats | None = None,
        recognition_stats: RecognitionStats | None = None,
        translation_stats: TranslationStats | None = None,
        speaker_stats: SpeakerIdentificationStats | None = None,
    ) -> None:
        if report is None:
            return

        minutes, seconds = divmod(int(report.elapsed_seconds), 60)
        summary = (
            f"Duration: {minutes:02d}:{seconds:02d}  |  "
            f"Average CPU: {report.average_cpu_percent:.1f}%\n"
            f"Memory: {format_mebibytes(report.memory_end_bytes)}  |  "
            f"Change: {format_mebibytes(report.memory_change_bytes)}  |  "
            f"Process peak: {format_mebibytes(report.peak_memory_bytes)}"
        )
        if vad_stats is not None:
            summary += (
                f"\nVAD audio: {vad_stats.processed_audio_seconds:.1f}s  |  "
                f"Detection: {vad_stats.average_inference_milliseconds:.2f} ms/window  |  "
                f"Load: {vad_stats.model_load_seconds:.2f}s\n"
                f"Speech starts: {vad_stats.speech_starts}  |  "
                f"Completed turns: {vad_stats.speech_ends}  |  "
                f"Audio chunks: {vad_stats.completed_segments}  |  "
                f"Short events ignored: {vad_stats.filtered_short_segments}"
            )
        if recognition_stats is not None:
            summary += (
                f"\nRecognition: {recognition_stats.completed_segments} completed  |  "
                f"{recognition_stats.queued_segments} queued  |  "
                f"{recognition_stats.failed_segments} failed"
            )
            if getattr(recognition_stats, "deferred_segments", 0):
                summary += (
                    f"  |  {recognition_stats.deferred_segments} older chunks waiting"
                    f" ({recognition_stats.deferred_audio_seconds:.1f}s)"
                )
        deferred_ranges = getattr(recognition_stats, "deferred_ranges", ())
        self.performance_summary.setToolTip("\n".join(
            f"{start:.1f}–{end:.1f}s waiting for recognition"
            for start, end in deferred_ranges
        ))
        if translation_stats is not None:
            summary += (
                f"\nTranslation: {translation_stats.completed_captions} completed  |  "
                f"{translation_stats.unsupported_captions} unsupported  |  "
                f"{translation_stats.queued_captions} queued  |  "
                f"{translation_stats.failed_captions} failed  |  "
                f"{translation_stats.deferred_captions} deferred  |  "
                f"{translation_stats.processing_seconds:.2f}s total"
            )
        if speaker_stats is not None:
            summary += (
                f"\nSpeakers: {speaker_stats.completed_segments} labelled  |  "
                f"{speaker_stats.unknown_segments} unknown  |  "
                f"{speaker_stats.queued_segments} queued  |  "
                f"{speaker_stats.failed_segments} failed  |  "
                f"{speaker_stats.processing_seconds:.2f}s total"
            )
        self._performance_details.set_summary(summary)

    @staticmethod
    def _qt_connected_microphone_names() -> set[str]:
        return {device.description() for device in QMediaDevices.audioInputs()}

    @staticmethod
    def _normalized_device_name(name: str) -> str:
        return " ".join(normalize("NFKC", name).casefold().split())

    @classmethod
    def _device_selection_key(cls, device: AudioDevice) -> tuple[str, str]:
        """Identify one logical device even if refresh changes backend indices."""
        return (
            cls._normalized_device_name(device.name),
            cls._normalized_device_name(device.host_api),
        )

    def _handle_connected_microphones_changed(self) -> None:
        """React to microphone connection changes reported by Windows and Qt."""
        if self._close_completed:
            return
        capture = self._session.capture
        if capture is None:
            if self.microphone_source_button.isChecked():
                self.refresh_connected_microphones()
            return
        if not isinstance(capture.device, AudioDevice):
            return
        if self.runtime_state is RuntimeState.STOPPING:
            self._device_refresh_pending = True
            return
        active_name = capture.device.name

        connected_names = {
            self._normalized_device_name(name)
            for name in self._connected_name_provider()
        }
        if self._normalized_device_name(active_name) not in connected_names:
            disconnected_name = active_name
            logger.warning("Active microphone disconnected: %s", disconnected_name)
            self._device_refresh_pending = False

            def finish_disconnect() -> None:
                self.refresh_connected_microphones()
                self.device_status.setText(
                    f"{disconnected_name} was disconnected. "
                    "Microphone capture stopped."
                )
                self.statusBar().showMessage("Microphone disconnected")

            self._stop_microphone(
                StopRequest(
                    after_stop=finish_disconnect,
                    error=MicrophoneCaptureError("The microphone was disconnected."),
                )
            )
            return

        self._device_refresh_pending = True
        logger.info("Audio devices changed while microphone capture is active")
        self.statusBar().showMessage(
            "Audio devices changed; the list will refresh after capture stops"
        )

    def _handle_connected_outputs_changed(self) -> None:
        """React to speaker and headphone connection changes reported by Qt."""
        if self._close_completed:
            return
        capture = self._session.capture
        if capture is None:
            if self.computer_audio_source_button.isChecked() and self._outputs_loaded:
                self.refresh_connected_outputs()
            return
        if not isinstance(capture.device, OutputAudioDevice):
            return
        if self.runtime_state is RuntimeState.STOPPING:
            self._device_refresh_pending = True
            return

        try:
            connected_ids = {
                device.id for device in self._output_device_provider()
            }
        except MicrophoneCaptureError as error:
            logger.warning("Could not verify computer audio devices: %s", error)
            self.statusBar().showMessage("Computer audio device check failed")
            return
        if capture.device.id not in connected_ids:
            logger.warning("Active computer audio device disconnected")
            self._device_refresh_pending = False

            def finish_disconnect() -> None:
                self.refresh_connected_outputs()
                self.device_status.setText(
                    "The selected computer audio device was disconnected. "
                    "Capture stopped."
                )
                self.statusBar().showMessage("Computer audio disconnected")

            self._stop_microphone(
                StopRequest(
                    after_stop=finish_disconnect,
                    error=MicrophoneCaptureError("The computer audio device was disconnected."),
                )
            )
            return

        self._device_refresh_pending = True
        logger.info("Computer audio devices changed while capture is active")
        self.statusBar().showMessage(
            "Computer audio devices changed; the list will refresh after capture stops"
        )

    def _confirm_unsaved_history_close(self, count: int) -> None:
        if self._unsaved_close_dialog is not None:
            self._unsaved_close_dialog.raise_()
            return
        dialog = QMessageBox(QMessageBox.Icon.Warning, "Unsaved history",
                             f"{count} history changes still need to be saved.", parent=self)
        retry = dialog.addButton("Retry", QMessageBox.ButtonRole.AcceptRole)
        keep = dialog.addButton("Keep open", QMessageBox.ButtonRole.RejectRole)
        discard = dialog.addButton("Discard", QMessageBox.ButtonRole.DestructiveRole)
        dialog.setDefaultButton(keep)
        dialog.setEscapeButton(keep)
        dialog.setInformativeText("Retry saving your history before closing, or discard the unsaved changes.")

        def finish(_result: int) -> None:
            self._unsaved_close_dialog = None
            clicked = dialog.clickedButton()
            dialog.deleteLater()
            if clicked is retry:
                if self._session.start_history_retry(self.history_retry_finished.emit):
                    self._close_after_history_retry = True
                    self._render_capture_controls()
            elif clicked is discard:
                self._discard_history_on_close = True
                self.close()

        self._unsaved_close_dialog = dialog
        dialog.finished.connect(finish)
        dialog.open()

    def _finish_close_after_history(self) -> None:
        if self._waiting_for_history_close:
            self._waiting_for_history_close = False
            self.setEnabled(True)
            self.close()

    def closeEvent(self, event: QCloseEvent) -> None:
        """Release audio asynchronously before allowing the window to close."""
        if getattr(self, "_close_completed", True):
            super().closeEvent(event)
            return
        if self._session.history_retry is not None:
            event.ignore()
            self._close_after_history_retry = True
            self.statusBar().showMessage("Waiting for the history save to finish…")
            return
        if self._session.saved_translation is not None:
            event.ignore()
            self._session.saved_translation.cancelled.set()
            self.statusBar().showMessage("Finishing the current translation before closing…")
            return
        if self._session.capture is not None:
            event.ignore()
            self._stop_microphone(StopRequest(close_window=True))
            return
        if self._history_operation is not None:
            event.ignore()
            self._close_after_history_operation = True
            self.statusBar().showMessage("Waiting for the history operation to finish…")
            return
        pending, _ = self._session.pending_history_counts()
        if pending and not self._discard_history_on_close:
            event.ignore()
            self._confirm_unsaved_history_close(pending)
            return
        self._settings_save_timer.stop()
        self._save_interface_settings()
        if not self._history_reader.stop():
            self._waiting_for_history_close = True
            self.setEnabled(False)
            self.statusBar().showMessage("Waiting for history to finish loading…")
            event.ignore()
            return
        self._history_search_timer.stop()
        self._chat_search_timer.stop()
        self._caption_refresh_timer.stop()
        if self._owns_history:
            try:
                self._history.close()
            except sqlite3.Error:
                logger.exception("Could not close the caption history database")
                self._history_reader.resume()
                self._discard_history_on_close = False
                self.statusBar().showMessage("Could not close caption history. Try Close again.")
                event.ignore()
                return
        if self._history_lock is not None:
            self._history_lock.unlock()
        self._close_completed = True
        self._performance_timer.stop()
        self._stop_poll_timer.stop()
        if self._performance_window is not None:
            self._performance_window.close()
        if self._log_window is not None:
            self._log_window.close()
        self.caption_overlay.hide()
        super().closeEvent(event)
        self.application_exit_requested.emit()

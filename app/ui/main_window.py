"""Main desktop window for the application shell."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
import logging
from queue import Empty, SimpleQueue
import sqlite3
from threading import Event, Thread

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QFont, QStandardItemModel
from PySide6.QtMultimedia import QMediaDevices
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QInputDialog,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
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
from app.audio.microphone import (
    CaptionSpeakerUpdate,
    CaptureStartCancelled,
    MicrophoneCaptureError,
    MicrophoneLevelMonitor,
    OriginalCaption,
)
from app.audio.loopback import (
    LoopbackCaptureMonitor,
    LoopbackStartError,
    OutputAudioDevice,
    list_output_devices,
    refresh_output_devices,
)
from app.core.performance import PerformanceReport, format_mebibytes
from app.core.state import (
    CaptureControls,
    RuntimeState,
    RuntimeStateMachine,
    WorkerFailure,
    WorkerStage,
)
from app.history.database import (
    HistoryDatabase,
    HistoryEvent,
    HistoryMessage,
    local_timestamp,
)
from app.speech.recognition import RecognitionStats
from app.speakers.diarization import person_index, person_label
from app.speakers.identification import (
    SPEAKER_MODEL_NAME,
    SPEAKER_MODEL_VERSION,
    RememberedSpeakerProfile,
    SessionSpeakerProfile,
    SpeakerIdentification,
    SpeakerIdentificationStats,
)
from app.speech.vad import (
    VAD_SAMPLE_RATE,
    SpeechEvent,
    SpeechSegment,
    VoiceActivityStats,
)
from app.translation.translator import (
    LocalTranslator,
    TranslationResult,
    TranslationStats,
    translation_target,
)
from app.ui.caption_overlay import CaptionOverlay
from app.ui.chat_view import CaptionChatView
from app.ui.finishing_dialog import FinishingCaptionsDialog
from app.ui.history_sidebar import ConversationSidebar, LIVE_ITEM_KEY
from app.ui.overlay_settings import (
    OverlaySettingsDialog,
    SettingsBackend,
    create_interface_settings,
    load_overlay_appearance,
    load_overlay_geometry,
    save_overlay_appearance,
    save_overlay_geometry,
)
from app.ui.people_dialog import RememberedPeopleDialog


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


@dataclass(frozen=True, slots=True)
class _ActiveCapture:
    device: AudioDevice | OutputAudioDevice
    monitor: MicrophoneLevelMonitor

    @property
    def source(self) -> str:
        return "computer_audio" if isinstance(self.device, OutputAudioDevice) else "microphone"

    @property
    def label(self) -> str:
        return "Computer audio" if isinstance(self.device, OutputAudioDevice) else "Microphone"


@dataclass(slots=True)
class _StopRequest:
    close_window: bool = False
    after_stop: Callable[[], None] | None = None
    error: MicrophoneCaptureError | None = None

    def merge(self, request: "_StopRequest") -> None:
        self.close_window = self.close_window or request.close_window
        self.after_stop = request.after_stop or self.after_stop
        self.error = self.error or request.error


@dataclass(slots=True)
class _CaptureStart:
    cancelled: Event = field(default_factory=Event)
    error: MicrophoneCaptureError | None = None
    optional_failures: list[WorkerFailure] = field(default_factory=list)
    stop_request: _StopRequest = field(default_factory=_StopRequest)


@dataclass(slots=True)
class _CaptureStop:
    origin: RuntimeState
    request: _StopRequest
    thread: Thread = field(init=False)
    error: MicrophoneCaptureError | None = None


@dataclass(slots=True)
class _SavedTranslationRun:
    session_id: int
    cancelled: Event = field(default_factory=Event)
    thread: Thread = field(init=False)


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
        self._runtime = RuntimeStateMachine()
        self._history = history_database or HistoryDatabase()
        self._interface_settings = interface_settings or create_interface_settings()
        recovered_sessions = self._history.recover_interrupted_sessions()
        if recovered_sessions:
            logger.info(
                "Recovered %d interrupted caption session(s)",
                recovered_sessions,
            )
        self._active_history_session_id: int | None = None
        self._viewing_history_session_id: int | None = None
        self._showing_live_conversation = False
        self._history_search_text = ""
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
        self._capture: _ActiveCapture | None = None
        self._device_refresh_pending = False
        self._outputs_loaded = False
        self._completed_speech_chunks = 0
        self._capture_start: _CaptureStart | None = None
        self._capture_stop: _CaptureStop | None = None
        self._finishing_dialog: FinishingCaptionsDialog | None = None
        self._pending_caption_results: SimpleQueue[
            TranslationResult | OriginalCaption | CaptionSpeakerUpdate
        ] = SimpleQueue()
        self._saved_translation: _SavedTranslationRun | None = None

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
        self.queued_captions_ready.connect(self._drain_queued_captions)
        self.saved_translation_updated.connect(
            self._update_visible_translation, Qt.ConnectionType.QueuedConnection
        )
        self.saved_translation_finished.connect(
            self._finish_saved_translation, Qt.ConnectionType.QueuedConnection
        )

        self._media_devices = QMediaDevices(self)
        self._media_devices.audioInputsChanged.connect(
            self._handle_connected_microphones_changed
        )
        self._media_devices.audioOutputsChanged.connect(
            self._handle_connected_outputs_changed
        )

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

        self.language_selector = QComboBox()
        self.language_selector.setObjectName("speechLanguageSelector")
        self.language_selector.addItem("Automatic", userData=None)
        self.language_selector.addItem("French", userData="fr")
        self.language_selector.addItem("English", userData="en")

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
        microphone_layout.addLayout(live_control_layout)
        self.microphone_group.setLayout(microphone_layout)
        self.microphone_group.setMinimumHeight(
            self.microphone_group.minimumSizeHint().height()
        )

        self.caption_chat = CaptionChatView()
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
        self.clear_captions_button = QPushButton("Clear screen")
        self.clear_captions_button.setObjectName("clearCaptionsButton")
        self.clear_captions_button.clicked.connect(self._clear_caption_screen)
        self.remembered_people_button = QPushButton("Remembered people")
        self.remembered_people_button.setObjectName("rememberedPeopleButton")
        self.remembered_people_button.clicked.connect(
            self._open_remembered_people
        )
        self.to_bottom_button = QPushButton("To bottom")
        self.to_bottom_button.setObjectName("toBottomButton")
        self.to_bottom_button.clicked.connect(self.caption_chat.scroll_to_bottom)
        self.sidebar_toggle_button = QPushButton("Hide conversations")
        self.sidebar_toggle_button.setObjectName("sidebarToggleButton")
        self.sidebar_toggle_button.setCheckable(True)
        self.sidebar_toggle_button.setChecked(True)
        self.sidebar_toggle_button.toggled.connect(
            self._set_conversation_sidebar_visible
        )

        chat_actions = QHBoxLayout()
        chat_actions.addWidget(self.overlay_toggle_button)
        chat_actions.addWidget(self.overlay_settings_button)
        chat_actions.addWidget(self.sidebar_toggle_button)
        chat_actions.addWidget(self.remembered_people_button)
        chat_actions.addStretch()
        chat_actions.addWidget(self.to_bottom_button)
        chat_actions.addWidget(self.clear_captions_button)

        self.chat_group = QGroupBox("Live conversation")
        chat_layout = QVBoxLayout(self.chat_group)
        chat_layout.addLayout(chat_actions)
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
        chat_layout.addWidget(
            self.finish_pending_translations_button, alignment=Qt.AlignmentFlag.AlignLeft
        )
        chat_layout.addWidget(self.caption_chat, stretch=1)

        self.conversation_sidebar = ConversationSidebar()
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
        self.conversation_sidebar.refresh_requested.connect(
            self._refresh_conversations_by_user
        )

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
        self.performance_view_selector.addItem(
            "Graphs and detailed metrics (planned)"
        )
        performance_model = self.performance_view_selector.model()
        if isinstance(performance_model, QStandardItemModel):
            planned_item = performance_model.item(1)
            if planned_item is not None:
                planned_item.setEnabled(False)

        self.performance_summary = QLabel("No capture measured yet.")
        self.performance_summary.setObjectName("performanceSummary")
        self.performance_summary.setWordWrap(True)

        performance_selector_layout = QHBoxLayout()
        performance_selector_layout.addWidget(QLabel("View:"))
        performance_selector_layout.addWidget(
            self.performance_view_selector,
            stretch=1,
        )

        performance_group = QGroupBox("Processing settings and performance")
        performance_layout = QVBoxLayout()
        performance_layout.addLayout(chunk_duration_layout)
        performance_layout.addLayout(sensitivity_layout)
        performance_layout.addWidget(self.speaker_identification_checkbox)
        performance_layout.addLayout(speaker_match_layout)
        performance_layout.addLayout(performance_selector_layout)
        performance_layout.addWidget(self.performance_summary)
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

        content = QWidget()
        content.setLayout(layout)
        self.setCentralWidget(content)

        self.refresh_microphones()
        self._restore_interface_settings()
        self._restore_device_selections()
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
        return self._runtime.state

    def _capture_controls(self) -> CaptureControls:
        state = self.runtime_state
        computer_audio = self.computer_audio_source_button.isChecked()
        return CaptureControls(
            state=state,
            owns_capture=self._capture is not None,
            device_available=(
                self._saved_translation is None
                and (
                    isinstance(self.output_selector.currentData(), OutputAudioDevice)
                    if computer_audio
                    else isinstance(self.microphone_selector.currentData(), AudioDevice)
                )
            ),
            cancelling=(
                self._capture_start is not None and self._capture_start.cancelled.is_set()
            ),
            captions_pending=state is RuntimeState.PAUSED and self._caption_work_pending(),
        )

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
            or (state is RuntimeState.STOPPING and self._active_history_session_id is not None)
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
        }.get(state, "Stop")
        self.stop_button.setText("Cancelling…" if controls.cancelling else stop_text)
        self._render_saved_translation_button()

    def _transition_capture(self, state: RuntimeState) -> None:
        self._runtime.transition(state)
        status = {
            RuntimeState.STARTING: "preparing…",
            RuntimeState.RESUMING: "preparing…",
            RuntimeState.LIVE: "listening…",
            RuntimeState.PAUSING: "pausing capture…",
            RuntimeState.PAUSED: "paused",
            RuntimeState.STOPPING: "finishing captions…",
        }.get(state, "stopped")
        self.speech_status.setText(f"Speech detection: {status}")

    def _refresh_conversation_sidebar(
        self,
        selected_key: str | int | None = None,
    ) -> None:
        if selected_key is None:
            selected_key = self.conversation_sidebar.selected_key()
        all_sessions = self._history.list_sessions()
        sessions = (
            self._history.list_sessions(self._history_search_text)
            if self._history_search_text
            else all_sessions
        )
        active_session_id = self._active_history_session_id
        sessions = [
            session for session in sessions if session.id != active_session_id
        ]
        has_saved_sessions = any(
            session.id != active_session_id
            and session.status in {"completed", "incomplete"}
            for session in all_sessions
        )
        self.conversation_sidebar.set_sessions(
            sessions,
            show_live=self._active_history_session_id is not None,
            live_status=(
                "Paused"
                if self._runtime.state
                in {RuntimeState.PAUSING, RuntimeState.PAUSED}
                else "Listening now"
            ),
            selected_key=selected_key,
            has_saved_sessions=has_saved_sessions,
        )
        if self._viewing_history_session_id is None:
            current_key = self.conversation_sidebar.selected_key()
            if current_key == LIVE_ITEM_KEY:
                self._show_live_conversation()
            elif isinstance(current_key, int):
                self._show_saved_conversation(current_key)

    def _show_live_conversation(self, *, scroll_position: int | None = None) -> None:
        session_id = self._active_history_session_id
        if session_id is None:
            return
        self._showing_live_conversation = True
        self._viewing_history_session_id = session_id
        self.chat_group.setTitle(
            "Live conversation · Paused"
            if self._runtime.state is RuntimeState.PAUSED
            else "Live conversation"
        )
        self._load_history_messages(session_id, scroll_position=scroll_position)

    def _show_saved_conversation(
        self, session_id: int, *, scroll_position: int | None = None
    ) -> None:
        session = self._history.get_session(session_id)
        if session is None:
            return
        self._showing_live_conversation = False
        self._viewing_history_session_id = session_id
        status = session.status.capitalize()
        self.chat_group.setTitle(f"{session.title} · {status}")
        self._load_history_messages(session_id, scroll_position=scroll_position)

    def _load_history_messages(
        self, session_id: int, *, scroll_position: int | None = None
    ) -> None:
        self.caption_chat.begin_reload()
        timeline: list[
            tuple[float, int, int, str, HistoryMessage | HistoryEvent]
        ] = []
        for message in self._history.get_messages(session_id):
            timeline.append(
                (
                    self._history_sort_time(message.created_at),
                    1,
                    message.id,
                    "message",
                    message,
                )
            )
        for event in self._history.get_events(session_id):
            if event.event_type not in {"pause", "resume"}:
                continue
            timeline.append(
                (
                    self._history_sort_time(event.occurred_at),
                    0 if event.event_type == "resume" else 2,
                    event.id,
                    "event",
                    event,
                )
            )
        timeline.sort(key=lambda item: item[:3])
        for _occurred_at, _priority, _item_id, kind, item in timeline:
            if kind == "event" and isinstance(item, HistoryEvent):
                self.caption_chat.add_event(
                    "Paused" if item.event_type == "pause" else "Resumed",
                    self._history_message_time(item.occurred_at),
                )
            elif isinstance(item, HistoryMessage):
                self.caption_chat.add_message(
                    original_text=item.original_text,
                    source_language=item.source_language,
                    translated_text=item.translated_text,
                    target_language=item.target_language,
                    speaker=item.speaker_label,
                    timestamp=self._history_message_time(item.created_at),
                    warning=item.warning,
                    session_person_id=item.session_person_id,
                    message_id=item.id,
                    translation_state=item.translation_state,
                )
        self.caption_chat.finish_reload(scroll_position)
        self._render_saved_translation_button()

    def _render_saved_translation_button(self) -> None:
        session_id = self._viewing_history_session_id
        saved = session_id is not None and not self._showing_live_conversation
        button = self.finish_pending_translations_button
        button.setVisible(saved)
        button.setEnabled(
            saved
            and self._capture is None
            and self._saved_translation is None
            and self._history.has_pending_translations(session_id)
        )

    def _start_saved_translation(self) -> None:
        session_id = self._viewing_history_session_id
        if (
            session_id is None
            or self._showing_live_conversation
            or self._capture is not None
            or self._saved_translation is not None
            or not self._history.has_pending_translations(session_id)
        ):
            return
        run = _SavedTranslationRun(session_id)
        run.thread = Thread(
            target=self._translate_saved_messages,
            args=(run,),
            name="saved-caption-translation",
        )
        self._saved_translation = run
        self._render_capture_controls()
        self.statusBar().showMessage("Translating saved captions…")
        try:
            run.thread.start()
        except RuntimeError:
            logger.exception("Could not start saved caption translation")
            self._finish_saved_translation(run, 0, 0, True)

    def _translate_saved_messages(self, run: _SavedTranslationRun) -> None:
        completed = failed = after_id = 0
        database_error = False
        try:
            translator = LocalTranslator()
            while not run.cancelled.is_set():
                messages = self._history.pending_translations(
                    run.session_id, after_id=after_id
                )
                if not messages:
                    break
                for message in messages:
                    if run.cancelled.is_set():
                        break
                    after_id = message.id
                    try:
                        translated = translator.translate(
                            message.original_text,
                            message.source_language,
                            message.target_language or "",
                        )
                    except Exception as error:
                        logger.warning(
                            "Saved caption %d translation failed: %s", message.id, error
                        )
                        translated = None
                        error_text = "Translation failed. You can try again."
                    else:
                        error_text = None
                    state = "failed" if error_text else "complete"
                    if self._history.update_caption_translation(
                        run.session_id,
                        message.id,
                        state=state,
                        translated_text=translated,
                        error=error_text,
                    ):
                        completed += int(error_text is None)
                        failed += int(error_text is not None)
                        self.saved_translation_updated.emit(
                            run.session_id, message.id, translated, state, bool(error_text)
                        )
        except Exception:
            logger.exception("Saved caption translation was interrupted")
            database_error = True
        finally:
            self.saved_translation_finished.emit(run, completed, failed, database_error)

    def _finish_saved_translation(
        self, run: _SavedTranslationRun, completed: int, failed: int, database_error: bool
    ) -> None:
        if self._saved_translation is not run:
            return
        if run.thread.ident is not None:
            run.thread.join()
        self._saved_translation = None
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
            return datetime.fromisoformat(timestamp).astimezone().strftime("%H:%M")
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
        selected_key = self.conversation_sidebar.selected_key()
        self._refresh_conversation_sidebar(selected_key)
        self._show_selected_conversation()

    def _refresh_conversations_by_user(self) -> None:
        """Reload the selected conversation and sidebar on request."""
        selected_key = self.conversation_sidebar.selected_key()
        conversation_scrollbar = self.caption_chat.verticalScrollBar()
        conversation_position = conversation_scrollbar.value()
        sidebar_position = (
            self.conversation_sidebar.list_widget.verticalScrollBar().value()
        )
        self._drain_queued_captions()
        self._refresh_conversation_sidebar(selected_key)
        self._show_selected_conversation(scroll_position=conversation_position)
        QTimer.singleShot(
            0,
            self,
            lambda: self.conversation_sidebar.list_widget.verticalScrollBar().setValue(
                sidebar_position
            ),
        )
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
            self.caption_chat.clear_messages()
            self._render_saved_translation_button()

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
        session = self._history.get_session(session_id)
        if session is None:
            return
        choice = QMessageBox.question(
            self,
            "Delete conversation",
            f'Delete "{session.title}" and all of its saved captions?\n\n'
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
        if self._viewing_history_session_id == session_id:
            self._viewing_history_session_id = None
            self._showing_live_conversation = False
        preferred_key = (
            LIVE_ITEM_KEY if self._active_history_session_id is not None else None
        )
        self._refresh_conversation_sidebar(preferred_key)
        self._show_selected_conversation()
        logger.info("Conversation %d deleted", session_id)
        self.statusBar().showMessage("Conversation deleted")

    def _delete_all_conversations(self) -> None:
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
            deleted = self._history.delete_all_closed_sessions()
        except sqlite3.Error as error:
            QMessageBox.warning(self, "Delete failed", str(error))
            return
        if (
            self._viewing_history_session_id is not None
            and self._viewing_history_session_id != self._active_history_session_id
        ):
            self._viewing_history_session_id = None
            self._showing_live_conversation = False
        preferred_key = (
            LIVE_ITEM_KEY if self._active_history_session_id is not None else None
        )
        self._refresh_conversation_sidebar(preferred_key)
        self._show_selected_conversation()
        logger.info("Deleted %d saved conversation(s)", deleted)
        self.statusBar().showMessage(f"Deleted {deleted} conversation(s)")

    def _maintain_history_database(self) -> None:
        if self._runtime.state not in {RuntimeState.IDLE, RuntimeState.PAUSED}:
            self.statusBar().showMessage(
                "Pause or stop captioning before database maintenance"
            )
            return
        try:
            report = self._history.maintain()
        except sqlite3.Error as error:
            QMessageBox.warning(self, "Maintenance failed", str(error))
            return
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

    def _create_history_session(self, active_source: str) -> int:
        source_label = (
            "Computer audio" if active_source == "computer_audio" else "Microphone"
        )
        preferred_language = self.language_selector.currentData()
        language_mode = preferred_language or "automatic"
        target_language = (
            "en" if preferred_language == "fr" else "fr"
            if preferred_language == "en"
            else None
        )
        title_time = datetime.now().astimezone().strftime("%d %b %Y %H:%M")
        return self._history.create_session(
            title=f"{source_label} · {title_time}",
            audio_source=active_source,
            language_mode=str(language_mode),
            preferred_source_language=preferred_language,
            target_language=target_language,
        )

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

        if selected_key is not None:
            for index, device in enumerate(devices):
                if self._device_selection_key(device) == selected_key:
                    self.microphone_selector.setCurrentIndex(index)
                    break

        self._render_capture_controls()
        noun = "microphone" if len(devices) == 1 else "microphones"
        self.device_status.setText(f"Found {len(devices)} connected {noun}.")
        self.statusBar().showMessage("Ready")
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
        if selected_id is not None:
            for index, device in enumerate(devices):
                if device.id == selected_id:
                    self.output_selector.setCurrentIndex(index)
                    break

        self._render_capture_controls()
        noun = "device" if len(devices) == 1 else "devices"
        self.device_status.setText(
            f"Found {len(devices)} connected computer audio {noun}."
        )
        self.statusBar().showMessage("Ready")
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

    def _remembered_speaker_profiles(
        self,
    ) -> tuple[RememberedSpeakerProfile, ...]:
        profiles = []
        for profile in self._history.list_person_profiles():
            embeddings = []
            for signature in profile.signatures:
                if (
                    signature.model_name != SPEAKER_MODEL_NAME
                    or signature.model_version != SPEAKER_MODEL_VERSION
                ):
                    continue
                embedding = np.frombuffer(signature.embedding, dtype="<f4")
                if embedding.size == signature.dimensions:
                    embeddings.append(embedding.copy())
            if embeddings:
                profiles.append(
                    RememberedSpeakerProfile(
                        profile.id,
                        profile.name,
                        tuple(embeddings),
                    )
                )
        return tuple(profiles)

    def _current_session_speaker_profiles(
        self,
    ) -> tuple[SessionSpeakerProfile, ...]:
        session_id = self._active_history_session_id
        if session_id is None:
            return ()
        profiles = []
        for profile in self._history.list_session_speaker_profiles(session_id):
            embeddings = []
            for signature in profile.signatures:
                if (
                    signature.model_name != SPEAKER_MODEL_NAME
                    or signature.model_version != SPEAKER_MODEL_VERSION
                ):
                    continue
                embedding = np.frombuffer(signature.embedding, dtype="<f4")
                if embedding.size == signature.dimensions:
                    embeddings.append(embedding.copy())
            if embeddings:
                profiles.append(
                    SessionSpeakerProfile(
                        person_index(profile.session_label),
                        profile.person_id,
                        profile.display_name,
                        tuple(embeddings),
                    )
                )
        return tuple(profiles)

    def _create_selected_capture(self) -> _ActiveCapture:
        """Build a fresh capture pipeline for the currently selected source."""

        computer_audio = self.computer_audio_source_button.isChecked()
        speaker_profiles = (
            self._remembered_speaker_profiles()
            if self.speaker_identification_checkbox.isChecked()
            else None
        )
        common_arguments = (
            self.microphone_level_received.emit,
            self.microphone_warning_received.emit,
            self.speech_event_received.emit,
            self.speech_segment_received.emit,
            self._queue_caption_from_worker,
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
            selected_output = self.output_selector.currentData()
            if not isinstance(selected_output, OutputAudioDevice):
                raise MicrophoneCaptureError(
                    "Select a computer audio device first."
                )
            monitor = self._loopback_monitor_factory(
                selected_output, *common_arguments, **speaker_options
            )
            return _ActiveCapture(selected_output, monitor)

        selected_device = self.microphone_selector.currentData()
        if not isinstance(selected_device, AudioDevice):
            raise MicrophoneCaptureError("Select a microphone first.")
        monitor = self._monitor_factory(
            selected_device.input_indices, *common_arguments, **speaker_options
        )
        return _ActiveCapture(selected_device, monitor)

    def toggle_microphone(self) -> None:
        """Start a new caption session for the selected audio source."""
        if not self._capture_controls().can_start:
            return

        try:
            capture = self._create_selected_capture()
        except MicrophoneCaptureError as error:
            self.statusBar().showMessage(str(error))
            return

        if self.runtime_state is RuntimeState.ERROR:
            self._transition_capture(RuntimeState.IDLE)
        self._capture = capture
        monitor = capture.monitor
        if isinstance(monitor, MicrophoneLevelMonitor):
            monitor.failure_callback = self.worker_failure_received.emit
            monitor.original_caption_callback = self._queue_caption_from_worker
            monitor.caption_speaker_callback = self._queue_caption_from_worker
        self._transition_capture(RuntimeState.STARTING)
        self._begin_capture_start(capture)

    def _begin_capture_start(self, capture: _ActiveCapture) -> None:
        attempt = _CaptureStart()
        self._capture_start = attempt
        self._render_capture_controls()
        self.device_status.setText(f"Preparing captions for {capture.device.name}…")
        self.statusBar().showMessage("Preparing captions…")
        thread = Thread(
            target=self._prepare_capture_in_background,
            args=(capture.monitor, attempt),
            name="capture-start-worker",
            daemon=True,
        )
        try:
            thread.start()
        except RuntimeError as error:
            attempt.error = MicrophoneCaptureError(str(error))
            self._finish_capture_start(attempt)

    def _prepare_capture_in_background(
        self, monitor: MicrophoneLevelMonitor, attempt: _CaptureStart
    ) -> None:
        try:
            if isinstance(monitor, MicrophoneLevelMonitor):
                monitor.start(cancel_event=attempt.cancelled, defer_audio=True)
            else:
                monitor.start()
        except MicrophoneCaptureError as error:
            attempt.error = error
        except Exception as error:
            logger.exception("Audio preparation failed")
            attempt.error = MicrophoneCaptureError(f"Audio preparation failed. {error}")
        finally:
            self.capture_start_finished.emit(attempt)

    def _finish_capture_start(self, attempt: _CaptureStart) -> None:
        if self._capture_start is not attempt:
            return
        self._capture_start = None
        capture = self._capture
        assert capture is not None
        monitor = capture.monitor
        resuming = self._runtime.state is RuntimeState.RESUMING
        request = attempt.stop_request
        error = request.error or attempt.error
        if isinstance(error, CaptureStartCancelled):
            error = None
        failure = monitor.fatal_failure if isinstance(monitor, MicrophoneLevelMonitor) else None
        if failure is not None:
            error = MicrophoneCaptureError(failure.description)

        if error is None and not attempt.cancelled.is_set():
            try:
                if resuming:
                    session_id = self._active_history_session_id
                    assert session_id is not None
                    self._history.resume_session(session_id)
                else:
                    self._active_history_session_id = self._create_history_session(capture.source)
            except (sqlite3.Error, ValueError):
                logger.exception("Conversation history could not be opened for capture")
                error = MicrophoneCaptureError("Local conversation history could not be started.")

        if error is not None or attempt.cancelled.is_set():
            request.error = error
            self._stop_microphone(request)
            self.device_status.setText(str(error) if error else "Releasing prepared audio resources…")
            return

        self._transition_capture(RuntimeState.LIVE)
        self._showing_live_conversation = True
        self._viewing_history_session_id = self._active_history_session_id
        self.chat_group.setTitle("Live conversation")
        self._refresh_conversation_sidebar(LIVE_ITEM_KEY)
        self._render_capture_controls()
        self.device_status.setText(
            f"Listening to {capture.device.name}. Audio is not saved."
        )
        self.statusBar().showMessage(f"{capture.label} active")
        if resuming:
            self.caption_overlay.set_paused(False)
            logger.info("Caption session resumed")
        else:
            self._completed_speech_chunks = 0
            self.speech_turn_status.setText("Completed speech chunks: 0")
            self.caption_chat.clear_messages()
            self.caption_overlay.clear_message()
            self.performance_summary.setText("Measuring performance…")
        if isinstance(monitor, MicrophoneLevelMonitor):
            monitor.enable_audio()
        for failure in attempt.optional_failures:
            self._show_worker_failure(monitor, failure)
        self._performance_timer.start()
        self._update_performance_stats()

    def _toggle_pause_resume(self) -> None:
        controls = self._capture_controls()
        if not controls.can_pause_or_resume:
            return
        if controls.state is RuntimeState.LIVE:
            self._stop_microphone(pause=True)
        else:
            self._resume_microphone()

    def _stop_session(self) -> None:
        if self._capture_controls().can_stop:
            self._stop_microphone()

    def _resume_microphone(self) -> None:
        """Resume capture while the existing caption queue keeps working."""

        capture = self._capture
        if self.runtime_state is not RuntimeState.PAUSED or capture is None:
            return
        self._transition_capture(RuntimeState.RESUMING)
        self._begin_capture_start(capture)

    def _stop_microphone(
        self,
        request: _StopRequest | None = None,
        *,
        pause: bool = False,
    ) -> None:
        """Stop capture in the background so the interface remains responsive."""
        request = request or _StopRequest()
        if self._capture_start is not None:
            self._capture_start.cancelled.set()
            self._capture_start.stop_request.merge(request)
            self._render_capture_controls()
            self.statusBar().showMessage("Cancelling audio preparation…")
            return

        if self._capture_stop is not None:
            self._capture_stop.request.merge(request)
            if self._finishing_dialog is not None:
                self._finishing_dialog.set_closing_application(
                    self._capture_stop.request.close_window
                )
            return

        capture = self._capture
        if capture is None:
            if request.close_window:
                self.close()
            return

        target = RuntimeState.PAUSING if pause else RuntimeState.STOPPING
        if not self._runtime.can_transition(target):
            return
        stop = _CaptureStop(self.runtime_state, request)
        self._transition_capture(target)
        if not pause:
            self._performance_timer.stop()
        self.input_level.setValue(0)
        self._render_capture_controls()
        self.statusBar().showMessage(
            "Pausing audio capture… queued captions will keep processing."
            if pause
            else "Finishing accepted captions…"
        )
        monitor = capture.monitor
        if isinstance(monitor, LoopbackCaptureMonitor) and monitor.is_running:
            self.statusBar().showMessage(
                "Releasing the computer audio device and finishing accepted captions…"
            )

        stop.thread = Thread(
            target=self._stop_monitor_in_background,
            args=(monitor, stop, pause),
            name="microphone-stop-worker",
            daemon=True,
        )
        self._capture_stop = stop
        stop.thread.start()
        self._stop_poll_timer.start()
        if not pause:
            QTimer.singleShot(200, self, lambda: self._show_finishing_dialog_if_needed(stop))

    def _stop_monitor_in_background(
        self, monitor: MicrophoneLevelMonitor, stop: _CaptureStop, pause: bool
    ) -> None:
        try:
            if pause:
                monitor.pause()
            else:
                monitor.stop()
        except MicrophoneCaptureError as error:
            stop.error = error
            logger.exception("Audio capture did not %s cleanly", "pause" if pause else "stop")

    def _show_finishing_dialog_if_needed(self, stop: _CaptureStop) -> None:
        if (
            stop is not self._capture_stop
            or not stop.thread.is_alive()
            or self._finishing_dialog is not None
        ):
            return
        dialog = FinishingCaptionsDialog(
            self,
            closing_application=stop.request.close_window,
            can_defer_translation=callable(
                getattr(self._capture.monitor, "defer_pending_translations", None)
            ) if self._capture is not None else False,
        )
        dialog.finish_now_requested.connect(self._skip_remaining_captions)
        dialog.defer_translation_requested.connect(self._defer_pending_translations)
        self._finishing_dialog = dialog
        self._update_finishing_dialog()
        dialog.open()

    def _poll_microphone_stop(self) -> None:
        stop = self._capture_stop
        if stop is None:
            self._stop_poll_timer.stop()
            return
        if stop.thread.is_alive():
            self._update_finishing_dialog()
            return
        stop.thread.join(timeout=0.0)
        self._finish_microphone_stop(stop)

    def _update_finishing_dialog(self) -> None:
        dialog = self._finishing_dialog
        capture = self._capture
        if dialog is None or capture is None:
            return
        monitor = capture.monitor
        if isinstance(monitor, LoopbackCaptureMonitor) and monitor.is_releasing_device:
            dialog.update_progress(remaining_captions=0, estimated_seconds=None)
            return
        recognition_stats = getattr(monitor, "recognition_stats", None)
        translation_stats = getattr(monitor, "translation_stats", None)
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
        remaining = recognition_remaining + translation_remaining
        if remaining <= 0:
            dialog.update_progress(
                remaining_captions=0,
                estimated_seconds=None,
            )
            return

        estimated_seconds = (
            recognition_estimate
            + translation_estimate
            + (0 if dialog.translations_deferred else recognition_remaining * translation_average)
        )
        dialog.update_progress(
            remaining_captions=remaining,
            estimated_seconds=estimated_seconds,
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
        capture = self._capture
        if capture is None or self.runtime_state is not RuntimeState.STOPPING:
            return
        cancel = getattr(capture.monitor, "cancel_pending_captions", None)
        cancelled = int(cancel()) if callable(cancel) else 0
        logger.info("User skipped %d queued caption(s) during shutdown", cancelled)
        if self._finishing_dialog is not None:
            self._finishing_dialog.show_finishing_current_caption()

    def _defer_pending_translations(self) -> None:
        capture = self._capture
        if capture is None or self.runtime_state is not RuntimeState.STOPPING:
            return
        defer = getattr(capture.monitor, "defer_pending_translations", None)
        if callable(defer):
            defer()
            logger.info("User deferred pending translations during shutdown")
            if self._finishing_dialog is not None:
                self._finishing_dialog.show_translations_deferred()

    def _finish_microphone_stop(self, stop: _CaptureStop) -> None:
        capture = self._capture
        assert capture is not None
        monitor = capture.monitor
        dialog = self._finishing_dialog
        pausing = self.runtime_state is RuntimeState.PAUSING
        request = stop.request
        show_ready = not request.close_window and request.after_stop is None
        stop_error = request.error or stop.error
        worker_failure = (
            monitor.fatal_failure if isinstance(monitor, MicrophoneLevelMonitor) else None
        )
        if worker_failure is not None:
            stop_error = MicrophoneCaptureError(worker_failure.description)

        # On final Stop, every worker is finished. On Pause, only capture and
        # VAD are stopped, so results may continue arriving from the caption
        # workers after this immediate handoff drain.
        self._drain_queued_captions()

        self._stop_poll_timer.stop()
        self._capture_stop = None
        self._finishing_dialog = None
        if dialog is not None:
            dialog.accept()
            dialog.deleteLater()

        if not pausing:
            self._show_performance_report(
                monitor.performance_report,
                monitor.voice_activity_stats,
                monitor.recognition_stats,
                monitor.translation_stats,
                getattr(monitor, "speaker_identification_stats", None),
            )

        if pausing and stop_error is None:
            history_session_id = self._active_history_session_id
            if history_session_id is not None:
                try:
                    self._history.pause_session(history_session_id)
                except (sqlite3.Error, ValueError) as error:
                    logger.exception("Caption history session could not be paused")
                    stop_error = MicrophoneCaptureError(
                        "The session history could not be paused safely."
                    )
                    stop_error.__cause__ = error

        if pausing and stop_error is not None:
            # Caption workers are still alive after Pause. Finish their drain
            # before releasing this session, even when saving Pause failed.
            self._transition_capture(RuntimeState.ERROR)
            request.error = stop_error
            self._stop_microphone(request)
            return

        if pausing:
            self._transition_capture(RuntimeState.PAUSED)
            self.device_status.setText(
                "Paused. New audio is not captured; queued captions are still processing."
            )
            self.statusBar().showMessage("Caption session paused")
            self.chat_group.setTitle("Live conversation · Paused")
            self.caption_overlay.set_paused(True)
            self._render_capture_controls()
            self._refresh_conversation_sidebar(LIVE_ITEM_KEY)
            logger.info(
                "Caption session paused; queued captions continue processing"
            )
            if request.close_window or request.after_stop is not None:
                self._stop_microphone(request)
            return

        history_session_id = self._active_history_session_id
        if history_session_id is not None:
            history_status = "incomplete" if stop_error is not None else "completed"
            try:
                self._history.finish_session(
                    history_session_id,
                    status=history_status,
                )
            except sqlite3.Error:
                logger.exception("Caption history session could not be finished")
                self.statusBar().showMessage("History database error")
            self._active_history_session_id = None
            if self._showing_live_conversation:
                self._showing_live_conversation = False
                self._viewing_history_session_id = history_session_id
                session = self._history.get_session(history_session_id)
                if session is not None:
                    self.chat_group.setTitle(
                        f"{session.title} · {session.status.capitalize()}"
                    )
            self._refresh_conversation_sidebar(
                self._viewing_history_session_id
            )

        self._capture = None
        if stop_error is not None:
            self._transition_capture(RuntimeState.ERROR)
            self.device_status.setText(str(stop_error))
            if isinstance(stop_error, LoopbackStartError) and stop.origin is RuntimeState.STARTING:
                self.statusBar().showMessage("Computer audio could not start")
            elif stop.origin is RuntimeState.STARTING:
                self.statusBar().showMessage("Audio capture could not start")
            elif stop.origin is RuntimeState.RESUMING:
                self.statusBar().showMessage("Audio capture could not resume")
            elif isinstance(monitor, LoopbackCaptureMonitor):
                self.statusBar().showMessage("Computer audio stop warning")
            else:
                self.statusBar().showMessage("Microphone stop warning")
        else:
            self._transition_capture(RuntimeState.IDLE)
        if stop_error is None and show_ready:
            if stop.origin is RuntimeState.STARTING:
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
        if worker_failure is not None:
            logger.error("Session ended after a worker failure. %s", worker_failure.description)
            self.device_status.setText(worker_failure.description)
            self.statusBar().showMessage(worker_failure.summary)
        if request.close_window:
            self.close()

    def _set_microphone_level(self, level: float) -> None:
        if self.runtime_state is RuntimeState.LIVE:
            self.input_level.setValue(int(round(level)))

    def _show_microphone_warning(self, warning: str) -> None:
        capture = self._capture
        if capture is None:
            return
        source_name = capture.label
        logger.warning("%s pipeline warning: %s", source_name, warning)
        self.statusBar().showMessage(f"{source_name} warning: {warning}")

    def _show_worker_failure(
        self, monitor: MicrophoneLevelMonitor, failure: WorkerFailure
    ) -> None:
        if self._capture is None or monitor is not self._capture.monitor:
            return
        if self._capture_start is not None:
            if not failure.requires_stop:
                self._capture_start.optional_failures.append(failure)
            return

        if failure.requires_stop:
            if self._capture_stop is None:
                self._stop_microphone()
            first_failure = monitor.fatal_failure or failure
            self.device_status.setText(first_failure.description)
            self.statusBar().showMessage(
                f"{first_failure.summary}. Finishing accepted captions…"
            )
        else:
            logger.warning("%s", failure.description)
            if self._capture_stop is None and monitor.fatal_failure is None:
                fallback = (
                    "Original captions are still available."
                    if failure.stage is WorkerStage.TRANSLATION
                    else "Affected captions show Unknown speakers."
                )
                self.device_status.setText(f"{failure.summary}. {fallback}")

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

    def _queue_caption_from_worker(
        self, result: TranslationResult | OriginalCaption | CaptionSpeakerUpdate
    ) -> None:
        """Hand a worker result to the UI without losing it during shutdown."""
        self._pending_caption_results.put(result)
        self.queued_captions_ready.emit()

    def _drain_queued_captions(self) -> None:
        """Display all worker results currently waiting for the UI thread."""
        while True:
            try:
                result = self._pending_caption_results.get_nowait()
            except Empty:
                return
            if isinstance(result, OriginalCaption):
                recognition = result.recognition
                target = (
                    translation_target(recognition.language)
                    if recognition.text.strip() and not (recognition.skipped or recognition.error)
                    else None
                )
                self._show_caption(
                    TranslationResult(recognition, None, target, 0.0, speaker=result.speaker),
                    translation_state="pending" if target else "none",
                )
            elif isinstance(result, CaptionSpeakerUpdate):
                self._apply_live_speaker(result)
            else:
                self._show_caption(result)

    def _show_caption(
        self, result: TranslationResult, *, translation_state: str | None = None
    ) -> None:
        recognition = result.recognition
        if recognition.live_chunk_key is not None and translation_state is None:
            self._apply_live_translation(result)
            return
        created_at = local_timestamp()
        warning = bool(recognition.skipped or recognition.error or result.error)
        speaker_label, session_person_id, message_id = self._save_caption_to_history(
            result, created_at, translation_state
        )
        original_text = recognition.text or "[no speech recognized]"
        timestamp = self._history_message_time(created_at)
        message = dict(
            original_text=original_text,
            source_language=recognition.language,
            translated_text=result.translated_text,
            target_language=result.target_language,
            speaker=speaker_label,
            timestamp=timestamp,
            warning=warning,
            message_id=message_id,
            translation_state=translation_state or "none",
        )
        if self._showing_live_conversation:
            self.caption_chat.add_message(
                **message, session_person_id=session_person_id
            )
        self.caption_overlay.set_message(**message)

        if recognition.skipped or recognition.error:
            self.statusBar().showMessage("Caption warning")
        elif result.error:
            self.statusBar().showMessage("Translation warning")
        logger.info(
            "Caption saved: source=%s, target=%s, original characters=%d, recognition=%.3fs",
            recognition.language or "unknown",
            result.target_language or "unavailable",
            len(recognition.text),
            recognition.processing_seconds,
        )

    def _apply_live_translation(self, result: TranslationResult) -> None:
        session_id = self._active_history_session_id
        key = result.recognition.live_chunk_key
        if (
            session_id is None or key is None or result.target_language is None
            or result.deferred
        ):
            return
        if result.translated_text:
            state = "complete"
        elif result.skipped:
            state = "skipped"
        elif result.error is not None:
            state = "failed"
        else:
            return
        try:
            message_id = self._history.live_caption_id(session_id, key)
            if message_id is None or not self._history.update_caption_translation(
                session_id,
                message_id,
                state=state,
                translated_text=result.translated_text,
                error=result.error,
            ):
                return
        except sqlite3.Error:
            logger.exception("Translation could not be saved to local history")
            self.statusBar().showMessage("Translation history save failed")
            return
        warning = result.error is not None
        self._update_visible_translation(
            session_id, message_id, result.translated_text, state, warning
        )
        self.caption_overlay.update_translation(
            message_id, result.translated_text, state, warning
        )
        logger.info(
            "Caption translation %s: message=%d, target=%s, translation=%.3fs",
            state, message_id, result.target_language, result.processing_seconds,
        )

    def _update_visible_translation(
        self, session_id: int, message_id: int, text: str | None, state: str, warning: bool
    ) -> None:
        if self._viewing_history_session_id == session_id:
            self.caption_chat.update_translation(message_id, text, state, warning)

    def _apply_live_speaker(self, result: CaptionSpeakerUpdate) -> None:
        session_id = self._active_history_session_id
        if session_id is None:
            return
        try:
            message_id = self._history.live_caption_id(session_id, result.chunk_key)
            if message_id is None:
                return
            speaker_label, session_person_id = self._save_speaker_identity(
                session_id, result.speaker
            )
            self._history.update_caption_speaker(
                session_id, message_id, speaker_label, session_person_id
            )
        except sqlite3.Error:
            logger.exception("Caption speaker could not be saved to local history")
            return
        if self._viewing_history_session_id == session_id:
            self.caption_chat.update_speaker(message_id, speaker_label, session_person_id)
        self.caption_overlay.update_speaker(message_id, speaker_label)

    def _save_speaker_identity(
        self, session_id: int | None, speaker: SpeakerIdentification | None
    ) -> tuple[str, int | None]:
        source_label = self._capture.label if self._capture is not None else "Speaker"
        speaker_label = speaker.label if speaker is not None else source_label
        session_person_id: int | None = None
        if session_id is not None and speaker is not None and speaker.session_speaker_index is not None:
            try:
                session_person_id = self._history.upsert_session_person(
                    session_id=session_id,
                    session_label=person_label(speaker.session_speaker_index),
                    person_id=speaker.remembered_person_id,
                    confidence=speaker.confidence,
                )
                if speaker.embedding is not None:
                    embedding = np.asarray(speaker.embedding, dtype="<f4")
                    self._history.add_session_voice_signature(
                        session_person_id=session_person_id,
                        embedding=embedding.tobytes(),
                        model_name=SPEAKER_MODEL_NAME,
                        model_version=SPEAKER_MODEL_VERSION,
                        dimensions=embedding.size,
                        quality_score=speaker.confidence,
                    )
                session_person = self._history.get_session_person(
                    session_person_id
                )
                if session_person and session_person.display_name:
                    speaker_label = session_person.display_name
            except (sqlite3.Error, ValueError):
                logger.exception("Speaker signature could not be saved")
                session_person_id = None
        return speaker_label, session_person_id

    def _save_caption_to_history(
        self,
        result: TranslationResult,
        created_at: str,
        translation_state: str | None,
    ) -> tuple[str, int | None, int | None]:
        session_id = self._active_history_session_id
        speaker_label, session_person_id = self._save_speaker_identity(
            session_id, result.speaker
        )
        if session_id is None:
            return speaker_label, session_person_id, None
        recognition = result.recognition
        try:
            message_id = self._history.add_message(
                session_id=session_id,
                session_person_id=session_person_id,
                speaker_label=speaker_label,
                start_offset_seconds=(
                    recognition.start_sample / VAD_SAMPLE_RATE
                ),
                end_offset_seconds=(
                    recognition.end_sample / VAD_SAMPLE_RATE
                ),
                source_language=recognition.language,
                language_confidence=recognition.language_probability,
                original_text=recognition.text or "[no speech recognized]",
                target_language=result.target_language,
                translated_text=result.translated_text,
                warning=bool(
                    recognition.skipped or recognition.error or result.error
                ),
                error_text=recognition.error or result.error,
                created_at=created_at,
                live_chunk_key=recognition.live_chunk_key,
                translation_state=translation_state,
            )
        except sqlite3.Error:
            logger.exception("Caption could not be saved to local history")
            self.statusBar().showMessage("Caption history save failed")
            message_id = None
        return speaker_label, session_person_id, message_id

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
        monitor = self._capture.monitor if self._capture is not None else None
        speaker_worker = getattr(monitor, "speaker_worker", None)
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
        save_overlay_appearance(
            self._interface_settings,
            self.caption_overlay.appearance,
        )
        self._interface_settings.sync()

    def _save_overlay_settings(self) -> None:
        save_overlay_appearance(
            self._interface_settings,
            self.caption_overlay.appearance,
        )
        save_overlay_geometry(
            self._interface_settings,
            self.caption_overlay.saveGeometry(),
        )

    def _handle_overlay_hidden_by_user(self) -> None:
        self.overlay_toggle_button.setChecked(False)

    def _set_conversation_sidebar_visible(self, visible: bool) -> None:
        if visible:
            self.conversation_sidebar.show()
            total_width = max(1, self.conversation_splitter.width())
            sidebar_width = min(self._expanded_sidebar_width, total_width - 1)
            self.conversation_splitter.setSizes(
                [sidebar_width, max(1, total_width - sidebar_width)]
            )
            self.sidebar_toggle_button.setText("Hide conversations")
            return

        sizes = self.conversation_splitter.sizes()
        if sizes and sizes[0] > 0:
            self._expanded_sidebar_width = sizes[0]
        self.conversation_sidebar.hide()
        self.sidebar_toggle_button.setText("Show conversations")

    @staticmethod
    def _safe_setting_int(value: object, default: int) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _safe_setting_bool(value: object, default: bool) -> bool:
        if value is None:
            return default
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)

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
            self._safe_setting_int(
                self._interface_settings.value("ui/max_speech_chunk", 30),
                30,
            )
        )
        self.speech_sensitivity_slider.setValue(
            self._safe_setting_int(
                self._interface_settings.value("ui/speech_sensitivity", 5),
                5,
            )
        )
        self.speaker_identification_checkbox.setChecked(
            self._safe_setting_bool(
                self._interface_settings.value(
                    "ui/speaker_identification",
                    False,
                ),
                False,
            )
        )
        self.speaker_match_slider.setValue(
            self._safe_setting_int(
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

        overlay_visible = self._safe_setting_bool(
            self._interface_settings.value("ui/overlay_visible", False),
            False,
        )
        self.overlay_toggle_button.setChecked(overlay_visible)
        self._expanded_sidebar_width = max(
            230,
            min(
                320,
                self._safe_setting_int(
                    self._interface_settings.value("ui/sidebar_width", 260),
                    260,
                ),
            ),
        )
        sidebar_visible = self._safe_setting_bool(
            self._interface_settings.value("ui/sidebar_visible", True),
            True,
        )
        self.sidebar_toggle_button.setChecked(sidebar_visible)
        self._set_conversation_sidebar_visible(sidebar_visible)

    def _restore_device_selections(self) -> None:
        """Restore connected devices without selecting stale endpoints."""
        microphone_name = self._normalized_device_name(
            str(self._interface_settings.value("ui/microphone_name", ""))
        )
        microphone_host_api = self._normalized_device_name(
            str(self._interface_settings.value("ui/microphone_host_api", ""))
        )
        if microphone_name:
            for index in range(self.microphone_selector.count()):
                device = self.microphone_selector.itemData(index)
                if not isinstance(device, AudioDevice):
                    continue
                name, host_api = self._device_selection_key(device)
                if name == microphone_name and (
                    not microphone_host_api or host_api == microphone_host_api
                ):
                    self.microphone_selector.setCurrentIndex(index)
                    break

        output_id = str(
            self._interface_settings.value("ui/output_device_id", "")
        )
        output_name = self._normalized_device_name(
            str(self._interface_settings.value("ui/output_device_name", ""))
        )
        fallback_index = -1
        for index in range(self.output_selector.count()):
            device = self.output_selector.itemData(index)
            if not isinstance(device, OutputAudioDevice):
                continue
            if output_id and device.id == output_id:
                self.output_selector.setCurrentIndex(index)
                break
            if (
                fallback_index < 0
                and output_name
                and self._normalized_device_name(device.name) == output_name
            ):
                fallback_index = index
        else:
            if fallback_index >= 0:
                self.output_selector.setCurrentIndex(fallback_index)

    def _save_interface_settings(self) -> None:
        sizes = self.conversation_splitter.sizes()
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
            "ui/sidebar_visible", self.sidebar_toggle_button.isChecked()
        )
        self._interface_settings.setValue(
            "ui/overlay_visible", self.overlay_toggle_button.isChecked()
        )
        self._save_overlay_settings()

    def _clear_caption_screen(self) -> None:
        self.caption_chat.clear_messages()
        self.caption_overlay.clear_message()
        logger.info("Visible caption messages cleared")
        self.statusBar().showMessage("Caption screen cleared")

    def _update_performance_stats(self) -> None:
        capture = self._capture
        if capture is None:
            return
        monitor = capture.monitor
        if isinstance(monitor, MicrophoneLevelMonitor) and self._runtime.state in {
            RuntimeState.LIVE, RuntimeState.PAUSED,
        }:
            monitor.check_worker_health(
                capture_active=self._runtime.state is RuntimeState.LIVE
            )
        if self._runtime.state is RuntimeState.PAUSED:
            self._render_capture_controls()
        self._show_performance_report(
            monitor.performance_report,
            monitor.voice_activity_stats,
            monitor.recognition_stats,
            monitor.translation_stats,
            getattr(monitor, "speaker_identification_stats", None),
        )

    def _caption_work_pending(self) -> bool:
        monitor = self._capture.monitor if self._capture is not None else None
        if getattr(monitor, "has_pending_captions", False):
            return True
        for attribute, queued, active in (
            ("recognition_stats", "queued_segments", "active_segments"),
            ("speaker_identification_stats", "queued_segments", "active_segments"),
            ("translation_stats", "queued_captions", "active_captions"),
        ):
            stats = getattr(monitor, attribute, None)
            if getattr(stats, queued, 0) or getattr(stats, active, 0):
                return True
        return False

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
        self.performance_summary.setText(summary)

    @staticmethod
    def _qt_connected_microphone_names() -> set[str]:
        return {device.description() for device in QMediaDevices.audioInputs()}

    @staticmethod
    def _normalized_device_name(name: str) -> str:
        return " ".join(name.casefold().split())

    @classmethod
    def _device_selection_key(cls, device: AudioDevice) -> tuple[str, str]:
        """Identify one logical device even if refresh changes backend indices."""
        return (
            cls._normalized_device_name(device.name),
            cls._normalized_device_name(device.host_api),
        )

    def _handle_connected_microphones_changed(self) -> None:
        """React to microphone connection changes reported by Windows and Qt."""
        capture = self._capture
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
                _StopRequest(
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
        capture = self._capture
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
                _StopRequest(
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

    def closeEvent(self, event: QCloseEvent) -> None:
        """Release audio asynchronously before allowing the window to close."""
        if self._saved_translation is not None:
            event.ignore()
            self._saved_translation.cancelled.set()
            self.statusBar().showMessage("Finishing the current translation before closing…")
            return
        if self._capture is not None:
            event.ignore()
            self._stop_microphone(_StopRequest(close_window=True))
            return
        self._save_interface_settings()
        self.caption_overlay.hide()
        super().closeEvent(event)
        self.application_exit_requested.emit()



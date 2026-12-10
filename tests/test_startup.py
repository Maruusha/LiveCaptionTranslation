"""Startup tests for the first PySide6 application shell."""

import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox

from app import APP_NAME, APP_VERSION
from app.audio.devices import AudioDevice
from app.audio.loopback import OutputAudioDevice
from app.audio.microphone import MicrophoneCaptureError
from app.audio.pipeline import OriginalCaption
from app.core.performance import PerformanceReport
from app.core.session import CAPTION_VIEW_BATCH, MAX_CAPTION_VIEW_EVENTS, CaptionHistoryRefresh
from app.core.state import RuntimeState, WorkerFailure, WorkerStage
from app.history.database import HistoryDatabase
from app.main import create_application
from app.speech.recognition import RecognitionResult, RecognitionStats
from app.speakers.identification import SpeakerIdentification, SpeakerIdentificationStats
from app.speech.vad import SpeechEvent, VoiceActivityStats
from app.translation.translator import TranslationResult, TranslationStats
from app.ui.history_sidebar import LIVE_ITEM_KEY, MESSAGE_MATCH_ROLE
from app.ui.main_window import HISTORY_PAGE_SIZE, HistoryInUseError, MainWindow
from app.ui.caption_overlay import OverlayAppearance
from app.ui.overlay_settings import MemorySettings


class FakeMicrophoneMonitor:
    def __init__(
        self,
        device_index,
        level_callback,
        warning_callback,
        speech_event_callback,
        speech_segment_callback,
        caption_callback,
        recognition_language,
        max_segment_seconds,
        speech_threshold,
    ) -> None:
        self.device_index = device_index
        self.level_callback = level_callback
        self.warning_callback = warning_callback
        self.started = False
        self.stopped = False
        self.paused = False
        self.start_calls = 0
        self.pause_calls = 0
        self.speech_event_callback = speech_event_callback
        self.speech_segment_callback = speech_segment_callback
        self.caption_callback = caption_callback
        self.recognition_language = recognition_language
        self.max_segment_seconds = max_segment_seconds
        self.speech_threshold = speech_threshold
        self.processing_worker = SimpleNamespace(
            stats=SimpleNamespace(output_seconds=3.2)
        )
        self.performance_report = PerformanceReport(
            elapsed_seconds=65.0,
            average_cpu_percent=2.5,
            memory_start_bytes=100 * 1024 * 1024,
            memory_end_bytes=104 * 1024 * 1024,
            peak_memory_bytes=110 * 1024 * 1024,
        )
        self.voice_activity_stats = VoiceActivityStats(
            model_load_seconds=0.75,
            processed_windows=100,
            processed_audio_seconds=3.2,
            inference_seconds=0.02,
            speech_starts=2,
            speech_ends=2,
            completed_segments=2,
            filtered_short_segments=1,
        )
        self.recognition_stats = RecognitionStats(
            queued_segments=0,
            active_segments=0,
            active_elapsed_seconds=0.0,
            completed_segments=2,
            failed_segments=0,
            processing_seconds=1.2,
        )
        self.translation_stats = TranslationStats(
            queued_captions=0,
            active_captions=0,
            active_elapsed_seconds=0.0,
            completed_captions=2,
            unsupported_captions=0,
            failed_captions=0,
            processing_seconds=0.3,
        )

    def start(self) -> None:
        self.started = True
        self.paused = False
        self.start_calls += 1

    def pause(self) -> None:
        self.paused = True
        self.pause_calls += 1

    def stop(self) -> None:
        self.stopped = True


def wait_until(predicate, timeout: float = 2.0) -> None:
    deadline = monotonic() + timeout
    application = QApplication.instance()
    while monotonic() < deadline:
        if predicate():
            return
        if application is not None:
            application.processEvents()
        sleep(0.01)
    assert predicate()


def microphone_fixture() -> list[AudioDevice]:
    return [
        AudioDevice(
            index=12,
            name="Test Microphone",
            host_api="Windows WASAPI",
            max_input_channels=2,
            default_sample_rate=48_000.0,
            is_default=True,
        )
    ]


def start_capture(window: MainWindow) -> None:
    window.start_stop_button.click()
    wait_until(lambda: window.runtime_state in {RuntimeState.LIVE, RuntimeState.ERROR})


def output_fixture() -> list[OutputAudioDevice]:
    return [
        OutputAudioDevice(
            id="speaker-1",
            name="Test Headphones",
            is_default=True,
        )
    ]


def test_application_has_expected_metadata() -> None:
    application = create_application(["live-caption-translation-test"])

    assert isinstance(application, QApplication)
    assert application.applicationName() == APP_NAME
    assert application.applicationVersion() == APP_VERSION
    assert not application.quitOnLastWindowClosed()


def test_main_window_starts_ready() -> None:
    create_application(["live-caption-translation-test"])
    window = MainWindow(device_provider=microphone_fixture)

    assert window.windowTitle() == APP_NAME
    assert window.minimumWidth() == 900
    assert window.minimumHeight() == 640
    assert window.width() >= 1050
    assert window.height() >= 760
    assert window.statusBar().currentMessage() == "Ready"
    assert window.centralWidget() is not None
    assert window.microphone_selector.count() == 1
    assert window.microphone_selector.currentData().index == 12
    assert "Test Microphone" in window.microphone_selector.currentText()
    assert window.performance_view_selector.currentText() == "Simple stats"
    assert window.performance_view_selector.model().item(1).isEnabled()
    assert window.performance_summary.text() == "No capture measured yet."
    assert window.language_selector.currentText() == "Automatic"
    assert window.caption_view_selector.currentText() == "Original and translation"
    assert window.speech_chunk_duration_slider.minimum() == 5
    assert window.speech_chunk_duration_slider.maximum() == 60
    assert window.speech_chunk_duration_slider.value() == 30
    assert window.speech_chunk_duration_label.text() == (
        "Maximum speech chunk: 30 seconds"
    )
    assert window.speech_sensitivity_slider.value() == 5
    assert window.speech_sensitivity_label.text() == (
        "Speech sensitivity: 5/9 (Balanced)"
    )
    assert not window.speaker_identification_checkbox.isChecked()
    assert window.speaker_match_slider.value() == 5
    assert not window.speaker_match_slider.isEnabled()
    assert window.speaker_match_label.text() == "Voice match: 5/9 (Balanced)"
    assert window.remembered_people_button.text() == "Remembered people"
    assert window.start_stop_button.minimumHeight() == 48
    assert window.pause_resume_button.minimumHeight() == 48
    assert window.stop_button.minimumHeight() == 48
    assert window.pause_resume_button.isHidden()
    assert window.stop_button.isHidden()
    assert window.to_bottom_button.text() == "To bottom"
    assert window.overlay_toggle_button.text() == "Show overlay"
    assert window.overlay_settings_button.text() == "Overlay settings"
    assert window.conversation_sidebar.hide_button.accessibleName() == "Hide conversations"
    assert window.show_conversations_button.isHidden()
    assert not window.caption_overlay.isVisible()
    assert window.runtime_state is RuntimeState.IDLE

    window.show()
    QApplication.processEvents()
    button_bottom = window.start_stop_button.mapTo(
        window.microphone_group,
        QPoint(0, window.start_stop_button.height()),
    ).y()
    assert button_bottom <= window.microphone_group.contentsRect().bottom()
    live_panel_bottom = window.microphone_group.mapTo(
        window,
        QPoint(0, window.microphone_group.height()),
    ).y()
    conversation_top = window.conversation_splitter.mapTo(
        window,
        QPoint(0, 0),
    ).y()
    assert live_panel_bottom <= conversation_top

    window.overlay_toggle_button.click()
    QApplication.processEvents()
    assert window.caption_overlay.isVisible()
    assert window.overlay_toggle_button.text() == "Hide overlay"
    window.overlay_toggle_button.click()
    assert not window.caption_overlay.isVisible()

    window.conversation_sidebar.hide_button.click()
    assert window.conversation_sidebar.isHidden()
    assert window.show_conversations_button.text() == "Show conversations"
    assert window.show_conversations_button.isVisible()
    assert window.chat_group.isAncestorOf(window.show_conversations_button)
    window.show_conversations_button.click()
    assert not window.conversation_sidebar.isHidden()
    assert window.conversation_sidebar.hide_button.isVisible()
    assert window.show_conversations_button.isHidden()

    window.close()


def test_compact_saved_conversation_does_not_overlap_capture_controls() -> None:
    create_application(["live-caption-translation-test"])
    with closing(HistoryDatabase(":memory:")) as history:
        session_id = history.create_session(
            title="Computer audio 09 Dec 19:24", audio_source="computer_audio",
            language_mode="fr", preferred_source_language="fr", target_language="en",
        )
        history.finish_session(session_id, status="incomplete")
        window = MainWindow(
            device_provider=microphone_fixture,
            output_device_provider=output_fixture,
            history_database=history,
        )
        window.computer_audio_source_button.click()
        window.resize(window.minimumSize())
        window.show()
        wait_until(lambda: window._viewing_history_session_id == session_id)
        window.device_status.setText(
            "Computer audio capture failed because the selected output device was disconnected. "
            "Select an active output device and retry."
        )
        QApplication.processEvents()
        QApplication.processEvents()

        audio_panel = window.microphone_group
        audio_bottom = audio_panel.mapTo(window, QPoint(0, audio_panel.height())).y()
        performance_panel = window._performance_details.parentWidget()
        performance_bottom = performance_panel.mapTo(window, QPoint(0, performance_panel.height())).y()
        chat_top = window.conversation_splitter.mapTo(window, QPoint()).y()
        start_button = window.start_stop_button
        button_bottom = start_button.mapTo(audio_panel, QPoint(0, start_button.height() - 1)).y()
        assert max(audio_bottom, performance_bottom) < chat_top
        assert button_bottom <= audio_panel.contentsRect().bottom()

        window_scroll = window.centralWidget()
        scrollbar = window_scroll.verticalScrollBar()
        assert scrollbar.maximum() > 0
        scrollbar.setValue(scrollbar.maximum())
        assert window_scroll.viewport().rect().contains(
            window.caption_chat.mapTo(window_scroll.viewport(), window.caption_chat.rect().bottomLeft())
        )
        window.resize(1350, 1000)
        wait_until(lambda: scrollbar.maximum() == 0)
        window.close()
        wait_until(lambda: window._close_completed)


def test_performance_stats_fit_or_scroll_to_the_last_line() -> None:
    create_application(["live-caption-translation-test"])
    window = MainWindow(device_provider=microphone_fixture)
    window.resize(window.minimumSize())
    window.show()
    window._show_performance_report(
        PerformanceReport(577, 260.9, 112_000_000, 1_068_000_000, 1_639_000_000),
        VoiceActivityStats(6.22, 17_859, 571.5, 24.11, 33, 32, 73, 1),
        RecognitionStats(1, 1, 0.6, 71, 0, 511.5, deferred_segments=22, deferred_audio_seconds=90.2),
        TranslationStats(0, 0, 0.0, 69, 0, 0, 17.03),
        SpeakerIdentificationStats(2, 1, 0.5, 55, 14, 0, 1.0, 24.44),
    )
    details = window._performance_details
    summary = window.performance_summary
    scrollbar = details.verticalScrollBar()
    wait_until(lambda: scrollbar.maximum() > 0)
    assert summary.height() >= summary.heightForWidth(summary.width())
    scrollbar.setValue(scrollbar.maximum())
    assert details.viewport().rect().contains(
        summary.mapTo(details.viewport(), summary.rect().bottomLeft())
    )

    window.resize(1350, 1000)
    wait_until(lambda: scrollbar.maximum() == 0)
    assert summary.height() >= summary.heightForWidth(summary.width())
    window.close()


def test_overlay_appearance_and_geometry_persist_between_windows() -> None:
    create_application(["live-caption-translation-test"])
    settings = MemorySettings()
    window = MainWindow(
        device_provider=microphone_fixture,
        interface_settings=settings,
    )
    expected = OverlayAppearance(
        font_size=19,
        text_colour="#aabbcc",
        background_colour="#112233",
        opacity_percent=70,
        click_through=False,
    )
    window.caption_overlay.apply_appearance(expected)
    window.caption_overlay.resize(640, 190)
    window._save_overlay_settings()
    window.close()

    restored = MainWindow(
        device_provider=microphone_fixture,
        interface_settings=settings,
    )

    assert restored.caption_overlay.appearance == expected
    assert restored.caption_overlay.size().width() == 640
    assert restored.caption_overlay.size().height() == 190
    restored.close()


def test_main_interface_choices_persist_between_windows() -> None:
    create_application(["live-caption-translation-test"])
    settings = MemorySettings()
    window = MainWindow(
        device_provider=microphone_fixture,
        interface_settings=settings,
    )
    window.resize(1120, 810)
    window.caption_view_selector.setCurrentIndex(1)
    window.language_selector.setCurrentIndex(1)
    window.speech_chunk_duration_slider.setValue(45)
    window.speech_sensitivity_slider.setValue(8)
    window.speaker_identification_checkbox.setChecked(True)
    window.speaker_match_slider.setValue(7)
    window.show()
    QApplication.processEvents()
    total_width = window.conversation_splitter.width()
    window.conversation_splitter.setSizes([300, total_width - 300])
    sidebar_width = window.conversation_splitter.sizes()[0]
    window.conversation_sidebar.hide_button.click()
    window.close()

    restored = MainWindow(
        device_provider=microphone_fixture,
        interface_settings=settings,
    )

    assert not settings.value("ui/main_geometry").isEmpty()
    assert restored.width() >= restored.minimumWidth()
    assert restored.height() >= restored.minimumHeight()
    assert restored.caption_view_selector.currentData() == "original"
    assert restored.language_selector.currentData() == "fr"
    assert restored.speech_chunk_duration_slider.value() == 45
    assert restored.speech_sensitivity_slider.value() == 8
    assert restored.speaker_identification_checkbox.isChecked()
    assert restored.speaker_match_slider.value() == 7
    assert restored.speaker_match_slider.isEnabled()
    assert restored.conversation_sidebar.isHidden()
    assert not restored.show_conversations_button.isHidden()
    restored.show()
    QApplication.processEvents()
    restored.show_conversations_button.click()
    assert abs(restored.conversation_splitter.sizes()[0] - sidebar_width) <= 2
    assert restored.conversation_sidebar.hide_button.isVisible()
    restored.close()


def test_setting_changes_reach_the_ini_file_while_window_is_open(tmp_path, monkeypatch):
    create_application(["settings-save-test"])
    settings_path = tmp_path / "settings.ini"
    monkeypatch.setenv("LIVE_CAPTION_SETTINGS_PATH", str(settings_path))
    window = MainWindow(device_provider=microphone_fixture)
    window.speech_sensitivity_slider.setValue(8)
    window.caption_view_selector.setCurrentIndex(1)

    def saved():
        return settings_path.is_file() and all(
            setting in settings_path.read_text(encoding="utf-8")
            for setting in ("speech_sensitivity=8", "caption_view=original")
        )

    wait_until(saved)
    assert not window._close_completed
    assert window.runtime_state is RuntimeState.IDLE
    window.close()


def test_unwritable_settings_report_a_save_failure(tmp_path, monkeypatch):
    create_application(["settings-save-test"])
    settings_path = tmp_path / "settings.ini"
    settings_path.mkdir()
    monkeypatch.setenv("LIVE_CAPTION_SETTINGS_PATH", str(settings_path))
    window = MainWindow(device_provider=microphone_fixture)
    window.speech_sensitivity_slider.setValue(8)

    wait_until(lambda: window.statusBar().currentMessage() == "Could not save interface settings")
    window.close()


def test_audio_source_devices_and_overlay_visibility_persist() -> None:
    create_application(["live-caption-translation-test"])
    settings = MemorySettings()
    microphones = [
        AudioDevice(
            index=12,
            name="Built-in Microphone",
            host_api="Windows WASAPI",
            max_input_channels=1,
            default_sample_rate=48_000.0,
            is_default=True,
        ),
        AudioDevice(
            index=17,
            name="USB Microphone",
            host_api="Windows WASAPI",
            max_input_channels=1,
            default_sample_rate=48_000.0,
        ),
    ]
    outputs = [
        OutputAudioDevice("speaker-1", "Built-in Speakers", True),
        OutputAudioDevice("speaker-2", "USB Headphones"),
    ]

    window = MainWindow(
        device_provider=lambda: microphones,
        output_device_provider=lambda: outputs,
        interface_settings=settings,
    )
    window.microphone_selector.setCurrentIndex(1)
    window.computer_audio_source_button.setChecked(True)
    window.output_selector.setCurrentIndex(1)
    window.overlay_toggle_button.setChecked(True)
    window.close()

    restored = MainWindow(
        device_provider=lambda: microphones,
        output_device_provider=lambda: outputs,
        interface_settings=settings,
    )

    assert restored.computer_audio_source_button.isChecked()
    assert restored.microphone_selector.currentData().name == "USB Microphone"
    assert restored.output_selector.currentData().id == "speaker-2"
    assert restored.overlay_toggle_button.isChecked()
    assert restored.caption_overlay.isVisible()
    restored.close()


def test_missing_saved_audio_device_falls_back_to_connected_default() -> None:
    create_application(["live-caption-translation-test"])
    settings = MemorySettings()
    settings.setValue("ui/audio_source", "computer_audio")
    settings.setValue("ui/output_device_id", "disconnected-speaker")
    settings.setValue("ui/output_device_name", "Disconnected Speaker")

    window = MainWindow(
        device_provider=microphone_fixture,
        output_device_provider=output_fixture,
        interface_settings=settings,
    )

    assert window.computer_audio_source_button.isChecked()
    assert window.output_selector.currentData().id == "speaker-1"
    assert window.start_stop_button.isEnabled()
    assert "previous output is unavailable" in window.statusBar().currentMessage()
    window.close()


def test_output_name_fallback_requires_a_unique_match_when_output_is_first_opened():
    create_application(["device-selection-test"])
    settings = MemorySettings()
    settings.setValue("ui/output_device_id", "old-headphones")
    settings.setValue("ui/output_device_name", "Casque E\u0301tage")
    outputs = [
        OutputAudioDevice("default", "Speakers", True),
        OutputAudioDevice("new-headphones", "Casque Étage"),
    ]
    window = MainWindow(
        device_provider=microphone_fixture,
        output_device_provider=lambda: outputs,
        interface_settings=settings,
    )
    window.computer_audio_source_button.click()
    assert window.output_selector.currentData().id == "new-headphones"
    window.close()

    settings.setValue("ui/output_device_id", "old-headphones")
    outputs.append(OutputAudioDevice("other-headphones", "Casque Étage"))
    restored = MainWindow(
        device_provider=microphone_fixture,
        output_device_provider=lambda: outputs,
        interface_settings=settings,
    )
    assert restored.output_selector.currentData().id == "default"
    assert "previous output is unavailable" in restored.statusBar().currentMessage()
    restored.close()


def test_microphone_device_change_burst_refreshes_once():
    create_application(["device-refresh-test"])
    refreshes = []

    def refresh():
        refreshes.append(True)
        return microphone_fixture()

    window = MainWindow(device_provider=refresh)
    assert refreshes == [True]
    refreshes.clear()
    for _ in range(5):
        window._media_devices.audioInputsChanged.emit()
    assert not refreshes
    wait_until(lambda: bool(refreshes))
    assert refreshes == [True]
    window.close()


def test_microphone_controls_start_update_and_stop() -> None:
    create_application(["live-caption-translation-test"])
    monitors: list[FakeMicrophoneMonitor] = []

    def monitor_factory(
        device_indices,
        level_callback,
        warning_callback,
        speech_event_callback,
        speech_segment_callback,
        caption_callback,
        recognition_language,
        max_segment_seconds,
        speech_threshold,
    ):
        monitor = FakeMicrophoneMonitor(
            device_indices,
            level_callback,
            warning_callback,
            speech_event_callback,
            speech_segment_callback,
            caption_callback,
            recognition_language,
            max_segment_seconds,
            speech_threshold,
        )
        monitors.append(monitor)
        return monitor

    window = MainWindow(
        device_provider=microphone_fixture,
        monitor_factory=monitor_factory,
    )
    window.speech_chunk_duration_slider.setValue(45)
    window.speech_sensitivity_slider.setValue(7)
    assert window.speech_chunk_duration_label.text() == (
        "Maximum speech chunk: 45 seconds"
    )

    start_capture(window)
    assert monitors[0].device_index == (12,)
    assert monitors[0].recognition_language is None
    assert monitors[0].max_segment_seconds == 45.0
    assert monitors[0].speech_threshold == 0.35
    assert monitors[0].started
    assert window.runtime_state is RuntimeState.LIVE
    assert window.start_stop_button.isHidden()
    assert window.pause_resume_button.text() == "Pause"
    assert not window.pause_resume_button.isHidden()
    assert not window.stop_button.isHidden()
    assert not window.microphone_selector.isEnabled()
    assert not window.speech_chunk_duration_slider.isEnabled()
    assert not window.speech_sensitivity_slider.isEnabled()
    assert window._session.history_session_id is not None
    assert window.conversation_sidebar.selected_key() == LIVE_ITEM_KEY
    assert window._history.list_sessions()[0].status == "live"

    window.microphone_level_received.emit(42.0)
    assert window.input_level.value() == 42

    window.speech_segment_received.emit(
        SimpleNamespace(duration_seconds=1.25, forced_split=False)
    )
    assert "Completed speech chunks: 1" in window.speech_turn_status.text()
    assert "Last turn: 1.2s" in window.speech_turn_status.text()
    monitors[0].recognition_stats = replace(
        monitors[0].recognition_stats, queued_segments=3, active_segments=1, deferred_segments=2,
    )
    monitors[0].translation_stats = replace(
        monitors[0].translation_stats, queued_captions=2, active_captions=1,
    )
    window._update_performance_stats()
    assert window.caption_queue_status.text() == "Caption queue: 3 waiting  ·  1 processing"
    assert window.translation_queue_status.text() == "Translation queue: 2 waiting  ·  1 processing"

    window.caption_received.emit(
        TranslationResult(
            recognition=RecognitionResult(
                start_sample=0,
                end_sample=16_000,
                text="Bonjour le monde",
                language="fr",
                language_probability=0.99,
                processing_seconds=0.4,
                speech_ended_monotonic=monotonic() - 0.8,
                started_monotonic=monotonic() - 0.5,
            ),
            translated_text="Hello world",
            target_language="en",
            processing_seconds=0.1,
        )
    )
    assert len(window.caption_chat.messages) == 1
    assert window.caption_chat.messages[0].message_label.text() == (
        "FR: Bonjour le monde\nEN: Hello world"
    )
    assert window.caption_overlay.caption_label.text() == (
        "FR: Bonjour le monde\nEN: Hello world"
    )
    saved_messages = window._history.get_messages(
        window._session.history_session_id
    )
    assert len(saved_messages) == 1
    assert saved_messages[0].original_text == "Bonjour le monde"
    assert saved_messages[0].translated_text == "Hello world"

    window.stop_button.click()
    wait_until(lambda: monitors[0].stopped and window._session.stop_operation is None)
    assert window.runtime_state is RuntimeState.IDLE
    assert window.start_stop_button.text() == "Start microphone"
    assert window.microphone_selector.isEnabled()
    assert window.speech_chunk_duration_slider.isEnabled()
    assert window.speech_sensitivity_slider.isEnabled()
    assert window._session.history_session_id is None
    assert window._history.list_sessions()[0].status == "completed"
    performance = window._history.get_session_performance(window._history.list_sessions()[0].id)
    assert performance.timings["speech_to_chat"]["samples"] == 1
    assert performance.timings["chat_to_translation"]["median_seconds"] == 0
    assert {"preparing", "listening", "draining"} <= performance.phase_seconds.keys()
    assert "Duration: 01:05" in window.performance_summary.text()
    assert "Average CPU: 2.5%" in window.performance_summary.text()
    assert "Memory: 104.0 MiB" in window.performance_summary.text()
    assert "VAD audio: 3.2s" in window.performance_summary.text()
    assert "Speech starts: 2" in window.performance_summary.text()
    assert "Completed turns: 2" in window.performance_summary.text()
    assert "Audio chunks: 2" in window.performance_summary.text()
    assert "Recognition: 2 completed" in window.performance_summary.text()
    assert "Translation: 2 completed" in window.performance_summary.text()
    assert window.caption_queue_status.text() == "Caption queue: 0 waiting  ·  0 processing"
    assert window.translation_queue_status.text() == "Translation queue: 0 waiting  ·  0 processing"

    window.close()


def test_diagnostics_windows_follow_capture_and_saved_summary(tmp_path, monkeypatch) -> None:
    create_application(["diagnostics-test"])
    log_path = tmp_path / "application.log"
    log_path.write_text("First entry\n", encoding="utf-8")
    monkeypatch.setattr("app.ui.main_window.LOG_FILE", log_path)
    history_path = tmp_path / "history.sqlite3"

    with closing(HistoryDatabase(history_path)) as history:
        window = MainWindow(
            device_provider=microphone_fixture, monitor_factory=FakeMicrophoneMonitor,
            history_database=history,
        )
        window.show()
        start_capture(window)
        session_id = window._session.history_session_id
        monitor = window._session.capture.monitor
        monitor.recognition_stats = replace(monitor.recognition_stats, queued_segments=3)
        window._update_performance_stats()
        window.performance_view_selector.setCurrentIndex(1)
        window.open_logs_button.click()
        metrics = window._performance_window
        logs = window._log_window
        wait_until(lambda: "First entry" in logs.text.toPlainText())
        assert metrics.isVisible() and logs.isVisible()
        assert "3 captions" in metrics.summary.text()

        log_path.with_suffix(".log.1").write_text("Backup entry\n", encoding="utf-8")
        logs._file.setCurrentIndex(1)
        wait_until(lambda: "Backup entry" in logs.text.toPlainText())
        assert not logs.follow_live.isEnabled()
        logs._file.setCurrentIndex(2)
        wait_until(lambda: "unavailable" in logs._status.text())
        logs._file.setCurrentIndex(0)
        log_path.write_text("New live entry\n", encoding="utf-8")
        wait_until(lambda: "New live entry" in logs.text.toPlainText())
        log_path.replace(log_path.with_suffix(".log.1"))
        log_path.write_text("After rotation\n", encoding="utf-8")
        wait_until(lambda: "After rotation" in logs.text.toPlainText())
        assert "rotated" in logs._status.text()

        metrics.close()
        logs.close()
        assert window.performance_view_selector.currentIndex() == 0
        assert window.runtime_state is RuntimeState.LIVE
        assert not logs._timer.isActive()
        window.performance_view_selector.setCurrentIndex(1)
        assert "3 captions" in metrics.summary.text()
        window.pause_resume_button.click()
        wait_until(lambda: window.runtime_state is RuntimeState.PAUSED)
        assert window._performance_timer.isActive()
        assert history.get_session_performance(session_id) is None
        window.pause_resume_button.click()
        wait_until(lambda: window.runtime_state is RuntimeState.LIVE)
        assert len(window._performance_metrics.samples) == 1
        monitor.performance_report = replace(monitor.performance_report, elapsed_seconds=70)
        monitor.recognition_stats = replace(monitor.recognition_stats, queued_segments=0, completed_segments=3)
        window.stop_button.click()
        wait_until(lambda: window.runtime_state is RuntimeState.IDLE)
        summary = history.get_session_performance(session_id)
        assert summary.elapsed_seconds == 70
        assert summary.peak_captions_waiting == 3
        assert summary.captions_completed == 3
        assert window._performance_metrics.samples[-1].captions_waiting == 0
        assert "Latest recording" in metrics.summary.text()
        window.close()
        wait_until(lambda: window._close_completed)

    with closing(HistoryDatabase(history_path)) as history:
        reopened = MainWindow(device_provider=microphone_fixture, history_database=history)
        reopened.show()
        wait_until(lambda: reopened._viewing_history_session_id == session_id)
        reopened.performance_view_selector.setCurrentIndex(1)
        metrics = reopened._performance_window
        metrics.source.setCurrentIndex(1)
        wait_until(lambda: "Captions: 3 completed" in metrics.summary.text())
        assert metrics._chart_panel.isHidden()
        assert reopened._performance_metrics is None
        reopened.close()
        wait_until(lambda: reopened._close_completed)


def test_saved_computer_audio_starts_ready_even_without_a_microphone() -> None:
    create_application(["live-caption-translation-test"])
    settings = MemorySettings()
    settings.setValue("ui/audio_source", "computer_audio")
    window = MainWindow(
        device_provider=lambda: [], output_device_provider=output_fixture,
        interface_settings=settings,
    )
    assert window.computer_audio_source_button.isChecked()
    assert window.start_stop_button.isEnabled()
    assert window.start_stop_button.text() == "Start computer audio"

    window.microphone_source_button.click()
    assert not window.start_stop_button.isEnabled()
    assert window.statusBar().currentMessage() == "No microphones found"
    window.computer_audio_source_button.click()
    assert window.start_stop_button.isEnabled()
    assert window.statusBar().currentMessage() == "Ready"
    window.close()


@pytest.mark.parametrize("audio_source", ["microphone", "computer_audio"])
def test_capture_uses_four_whisper_threads_even_with_an_old_low_cpu_setting(audio_source) -> None:
    create_application(["live-caption-translation-test"])
    settings = MemorySettings()
    settings.setValue("ui/audio_source", audio_source)
    settings.setValue("ui/whisper_threads", 1)
    window = MainWindow(
        device_provider=microphone_fixture, output_device_provider=output_fixture,
        interface_settings=settings,
    )
    capture = window._create_selected_capture()
    assert capture.source == audio_source
    assert capture.pipeline.recognition_worker._cpu_threads == 4
    window.close()


def test_caption_completed_during_stop_is_shown_and_saved() -> None:
    create_application(["live-caption-translation-test"])
    caption_emitted = Event()
    monitors: list[FakeMicrophoneMonitor] = []

    class CaptionOnStopMonitor(FakeMicrophoneMonitor):
        def stop(self) -> None:
            self.caption_callback(
                TranslationResult(
                    recognition=RecognitionResult(
                        start_sample=0,
                        end_sample=16_000,
                        text="Queued caption",
                        language="en",
                        language_probability=0.98,
                        processing_seconds=0.4,
                    ),
                    translated_text="Sous-titre en attente",
                    target_language="fr",
                    processing_seconds=0.1,
                )
            )
            self.stopped = True
            caption_emitted.set()

    def monitor_factory(*arguments):
        monitor = CaptionOnStopMonitor(*arguments)
        monitors.append(monitor)
        return monitor

    window = MainWindow(
        device_provider=microphone_fixture,
        monitor_factory=monitor_factory,
    )
    start_capture(window)
    session_id = window._session.history_session_id
    assert session_id is not None

    window.stop_button.click()
    assert caption_emitted.wait(timeout=1.0)
    assert window._session.stop_operation is not None
    stop_thread = window._session.stop_operation.thread
    assert isinstance(stop_thread, Thread)
    stop_thread.join(timeout=1.0)

    # Finish immediately, before Qt has to deliver the worker's wake-up signal.
    window._poll_microphone_stop()

    assert window._session.stop_operation is None
    assert len(window.caption_chat.messages) == 1
    assert "Queued caption" in window.caption_chat.messages[0].message_label.text()
    saved_messages = window._history.get_messages(session_id)
    assert len(saved_messages) == 1
    assert saved_messages[0].original_text == "Queued caption"
    assert window._history.get_session(session_id).status == "completed"
    window.close()


def test_stop_returns_to_visible_idle_window_without_requesting_exit() -> None:
    create_application(["live-caption-translation-test"])
    monitors = []

    def monitor_factory(*arguments):
        monitor = FakeMicrophoneMonitor(*arguments)
        monitors.append(monitor)
        return monitor

    window = MainWindow(
        device_provider=microphone_fixture,
        monitor_factory=monitor_factory,
    )
    exit_requests = []
    window.application_exit_requested.connect(lambda: exit_requests.append(True))
    window.show()
    start_capture(window)
    window.stop_button.click()
    wait_until(lambda: monitors[0].stopped and window._session.stop_operation is None)

    assert window.runtime_state is RuntimeState.IDLE
    assert window.isVisible()
    assert exit_requests == []

    window.close()
    wait_until(lambda: bool(exit_requests))
    assert exit_requests == [True]


def test_detected_session_speaker_can_be_remembered_with_user_approval() -> None:
    create_application(["live-caption-translation-test"])
    history = HistoryDatabase(":memory:")
    monitors: list[FakeMicrophoneMonitor] = []

    def monitor_factory(*arguments):
        monitor = FakeMicrophoneMonitor(*arguments)
        monitors.append(monitor)
        return monitor

    window = MainWindow(
        device_provider=microphone_fixture,
        monitor_factory=monitor_factory,
        history_database=history,
    )
    start_capture(window)
    embedding = np.array([1.0, 0.0], dtype=np.float32)
    window.caption_received.emit(
        TranslationResult(
            recognition=RecognitionResult(
                start_sample=0,
                end_sample=16_000,
                text="Hello",
                language="en",
                language_probability=0.99,
                processing_seconds=0.2,
            ),
            translated_text="Bonjour",
            target_language="fr",
            processing_seconds=0.1,
            speaker=SpeakerIdentification(
                0,
                16_000,
                "Person A",
                0,
                None,
                0.93,
                embedding,
            ),
        )
    )
    message = history.get_messages(window._session.history_session_id)[0]
    assert message.session_person_id is not None
    assert window.caption_chat.messages[0].speaker_label.text() == "Person A"

    with patch(
        "app.ui.main_window.QInputDialog.getText",
        return_value=("Alice", True),
    ):
        window.caption_chat.remember_requested.emit(message.session_person_id)

    assert history.list_person_profiles()[0].name == "Alice"
    wait_until(lambda: window.caption_chat.messages[0].speaker_label.text() == "Alice")
    assert window.caption_chat.messages[0].speaker_label.text() == "Alice"
    assert window._remembered_speaker_profiles()[0].name == "Alice"

    window.stop_button.click()
    wait_until(lambda: monitors[0].stopped and window._session.stop_operation is None)
    window.close()


def test_speaker_detection_setting_reaches_capture_pipeline() -> None:
    create_application(["live-caption-translation-test"])
    captured_options = {}
    monitors = []

    def monitor_factory(*arguments, **options):
        captured_options.update(options)
        monitor = FakeMicrophoneMonitor(*arguments)
        monitors.append(monitor)
        return monitor

    window = MainWindow(
        device_provider=microphone_fixture,
        monitor_factory=monitor_factory,
    )
    window.speaker_identification_checkbox.setChecked(True)
    window.speaker_match_slider.setValue(7)
    start_capture(window)

    assert captured_options["speaker_profiles"] == ()
    assert captured_options["session_speaker_profiles"] == ()
    assert captured_options["speaker_match_threshold"] == 0.73
    assert not window.speaker_match_slider.isEnabled()

    window.stop_button.click()
    wait_until(lambda: monitors[0].stopped and window._session.stop_operation is None)
    assert window.speaker_match_slider.isEnabled()
    window.close()


def test_pause_resume_reuses_session_and_preserves_audio_offsets() -> None:
    create_application(["live-caption-translation-test"])
    history = HistoryDatabase(":memory:")
    monitors: list[FakeMicrophoneMonitor] = []

    def monitor_factory(*arguments):
        monitor = FakeMicrophoneMonitor(*arguments)
        monitors.append(monitor)
        return monitor

    window = MainWindow(
        device_provider=microphone_fixture,
        monitor_factory=monitor_factory,
        history_database=history,
    )
    start_capture(window)
    session_id = window._session.history_session_id
    assert session_id is not None

    window.caption_received.emit(
        TranslationResult(
            recognition=RecognitionResult(
                start_sample=0,
                end_sample=16_000,
                text="Before pause",
                language="en",
                language_probability=0.99,
                processing_seconds=0.2,
            ),
            translated_text="Avant la pause",
            target_language="fr",
            processing_seconds=0.1,
        )
    )
    monitors[0].has_pending_captions = True
    window.pause_resume_button.click()
    wait_until(lambda: window.runtime_state is RuntimeState.PAUSED)

    assert monitors[0].paused
    assert not monitors[0].stopped
    assert monitors[0].pause_calls == 1
    assert history.get_session(session_id).status == "paused"
    assert window._session.history_session_id == session_id
    assert window.pause_resume_button.text() == "Resume"
    assert window.pause_resume_button.isEnabled()
    assert window.stop_button.isEnabled()
    assert not window.remembered_people_button.isEnabled()
    assert window.caption_overlay.header_label.text() == "Paused"
    assert "Paused" in window.conversation_sidebar.list_widget.item(0).text()

    window.speech_event_received.emit(SpeechEvent("speech_end", 16_000))
    window.microphone_level_received.emit(72.0)
    assert window.speech_status.text() == "Speech detection: paused"
    assert window.input_level.value() == 0

    window.pause_resume_button.click()
    wait_until(lambda: window.runtime_state is RuntimeState.LIVE)

    assert len(monitors) == 1
    assert monitors[0].started
    assert monitors[0].start_calls == 2
    assert window.runtime_state is RuntimeState.LIVE
    assert history.get_session(session_id).status == "live"
    assert window._session.history_session_id == session_id
    assert window.pause_resume_button.text() == "Pause"
    assert monitors[0].has_pending_captions

    window.caption_received.emit(
        TranslationResult(
            recognition=RecognitionResult(
                start_sample=51_200,
                end_sample=67_200,
                text="After resume",
                language="en",
                language_probability=0.99,
                processing_seconds=0.2,
            ),
            translated_text="Après la reprise",
            target_language="fr",
            processing_seconds=0.1,
        )
    )
    saved_messages = history.get_messages(session_id)
    assert len(saved_messages) == 2
    assert saved_messages[0].start_offset_seconds == 0.0
    assert saved_messages[1].start_offset_seconds == 3.2
    assert saved_messages[1].end_offset_seconds == 4.2

    window.pause_resume_button.click()
    wait_until(lambda: window.runtime_state is RuntimeState.PAUSED)
    monitors[0].has_pending_captions = False
    window._update_performance_stats()
    assert window.remembered_people_button.isEnabled()
    window.stop_button.click()
    wait_until(lambda: window.runtime_state is RuntimeState.IDLE)
    assert monitors[0].stopped
    assert history.get_session(session_id).status == "completed"
    assert len(history.list_sessions()) == 1
    events = history._connection.execute(
        "SELECT event_type FROM session_events WHERE session_id = ? ORDER BY id",
        (session_id,),
    ).fetchall()
    assert [str(event["event_type"]) for event in events] == [
        "start",
        "pause",
        "resume",
        "pause",
        "stop",
    ]
    window.close()


def test_capture_start_failure_enters_error_state() -> None:
    create_application(["live-caption-translation-test"])

    class FailingMonitor(FakeMicrophoneMonitor):
        def start(self) -> None:
            raise MicrophoneCaptureError("Test capture could not start.")

    window = MainWindow(
        device_provider=microphone_fixture,
        monitor_factory=lambda *arguments: FailingMonitor(*arguments),
    )

    start_capture(window)

    assert window.runtime_state is RuntimeState.ERROR
    assert window._session.capture is None
    assert window.statusBar().currentMessage() == "Audio capture could not start"
    assert window.device_status.text() == "Test capture could not start."
    window.close()


def test_failed_pause_history_write_drains_workers_before_releasing_session() -> None:
    create_application(["live-caption-translation-test"])
    history = HistoryDatabase(":memory:")
    monitors = []

    def factory(*arguments):
        monitor = FakeMicrophoneMonitor(*arguments)
        monitors.append(monitor)
        return monitor

    window = MainWindow(device_provider=microphone_fixture, monitor_factory=factory,
                        history_database=history)
    start_capture(window)
    session_id = window._session.history_session_id
    with patch.object(history, "pause_session", side_effect=sqlite3.OperationalError("disk full")):
        window.pause_resume_button.click()
        wait_until(lambda: window.runtime_state is RuntimeState.ERROR
                   and window._session.stop_operation is None)
    assert monitors[0].stopped
    assert history.get_session(session_id).status == "incomplete"
    window.close()


def test_live_caption_does_not_rescan_the_saved_history_list() -> None:
    create_application(["live-caption-translation-test"])
    window = MainWindow(device_provider=microphone_fixture,
                        monitor_factory=lambda *args: FakeMicrophoneMonitor(*args))
    start_capture(window)
    with patch.object(window._history, "list_sessions", wraps=window._history.list_sessions) as query:
        window.caption_received.emit(TranslationResult(
            RecognitionResult(0, 16_000, "Hello", "en", 0.99, 0.2),
            "Bonjour", "fr", 0.1,
        ))
        assert query.call_count == 0
    assert len(window.caption_chat.messages) == 1
    window.stop_button.click()
    wait_until(lambda: window._session.stop_operation is None)
    window.close()


def test_saved_conversation_can_stay_open_while_live_caption_is_saved() -> None:
    create_application(["live-caption-translation-test"])
    history = HistoryDatabase(":memory:")
    old_session_id = history.create_session(
        title="Earlier conversation",
        audio_source="microphone",
        language_mode="automatic",
        preferred_source_language=None,
        target_language=None,
    )
    history.add_message(
        session_id=old_session_id,
        speaker_label="Microphone",
        start_offset_seconds=0.0,
        end_offset_seconds=1.0,
        source_language="en",
        language_confidence=0.9,
        original_text="Earlier message",
        target_language="fr",
        translated_text="Message précédent",
    )
    history.finish_session(old_session_id)
    monitors: list[FakeMicrophoneMonitor] = []

    def monitor_factory(*arguments):
        monitor = FakeMicrophoneMonitor(*arguments)
        monitors.append(monitor)
        return monitor

    window = MainWindow(
        device_provider=microphone_fixture,
        monitor_factory=monitor_factory,
        history_database=history,
    )
    wait_until(lambda: bool(window.caption_chat.messages))
    assert "Earlier message" in window.caption_chat.messages[0].message_label.text()

    start_capture(window)
    live_session_id = window._session.history_session_id
    assert live_session_id is not None
    window.conversation_sidebar.select_session(old_session_id)
    assert window._viewing_history_session_id == old_session_id
    wait_until(lambda: bool(window.caption_chat.messages))

    window.caption_received.emit(
        TranslationResult(
            recognition=RecognitionResult(
                start_sample=0,
                end_sample=16_000,
                text="Live message",
                language="en",
                language_probability=0.99,
                processing_seconds=0.4,
            ),
            translated_text="Message en direct",
            target_language="fr",
            processing_seconds=0.1,
        )
    )

    assert len(history.get_messages(live_session_id)) == 1
    assert history.get_messages(live_session_id)[0].original_text == "Live message"
    assert len(window.caption_chat.messages) == 1
    assert "Earlier message" in window.caption_chat.messages[0].message_label.text()

    window.stop_button.click()
    wait_until(lambda: monitors[0].stopped and window._session.stop_operation is None)
    window.close()


def test_computer_audio_source_uses_the_loopback_pipeline() -> None:
    create_application(["live-caption-translation-test"])
    monitors: list[FakeMicrophoneMonitor] = []

    def loopback_monitor_factory(
        output_device,
        level_callback,
        warning_callback,
        speech_event_callback,
        speech_segment_callback,
        caption_callback,
        recognition_language,
        max_segment_seconds,
        speech_threshold,
    ):
        monitor = FakeMicrophoneMonitor(
            output_device,
            level_callback,
            warning_callback,
            speech_event_callback,
            speech_segment_callback,
            caption_callback,
            recognition_language,
            max_segment_seconds,
            speech_threshold,
        )
        monitors.append(monitor)
        return monitor

    window = MainWindow(
        device_provider=microphone_fixture,
        output_device_provider=output_fixture,
        loopback_monitor_factory=loopback_monitor_factory,
    )
    window.computer_audio_source_button.click()

    assert window.microphone_selector.isHidden()
    assert not window.output_selector.isHidden()
    assert window.output_selector.count() == 1
    assert window.output_selector.currentData().id == "speaker-1"
    assert "Test Headphones" in window.output_selector.currentText()
    assert window.start_stop_button.text() == "Start computer audio"

    start_capture(window)
    assert monitors[0].device_index.id == "speaker-1"
    assert monitors[0].started
    assert window.start_stop_button.isHidden()
    assert window.pause_resume_button.text() == "Pause"
    assert not window.computer_audio_source_button.isEnabled()

    window.stop_button.click()
    wait_until(lambda: monitors[0].stopped and window._session.stop_operation is None)
    assert window.start_stop_button.text() == "Start computer audio"
    assert window.computer_audio_source_button.isEnabled()
    window.close()


def test_computer_audio_pipeline_warning_is_visible_and_logged(caplog) -> None:
    create_application(["live-caption-translation-test"])
    monitors: list[FakeMicrophoneMonitor] = []

    def loopback_monitor_factory(*arguments):
        monitor = FakeMicrophoneMonitor(*arguments)
        monitors.append(monitor)
        return monitor

    window = MainWindow(
        device_provider=microphone_fixture,
        output_device_provider=output_fixture,
        loopback_monitor_factory=loopback_monitor_factory,
    )
    window.computer_audio_source_button.click()
    start_capture(window)

    with caplog.at_level("WARNING"):
        monitors[0].warning_callback("recognition queue is full")

    assert window.statusBar().currentMessage() == (
        "Computer audio warning: recognition queue is full"
    )
    assert (
        "Computer audio pipeline warning: recognition queue is full"
        in caplog.text
    )

    window.stop_button.click()
    wait_until(lambda: monitors[0].stopped and window._session.stop_operation is None)
    window.close()


def test_refresh_keeps_selected_computer_output_when_connected() -> None:
    create_application(["live-caption-translation-test"])
    headphones = output_fixture()[0]
    speakers = OutputAudioDevice(
        id="speaker-2",
        name="Test Speakers",
        is_default=False,
    )
    provider_calls = 0

    def changing_output_provider() -> list[OutputAudioDevice]:
        nonlocal provider_calls
        provider_calls += 1
        if provider_calls == 1:
            return [headphones, speakers]
        return [speakers, headphones]

    window = MainWindow(
        device_provider=microphone_fixture,
        output_device_provider=changing_output_provider,
    )
    window.computer_audio_source_button.click()
    window.output_selector.setCurrentIndex(1)
    assert window.output_selector.currentData().id == "speaker-2"

    window.refresh_devices_button.click()

    assert window.output_selector.currentData().id == "speaker-2"
    assert window.output_selector.currentText() == "Test Speakers"
    window.close()


def test_active_computer_output_disconnect_stops_capture_and_refreshes() -> None:
    create_application(["live-caption-translation-test"])
    outputs = output_fixture()
    monitors: list[FakeMicrophoneMonitor] = []

    def connected_output_provider() -> list[OutputAudioDevice]:
        return list(outputs)

    def loopback_monitor_factory(*arguments):
        monitor = FakeMicrophoneMonitor(*arguments)
        monitors.append(monitor)
        return monitor

    window = MainWindow(
        device_provider=microphone_fixture,
        output_device_provider=connected_output_provider,
        loopback_monitor_factory=loopback_monitor_factory,
    )
    window.computer_audio_source_button.click()
    start_capture(window)
    assert monitors[0].started

    outputs.clear()
    window._handle_connected_outputs_changed()

    wait_until(lambda: monitors[0].stopped and window._session.stop_operation is None)
    assert window.start_stop_button.text() == "Start computer audio"
    assert not window.start_stop_button.isEnabled()
    assert window.statusBar().currentMessage() == "Computer audio disconnected"
    assert "was disconnected" in window.device_status.text()
    assert window._history.list_sessions()[0].status == "incomplete"
    window.close()


def test_refresh_button_reloads_devices_and_writes_log(caplog) -> None:
    create_application(["live-caption-translation-test"])
    first_device = microphone_fixture()[0]
    second_device = AudioDevice(
        index=20,
        name="USB Microphone",
        host_api="Windows WASAPI",
        max_input_channels=1,
        default_sample_rate=48_000.0,
    )
    provider_calls = 0

    def changing_device_provider() -> list[AudioDevice]:
        nonlocal provider_calls
        provider_calls += 1
        if provider_calls == 1:
            return [first_device]
        return [first_device, second_device]

    window = MainWindow(device_provider=changing_device_provider)
    assert window.microphone_selector.count() == 1

    with caplog.at_level("INFO"):
        window.refresh_devices_button.click()

    assert provider_calls == 2
    assert window.microphone_selector.count() == 2
    assert window.device_status.text() == "Found 2 connected microphones."
    assert window.statusBar().currentMessage() == "Ready"
    assert "Microphone list refreshed: 2 connected device(s)" in caplog.text

    window.close()


def test_refresh_keeps_the_selected_microphone_when_it_is_still_connected() -> None:
    create_application(["live-caption-translation-test"])
    first_device = microphone_fixture()[0]
    usb_microphone = AudioDevice(
        index=20,
        name="USB Microphone",
        host_api="Windows WASAPI",
        max_input_channels=1,
        default_sample_rate=48_000.0,
    )
    provider_calls = 0

    def changing_device_provider() -> list[AudioDevice]:
        nonlocal provider_calls
        provider_calls += 1
        if provider_calls == 1:
            return [first_device, usb_microphone]
        return [
            AudioDevice(
                index=37,
                name="USB Microphone",
                host_api="Windows WASAPI",
                max_input_channels=1,
                default_sample_rate=48_000.0,
            ),
            first_device,
        ]

    window = MainWindow(device_provider=changing_device_provider)
    window.microphone_selector.setCurrentIndex(1)
    assert window.microphone_selector.currentData().name == "USB Microphone"

    window.refresh_devices_button.click()

    selected_device = window.microphone_selector.currentData()
    assert selected_device.name == "USB Microphone"
    assert selected_device.index == 37

    window.close()


def test_active_microphone_disconnect_stops_capture_and_refreshes() -> None:
    create_application(["live-caption-translation-test"])
    connected_names = {"Test Microphone"}
    monitors: list[FakeMicrophoneMonitor] = []

    def connected_device_provider() -> list[AudioDevice]:
        return microphone_fixture() if connected_names else []

    def monitor_factory(
        device_indices,
        level_callback,
        warning_callback,
        speech_event_callback,
        speech_segment_callback,
        caption_callback,
        recognition_language,
        max_segment_seconds,
        speech_threshold,
    ):
        monitor = FakeMicrophoneMonitor(
            device_indices,
            level_callback,
            warning_callback,
            speech_event_callback,
            speech_segment_callback,
            caption_callback,
            recognition_language,
            max_segment_seconds,
            speech_threshold,
        )
        monitors.append(monitor)
        return monitor

    window = MainWindow(
        device_provider=connected_device_provider,
        monitor_factory=monitor_factory,
        connected_name_provider=lambda: connected_names,
    )
    start_capture(window)
    assert monitors[0].started

    connected_names.clear()
    window._handle_connected_microphones_changed()

    wait_until(lambda: monitors[0].stopped and window._session.stop_operation is None)
    assert window.start_stop_button.text() == "Start microphone"
    assert not window.start_stop_button.isEnabled()
    assert window.statusBar().currentMessage() == "Microphone disconnected"
    assert "was disconnected" in window.device_status.text()
    assert window._history.list_sessions()[0].status == "incomplete"

    window.close()


def test_slow_stop_shows_caption_progress_without_blocking_the_window() -> None:
    create_application(["live-caption-translation-test"])
    release_stop = Event()
    monitors = []

    class SlowMonitor(FakeMicrophoneMonitor):
        cancelled = False

        def __init__(self, *arguments) -> None:
            super().__init__(*arguments)
            self.recognition_stats = SimpleNamespace(
                queued_segments=2,
                active_segments=1,
                active_elapsed_seconds=0.5,
                completed_segments=2,
                failed_segments=0,
                processing_seconds=4.0,
            )

        def stop(self) -> None:
            release_stop.wait(timeout=2.0)
            self.stopped = True

        def cancel_pending_captions(self) -> int:
            self.cancelled = True
            return 2

    def monitor_factory(*arguments):
        monitor = SlowMonitor(*arguments)
        monitors.append(monitor)
        return monitor

    window = MainWindow(
        device_provider=microphone_fixture,
        monitor_factory=monitor_factory,
    )
    start_capture(window)
    window.stop_button.click()

    assert window.stop_button.text() == "Stopping…"
    assert not window.stop_button.isEnabled()
    wait_until(lambda: window._finishing_dialog is not None)
    dialog = window._finishing_dialog
    assert dialog is not None
    assert "3 captions remaining" in dialog.detail.text()
    assert "about 9 seconds" in dialog.detail.text()
    assert window.caption_queue_status.text() == "Caption queue: 2 waiting  ·  1 processing"
    monitors[0].translation_stats = replace(
        monitors[0].translation_stats, queued_captions=1, active_captions=1,
    )
    wait_until(lambda: window.translation_queue_status.text() == "Translation queue: 1 waiting  ·  1 processing")

    dialog.finish_now_button.click()
    assert monitors[0].cancelled
    assert "already in progress" in dialog.message.text()

    release_stop.set()
    wait_until(lambda: monitors[0].stopped and window._session.stop_operation is None)
    assert window.start_stop_button.isEnabled()
    assert window.stop_button.isHidden()
    window.close()


def test_window_close_waits_in_background_and_closes_automatically() -> None:
    create_application(["live-caption-translation-test"])
    release_stop = Event()

    class SlowCloseMonitor(FakeMicrophoneMonitor):
        def __init__(self, *arguments) -> None:
            super().__init__(*arguments)
            self.recognition_stats = SimpleNamespace(
                queued_segments=0,
                active_segments=1,
                active_elapsed_seconds=1.0,
                completed_segments=1,
                failed_segments=0,
                processing_seconds=3.0,
            )

        def stop(self) -> None:
            release_stop.wait(timeout=2.0)
            self.stopped = True

    def monitor_factory(*arguments):
        return SlowCloseMonitor(*arguments)

    window = MainWindow(
        device_provider=microphone_fixture,
        monitor_factory=monitor_factory,
    )
    window.show()
    start_capture(window)

    started = monotonic()
    window.close()
    assert monotonic() - started < 0.5
    assert window._session.stop_operation is not None
    wait_until(lambda: window._finishing_dialog is not None)
    dialog = window._finishing_dialog
    assert dialog is not None
    assert dialog.windowTitle() == "Finishing captions before closing"
    assert dialog.finish_now_button.text() == "Skip queued captions"

    release_stop.set()
    wait_until(lambda: window._close_completed)
    assert not window.isVisible()


def test_close_during_pause_keeps_one_capture_owner_until_cleanup() -> None:
    create_application(["live-caption-translation-test"])
    release_pause = Event()
    entered_pause = Event()
    monitors = []

    class SlowPauseMonitor(FakeMicrophoneMonitor):
        stop_calls = 0

        def pause(self):
            super().pause()
            entered_pause.set()
            assert release_pause.wait(timeout=5.0)

        def stop(self):
            self.stop_calls += 1
            super().stop()

    def factory(*args):
        monitor = SlowPauseMonitor(*args)
        monitors.append(monitor)
        return monitor

    history = HistoryDatabase(":memory:")
    window = MainWindow(
        device_provider=microphone_fixture, monitor_factory=factory, history_database=history,
    )
    window.show()
    exits = []
    window.application_exit_requested.connect(lambda: exits.append(True))
    try:
        start_capture(window)
        window.pause_resume_button.click()
        assert entered_pause.wait(timeout=1.0)
        assert window.runtime_state is RuntimeState.PAUSING
        pending_pause = window._session.stop_operation
        window._toggle_pause_resume()
        window.toggle_microphone()
        window.close()
        window.close()
        assert window._session.stop_operation is pending_pause
        assert len(monitors) == 1
        assert monitors[0].pause_calls == 1
        assert not window.start_stop_button.isEnabled()
        assert not exits

        release_pause.set()
        wait_until(lambda: bool(exits))
        assert window._session.capture is None
        assert window._session.stop_operation is None
        assert monitors[0].stop_calls == 1
        assert exits == [True]
        assert history.list_sessions()[0].status == "completed"
    finally:
        release_pause.set()


def test_retired_worker_failure_cannot_stop_a_new_session() -> None:
    create_application(["live-caption-translation-test"])
    monitors = []

    def factory(*args):
        monitor = FakeMicrophoneMonitor(*args)
        monitors.append(monitor)
        return monitor

    window = MainWindow(device_provider=microphone_fixture, monitor_factory=factory)
    start_capture(window)
    window.stop_button.click()
    wait_until(lambda: window.runtime_state is RuntimeState.IDLE)
    start_capture(window)
    window.worker_failure_received.emit(
        monitors[0], WorkerFailure(WorkerStage.CAPTURE, "Late failure")
    )
    QApplication.processEvents()
    assert window.runtime_state is RuntimeState.LIVE
    assert window._session.capture.monitor is monitors[1]
    assert window.statusBar().currentMessage() == "Microphone active"
    window.close()


def test_idle_device_change_refreshes_automatically() -> None:
    create_application(["live-caption-translation-test"])
    devices = microphone_fixture()
    provider_calls = 0

    def changing_device_provider() -> list[AudioDevice]:
        nonlocal provider_calls
        provider_calls += 1
        return devices[:provider_calls]

    devices.append(
        AudioDevice(
            index=20,
            name="USB Microphone",
            host_api="Windows WASAPI",
            max_input_channels=1,
            default_sample_rate=48_000.0,
        )
    )
    window = MainWindow(
        device_provider=changing_device_provider,
        connected_name_provider=lambda: {device.name for device in devices},
    )
    assert window.microphone_selector.count() == 1

    window._handle_connected_microphones_changed()

    assert window.microphone_selector.count() == 2
    assert window.device_status.text() == "Found 2 connected microphones."

    window.close()


def test_history_search_rename_delete_and_delete_all_controls() -> None:
    create_application(["live-caption-translation-test"])
    history = HistoryDatabase(":memory:")
    first_id = history.create_session(
        title="First conversation",
        audio_source="microphone",
        language_mode="automatic",
        preferred_source_language=None,
        target_language=None,
    )
    first_message = history.add_message(
        session_id=first_id,
        speaker_label="Microphone",
        start_offset_seconds=0.0,
        end_offset_seconds=1.0,
        source_language="en",
        language_confidence=0.9,
        original_text="Find this caption",
        target_language="fr",
        translated_text="Aiguille unique",
    )
    for offset in range(1, HISTORY_PAGE_SIZE + 6):
        latest_message = history.add_message(
            session_id=first_id, speaker_label="Microphone", start_offset_seconds=offset,
            end_offset_seconds=offset + 1, source_language="en", language_confidence=0.9,
            original_text=f"Later caption {offset}", target_language=None, translated_text=None,
        )
    history.finish_session(first_id)
    second_id = history.create_session(
        title="Second conversation",
        audio_source="computer_audio",
        language_mode="automatic",
        preferred_source_language=None,
        target_language=None,
    )
    history.add_message(
        session_id=second_id, speaker_label="Speaker", start_offset_seconds=0,
        end_offset_seconds=1, source_language="fr", language_confidence=0.9,
        original_text="Aiguille de couture", target_language=None, translated_text=None,
    )
    history.finish_session(second_id)
    window = MainWindow(
        device_provider=microphone_fixture,
        history_database=history,
    )

    window.show()
    wait_until(lambda: not window._sidebar_pending and not window._timeline_pending)
    sidebar = window.conversation_sidebar
    with patch.object(history, "list_sessions", wraps=history.list_sessions) as list_sessions:
        for text in ("mis", "missing", "missing result"):
            sidebar.search_edit.setText(text)
        wait_until(lambda: sidebar.selected_key() is None)
        assert [call.args for call in list_sessions.call_args_list if "only_id" not in call.kwargs] == [
            ("missing result",)
        ]
        assert sidebar.delete_all_button.isEnabled()
        assert window._viewing_history_session_id == second_id
        list_sessions.reset_mock()
        sidebar.search_edit.setText("aiguille")
        wait_until(lambda: len(window._sidebar_matches) == 2)
        assert [call.args for call in list_sessions.call_args_list if "only_id" not in call.kwargs] == [("aiguille",)]
    matches = [sidebar.list_widget.item(i) for i in range(sidebar.list_widget.count())]
    lesson_match = next(
        item for item in matches
        if item.data(MESSAGE_MATCH_ROLE) and item.data(MESSAGE_MATCH_ROLE).session_id == first_id
    )
    assert "Aiguille unique" in lesson_match.text()

    window.search_chat_button.click()
    window.chat_search_edit.setText("aiguille")
    wait_until(lambda: window.chat_search_results.count() == 1)
    assert "Aiguille de couture" in window.chat_search_results.item(0).text()
    entered, release = Event(), Event()
    search_messages = history.search_messages

    def delayed_search(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return search_messages(*args, **kwargs)

    with patch.object(history, "search_messages", side_effect=delayed_search):
        try:
            window.chat_search_edit.setText("aiguille unique")
            wait_until(entered.is_set)
            sidebar.list_widget.itemClicked.emit(lesson_match)
        finally:
            release.set()
    wait_until(lambda: not window._timeline_pending and window.caption_chat.has_message(first_message))
    assert window.chat_search_edit.text() == ""
    assert window.chat_search_results.count() == 0
    assert not window.search_chat_button.isChecked()
    assert "Find this caption" in window.caption_chat.messages[0].message_label.text()
    assert not window.caption_chat.has_message(latest_message)
    window.to_bottom_button.click()
    wait_until(lambda: not window._timeline_pending and window.caption_chat.has_message(latest_message))

    sidebar.search_edit.clear()
    wait_until(lambda: sidebar.selected_key() == first_id)

    with patch(
        "app.ui.main_window.QInputDialog.getText",
        return_value=("Renamed lesson", True),
    ):
        window.conversation_sidebar.rename_button.click()
    assert history.get_session(first_id).title == "Renamed lesson"
    wait_until(lambda: "Renamed lesson" in window.chat_group.title())
    assert "Renamed lesson" in window.chat_group.title()

    with patch(
        "app.ui.main_window.QMessageBox.question",
        return_value=QMessageBox.StandardButton.Yes,
    ):
        window.conversation_sidebar.delete_button.click()
    assert history.get_session(first_id) is None
    wait_until(lambda: window._viewing_history_session_id == second_id and not window._timeline_pending)
    assert not window.caption_chat.has_message(first_message)

    with patch(
        "app.ui.main_window.QMessageBox.question",
        return_value=QMessageBox.StandardButton.Yes,
    ):
        window.conversation_sidebar.delete_all_button.click()
    assert history.list_sessions() == []
    window.close()


def test_manual_conversation_refresh_preserves_selection_and_reloads_content() -> None:
    create_application(["live-caption-translation-test"])
    history = HistoryDatabase(":memory:")
    session_id = history.create_session(
        title="Original title",
        audio_source="microphone",
        language_mode="automatic",
        preferred_source_language=None,
        target_language=None,
    )
    for index in range(30):
        history.add_message(
            session_id=session_id,
            speaker_label="Microphone",
            start_offset_seconds=float(index),
            end_offset_seconds=float(index + 1),
            source_language="en",
            language_confidence=0.9,
            original_text=(f"Message {index} " + "long caption text " * 8),
            target_language="fr",
            translated_text="Texte traduit",
        )
    history.finish_session(session_id)
    for index in range(12):
        extra_id = history.create_session(
            title=f"Extra conversation {index}",
            audio_source="microphone",
            language_mode="automatic",
            preferred_source_language=None,
            target_language=None,
        )
        history.finish_session(extra_id)
    window = MainWindow(
        device_provider=microphone_fixture,
        history_database=history,
    )
    window.show()
    wait_until(lambda: not window._sidebar_pending)
    window.conversation_sidebar.select_session(session_id)
    wait_until(
        lambda: window.caption_chat.verticalScrollBar().maximum() > 0
        and window.conversation_sidebar.list_widget.verticalScrollBar().maximum() > 0
    )
    conversation_scrollbar = window.caption_chat.verticalScrollBar()
    sidebar_scrollbar = window.conversation_sidebar.list_widget.verticalScrollBar()
    conversation_position = conversation_scrollbar.maximum() // 2
    sidebar_position = sidebar_scrollbar.maximum() // 2
    conversation_scrollbar.setValue(conversation_position)
    sidebar_scrollbar.setValue(sidebar_position)

    history.rename_session(session_id, "Externally updated title")
    assert window.refresh_chat_button.text() == "Refresh chat"
    assert window.chat_group.isAncestorOf(window.refresh_chat_button)
    window.refresh_chat_button.click()
    wait_until(
        lambda: conversation_scrollbar.value() == conversation_position
        and sidebar_scrollbar.value() == sidebar_position
        and "Externally updated title" in window.chat_group.title()
    )

    assert window.conversation_sidebar.selected_key() == session_id
    assert conversation_scrollbar.value() == conversation_position
    assert sidebar_scrollbar.value() == sidebar_position
    assert "Externally updated title" in window.chat_group.title()
    assert any(
        "Externally updated title"
        in window.conversation_sidebar.list_widget.item(row).text()
        for row in range(window.conversation_sidebar.list_widget.count())
    )
    window.close()


def test_reopened_history_shows_audio_gap_separately_from_pause_and_resume() -> None:
    create_application(["live-caption-translation-test"])
    history = HistoryDatabase(":memory:")
    session_id = history.create_session(
        title="Paused conversation",
        audio_source="microphone",
        language_mode="automatic",
        preferred_source_language=None,
        target_language=None,
    )
    history.add_message(
        session_id=session_id,
        speaker_label="Microphone",
        start_offset_seconds=0.0,
        end_offset_seconds=1.0,
        source_language="en",
        language_confidence=0.9,
        original_text="Before the pause",
        target_language="fr",
        translated_text="Avant la pause",
        created_at="2026-12-01T00:00:12+00:00",
        capture_started_at="2026-12-01T00:00:00+00:00",
        capture_ended_at="2026-12-01T00:00:01+00:00",
    )
    history.add_audio_gap(
        session_id, 1.0, 3.0,
        "2026-12-01T00:00:01+00:00", "2026-12-01T00:00:03+00:00",
    )
    history.pause_session(session_id, occurred_at="2026-12-01T00:00:04+00:00")
    history.resume_session(session_id, occurred_at="2026-12-01T00:00:10+00:00")
    history.finish_session(session_id)

    window = MainWindow(
        device_provider=microphone_fixture,
        history_database=history,
    )
    wait_until(lambda: len(window.caption_chat.findChildren(QLabel, "conversationEvent")) == 3)
    event_texts = [
        label.text()
        for label in window.caption_chat.findChildren(QLabel, "conversationEvent")
    ]

    assert [text.split("  ·  ")[0] for text in event_texts] == [
        "Audio gap (2.00 s)", "Paused", "Resumed",
    ]
    assert [text.rsplit("  ·  ", 1)[1] for text in event_texts] == [
        datetime(2026, 12, 1, 0, 0, second, tzinfo=timezone.utc)
        .astimezone().strftime("%H:%M:%S")
        for second in (1, 4, 10)
    ]
    assert window.caption_chat.messages[0].time_label.text() == (
        datetime(2026, 12, 1, tzinfo=timezone.utc).astimezone().strftime("%H:%M:%S")
    )
    assert window.caption_chat._layout.itemAt(1).widget().objectName() != "conversationEvent"
    window.close()


def test_history_maintenance_control_reports_healthy_database() -> None:
    create_application(["live-caption-translation-test"])
    window = MainWindow(
        device_provider=microphone_fixture,
        history_database=HistoryDatabase(":memory:"),
    )

    with patch("app.ui.main_window.QMessageBox.information") as information:
        window.conversation_sidebar.maintenance_button.click()
        wait_until(lambda: information.called)

    information.assert_called_once()
    assert "healthy" in information.call_args.args[1].lower()
    assert window.statusBar().currentMessage() == "History database is healthy"
    window.close()


def test_close_waits_for_background_history_maintenance(monkeypatch) -> None:
    create_application(["history-maintenance-test"])
    history = HistoryDatabase(":memory:")
    window = MainWindow(device_provider=microphone_fixture, history_database=history)
    entered, release = Event(), Event()
    maintain = history.maintain

    def blocked_maintenance():
        entered.set()
        assert release.wait(5)
        return maintain()

    monkeypatch.setattr(history, "maintain", blocked_maintenance)
    try:
        window.conversation_sidebar.maintenance_button.click()
        wait_until(entered.is_set)
        assert not window.start_stop_button.isEnabled()
        window.close()
        assert not window._close_completed
        assert "Waiting for the history operation" in window.statusBar().currentMessage()
    finally:
        release.set()
    wait_until(lambda: window._close_completed)
    history.close()


def test_window_backs_up_and_restores_to_a_separate_file(tmp_path, monkeypatch) -> None:
    create_application(["history-copy-test"])
    history_path = tmp_path / "active.sqlite3"
    backup_path = tmp_path / "backup.sqlite3"
    restored_path = tmp_path / "restored.sqlite3"
    with closing(HistoryDatabase(history_path)) as history:
        session_id = history.create_session(
            title="Backup conversation", audio_source="microphone", language_mode="automatic",
            preferred_source_language=None, target_language=None,
        )
        history.finish_session(session_id)
        window = MainWindow(device_provider=microphone_fixture, history_database=history)
        destinations = iter((backup_path, restored_path))
        monkeypatch.setattr(
            "app.ui.main_window.QFileDialog.getSaveFileName",
            lambda *args, **kwargs: (str(next(destinations)), ""),
        )
        monkeypatch.setattr(
            "app.ui.main_window.QFileDialog.getOpenFileName", lambda *args: (str(backup_path), ""),
        )
        window.conversation_sidebar.backup_button.click()
        wait_until(lambda: window.statusBar().currentMessage().startswith("History backup saved"))
        history.rename_session(session_id, "Current conversation")
        window.conversation_sidebar.restore_button.click()
        wait_until(lambda: window.statusBar().currentMessage().startswith("Restored history copy saved"))
        with closing(HistoryDatabase(restored_path)) as restored:
            assert restored.get_session(session_id).title == "Backup conversation"
        assert history.get_session(session_id).title == "Current conversation"
        window.close()
        wait_until(lambda: window._close_completed)


def test_maintenance_waits_for_pending_caption_work() -> None:
    create_application(["history-maintenance-test"])
    history = HistoryDatabase(":memory:")
    window = MainWindow(device_provider=microphone_fixture, history_database=history)
    with patch.object(window._session, "caption_work_pending", return_value=True), patch.object(
        history, "maintain"
    ) as maintain:
        window.conversation_sidebar.maintenance_button.click()
    maintain.assert_not_called()
    assert "Wait for caption processing" in window.statusBar().currentMessage()
    window.close()
    history.close()


def test_window_close_releases_only_the_database_it_owns() -> None:
    create_application(["live-caption-translation-test"])
    owned = HistoryDatabase(":memory:")
    borrowed = HistoryDatabase(":memory:")
    with patch("app.ui.main_window.HistoryDatabase", return_value=owned):
        window = MainWindow(device_provider=microphone_fixture)
    other_window = MainWindow(device_provider=microphone_fixture, history_database=borrowed)

    window.close()
    other_window.close()
    wait_until(lambda: window._close_completed and other_window._close_completed)
    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        owned.integrity_check()
    assert borrowed.integrity_check() == ("ok",)
    borrowed.close()


def test_history_recovery_respects_the_lock_from_another_process(tmp_path, monkeypatch) -> None:
    create_application(["still-recording-test"])
    database_path = tmp_path / "shared.sqlite3"
    monkeypatch.setenv("LIVE_CAPTION_HISTORY_PATH", str(database_path))
    with closing(HistoryDatabase(database_path)) as history:
        interrupted = history.create_session(
            title="Recording", audio_source="microphone", language_mode="automatic",
            preferred_source_language=None, target_language=None,
        )
    command = (
        "import os, sys; from PySide6.QtCore import QLockFile; "
        "lock = QLockFile(sys.argv[1]); lock.setStaleLockTime(0); "
        "assert lock.tryLock(0); print('ready', flush=True); sys.stdin.readline(); os._exit(0)"
    )
    with subprocess.Popen(
        [sys.executable, "-c", command, f"{database_path}.lock"],
        text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    ) as owner:
        try:
            assert owner.stdout.readline().strip() == "ready"
            with pytest.raises(HistoryInUseError):
                MainWindow(device_provider=microphone_fixture)
            with closing(HistoryDatabase(database_path)) as history:
                assert history.get_session(interrupted).status == "live"
            monkeypatch.setenv("LIVE_CAPTION_HISTORY_PATH", str(tmp_path / "other.sqlite3"))
            independent = MainWindow(device_provider=microphone_fixture)
            independent.close()
        finally:
            owner.communicate("\n", timeout=10)
    assert owner.returncode == 0

    monkeypatch.setenv("LIVE_CAPTION_HISTORY_PATH", str(database_path))
    window = MainWindow(device_provider=microphone_fixture)
    assert window._history.get_session(interrupted).status == "incomplete"
    window.close()
    wait_until(lambda: window._close_completed)
    reopened = MainWindow(device_provider=microphone_fixture)
    reopened.close()


def test_blocked_caption_view_catches_up_in_pages_from_committed_history() -> None:
    create_application(["live-caption-translation-test"])
    history = HistoryDatabase(":memory:")
    window = MainWindow(
        device_provider=microphone_fixture,
        monitor_factory=FakeMicrophoneMonitor,
        history_database=history,
    )
    start_capture(window)
    session_id = window._session.history_session_id
    count = MAX_CAPTION_VIEW_EVENTS * 2 + CAPTION_VIEW_BATCH + 1

    def source_caption(index):
        return RecognitionResult(
            index * 16_000, (index + 1) * 16_000,
            f"Caption {index}", "en", 0.99, 0.2, live_chunk_key=str(index),
        )

    def publish():
        for index in range(count):
            original = source_caption(index)
            window._session.queue_caption(OriginalCaption(original, None))
            window._session.queue_caption(TranslationResult(original, f"FR {index}", "fr", 0.1))

    producer = Thread(target=publish)
    producer.start()
    producer.join(timeout=3)
    assert not producer.is_alive()
    assert window.caption_chat.messages == ()
    assert len(history.get_messages(session_id)) == count
    assert len(window._session._caption_view_events) <= MAX_CAPTION_VIEW_EVENTS

    # A new caption published during the first page must appear after the restored rows.
    with patch.object(history, "get_message_range", wraps=history.get_message_range) as pages:
        window._drain_queued_captions()
        wait_until(lambda: len(window.caption_chat.messages) >= CAPTION_VIEW_BATCH)
        newest = source_caption(count)
        window._session.queue_caption(OriginalCaption(newest, None))
        wait_until(lambda: len(window.caption_chat.messages) == count + 1)

    assert pages.call_count >= 3
    assert all(call.kwargs["limit"] == CAPTION_VIEW_BATCH for call in pages.call_args_list)
    assert [bubble.original_text for bubble in window.caption_chat.messages] == [
        f"Caption {index}" for index in range(count + 1)
    ]
    assert window.caption_chat.messages[count - 1].translated_text == f"FR {count - 1}"
    assert f"Caption {count}" in window.caption_overlay.caption_label.text()
    window.close()


def test_large_conversation_pages_and_updates_only_visible_changed_captions() -> None:
    create_application(["large-history-test"])
    with closing(HistoryDatabase(":memory:")) as history:
        session_id = history.create_session(
            title="Large conversation", audio_source="microphone", language_mode="automatic",
            preferred_source_language=None, target_language=None,
        )
        message_ids = []
        for index in range(10_000):
            message_ids.append(history.add_message(
                session_id=session_id, speaker_label="Microphone", start_offset_seconds=index,
                end_offset_seconds=index + 1, source_language="en", language_confidence=0.9,
                original_text=f"Caption {index}", target_language="fr", translated_text=None,
                translation_state="pending", created_at="2026-12-01T00:00:00+00:00",
            ))
        history.finish_session(session_id)
        window = MainWindow(device_provider=microphone_fixture, history_database=history)
        window.show()
        try:
            wait_until(lambda: window.caption_chat.verticalScrollBar().maximum() > 0
                       and window.caption_chat.is_at_bottom()
                       and len(window.caption_chat.visible_message_ids()) < HISTORY_PAGE_SIZE)
            assert len(window.caption_chat.messages) == HISTORY_PAGE_SIZE
            assert window.caption_chat.messages[0].original_text == f"Caption {10_000 - HISTORY_PAGE_SIZE}"
            visible_id = message_ids[-1]
            old_id = message_ids[-HISTORY_PAGE_SIZE]
            assert visible_id in window.caption_chat.visible_message_ids()
            assert old_id not in window.caption_chat.visible_message_ids()
            event = CaptionHistoryRefresh(session_id)
            for message_id in (message_ids[0], old_id, visible_id):
                history.update_caption_translation(
                    session_id, message_id, state="complete", translated_text=f"FR {message_id}",
                )
                event.changes.add(message_id)

            with patch.object(history, "get_messages_by_spans", wraps=history.get_messages_by_spans) as reads:
                window._present_session_event(event)
                wait_until(lambda: window.caption_chat.messages[-1].translated_text == f"FR {visible_id}")
                reads.assert_called_once_with(session_id, ((visible_id, visible_id),))
                assert window.caption_chat.messages[0].translated_text is None
                scrollbar = window.caption_chat.verticalScrollBar()
                scrollbar.setValue(0)
                wait_until(lambda: len(window.caption_chat.messages) == 2 * HISTORY_PAGE_SIZE
                           and window.caption_chat.messages[HISTORY_PAGE_SIZE].translated_text == f"FR {old_id}")
                assert scrollbar.value() > 0
                assert reads.call_args.args[1] == ((old_id, old_id),)
        finally:
            window.close()
            wait_until(lambda: window._close_completed)


def test_slow_history_page_cannot_replace_new_selection_and_pages_are_cached() -> None:
    create_application(["history-selection-test"])
    with closing(HistoryDatabase(":memory:")) as history:
        def make_conversation(title):
            session_id = history.create_session(
                title=title, audio_source="microphone", language_mode="automatic",
                preferred_source_language=None, target_language=None,
            )
            history.add_message(
                session_id=session_id, speaker_label="Microphone", start_offset_seconds=0,
                end_offset_seconds=1, source_language="en", language_confidence=0.9,
                original_text=title, target_language=None, translated_text=None,
            )
            history.finish_session(session_id)
            return session_id

        older = make_conversation("Earlier")
        newer = make_conversation("Recent")
        entered, release = Event(), Event()
        read_page = history.get_timeline_page

        def delayed_page(session_id, **kwargs):
            if session_id == older:
                entered.set()
                assert release.wait(5)
            return read_page(session_id, **kwargs)

        window = MainWindow(device_provider=microphone_fixture, history_database=history)
        try:
            wait_until(lambda: bool(window.caption_chat.messages))
            with patch.object(history, "get_timeline_page", side_effect=delayed_page) as reads:
                window.conversation_sidebar.select_session(older)
                assert entered.wait(3)
                window.conversation_sidebar.select_session(newer)
                assert window.caption_chat.messages[0].original_text == "Recent"
                release.set()
                wait_until(lambda: window._history_reader._active is None)
                assert window.caption_chat.messages[0].original_text == "Recent"
                reads.assert_called_once()
        finally:
            release.set()
            window.close()
            wait_until(lambda: window._close_completed)


def test_backfilled_caption_uses_audio_order_in_chat_and_keeps_latest_overlay() -> None:
    create_application(["catch-up-chat-test"])
    window = MainWindow(device_provider=microphone_fixture, monitor_factory=FakeMicrophoneMonitor)
    start_capture(window)
    origin = datetime(2026, 12, 1, tzinfo=timezone.utc)
    for start, text in ((32_000, "Recent"), (0, "Backfilled")):
        window._session.queue_caption(OriginalCaption(RecognitionResult(
            start, start + 16_000, text, "en", 0.9, 0.1,
            live_chunk_key=f"{start}:{start + 16_000}", capture_origin=origin,
        ), None))
        window._drain_queued_captions()
        if start:
            recent_id = window.caption_overlay.message_id

    assert [bubble.original_text for bubble in window.caption_chat.messages] == ["Backfilled", "Recent"]
    assert window.caption_overlay.message_id == recent_id
    window.stop_button.click()
    wait_until(lambda: window.runtime_state is RuntimeState.IDLE)
    window._refresh_conversations_by_user()
    assert [bubble.original_text for bubble in window.caption_chat.messages] == ["Backfilled", "Recent"]
    window.close()


def test_main_file_can_be_loaded_directly() -> None:
    project_root = Path(__file__).resolve().parent.parent
    command = (
        "import runpy; "
        "runpy.run_path('app/main.py', run_name='direct_startup_import_test')"
    )

    result = subprocess.run(
        [sys.executable, "-I", "-c", command],
        cwd=project_root,
        timeout=30,
        capture_output=True,
        check=False,
        text=True,
    )

    assert result.returncode == 0, result.stderr



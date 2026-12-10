"""Exercise capture preparation and worker failures through the live window."""

from contextlib import closing
from datetime import datetime
import sqlite3
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QLabel

from app.audio import loopback, microphone
from app.audio.devices import AudioDevice
from app.core.state import RuntimeState, WorkerStage
from app.history.database import HistoryDatabase
from app.main import create_application
from app.speech.vad import SpeechSegment
from app.core import session
from app.ui.main_window import MainWindow
from app.ui.overlay_settings import MemorySettings


def fail(*_args, **_kwargs):
    raise RuntimeError("Simulated worker failure")


def wait_until(predicate):
    deadline = monotonic() + 3.0
    while monotonic() < deadline:
        QApplication.processEvents()
        if predicate():
            return
        sleep(0.01)
    assert predicate()


@pytest.fixture
def worker_session(monkeypatch):
    class FakeStream:
        samplerate = 16_000
        active = False

        def __init__(self, *, callback, **_options):
            self.callback = callback

        def start(self):
            self.active = True
            self.callback(np.ones(512, dtype=np.float32), 512, None, None)

        def stop(self):
            self.active = False

        def close(self):
            self.closed = True

    monkeypatch.setattr(microphone.sd, "InputStream", FakeStream)
    release_model_load = Event()
    monitors = []

    def open_session(
        stage=None, *, use_loopback=False, wait_for_live=True, configure=None,
        history_path=":memory:",
    ):
        def make_monitor(device, *args, **kwargs):
            monitor_type = (
                loopback.LoopbackCaptureMonitor
                if use_loopback
                else microphone.MicrophoneLevelMonitor
            )
            monitor = monitor_type(device, *args, **kwargs)
            monitors.append(monitor)

            def create_model():
                if stage is WorkerStage.RECOGNITION:
                    assert release_model_load.wait(timeout=5.0)
                    fail()
                return SimpleNamespace(
                    transcribe=lambda *_args, **_kwargs: (
                        [SimpleNamespace(text="Hello")],
                        SimpleNamespace(language="en"),
                    )
                )

            monitor.pipeline.recognition_worker._model_factory = create_model
            detector = fail if stage is WorkerStage.VAD else lambda _samples: None
            monitor.pipeline.voice_activity_worker._detector_factory = lambda: detector
            monitor.pipeline.translation_worker._model_factory = (
                fail if stage is WorkerStage.TRANSLATION
                else lambda *_args: SimpleNamespace(translate=lambda _text: "Bonjour")
            )
            if monitor.pipeline.speaker_worker is not None:
                monitor.pipeline.speaker_worker._model_factory = fail
            if configure is not None:
                configure(monitor, history)
            return monitor

        history = HistoryDatabase(history_path)
        window = MainWindow(
            device_provider=lambda: [AudioDevice(1, "Test mic", "Test API", 1, 16_000)],
            output_device_provider=lambda: [loopback.OutputAudioDevice("1", "Test output")],
            monitor_factory=make_monitor,
            loopback_monitor_factory=make_monitor,
            history_database=history,
            interface_settings=MemorySettings(),
        )
        if use_loopback:
            window.computer_audio_source_button.click()
        window.speaker_identification_checkbox.setChecked(stage is WorkerStage.SPEAKER)
        window.start_stop_button.click()
        if wait_for_live:
            wait_until(lambda: window.runtime_state is RuntimeState.LIVE)
        return window, monitors[-1], history, release_model_load

    create_application(["worker-failure-test"])
    yield open_session
    release_model_load.set()


@pytest.mark.parametrize(
    "stage",
    [WorkerStage.CAPTURE, WorkerStage.AUDIO_PROCESSING, WorkerStage.VAD],
)
def test_required_worker_failure_stops_and_keeps_accepted_caption(worker_session, monkeypatch, stage):
    window, monitor, history, _release = worker_session(stage)
    session_id = history.list_sessions()[0].id
    recorded_audio = np.ones(512, dtype=np.float32)
    monitor.pipeline._handle_speech_segment(SpeechSegment(recorded_audio, 0, 512))

    if stage is WorkerStage.CAPTURE:
        monkeypatch.setattr(monitor.pipeline, "accept_audio", fail)
    elif stage is WorkerStage.AUDIO_PROCESSING:
        monkeypatch.setattr(monitor.pipeline.processing_worker, "_create_resampler", fail)
    monitor._stream.callback(recorded_audio, 512, None, None)

    wait_until(lambda: window.runtime_state is RuntimeState.ERROR)
    assert window._session.stop_operation is None
    assert window.start_stop_button.isEnabled()
    assert window.statusBar().currentMessage() == f"{stage.value} failed"
    assert "Simulated worker failure" in window.device_status.text()
    assert history.list_sessions()[0].status == "incomplete"
    assert not monitor.is_running
    if stage is not WorkerStage.CAPTURE:
        queued_frames = monitor.pipeline.audio_buffer.stats.queued_frames
        monitor.pipeline.accept_audio(recorded_audio, 16_000)
        assert monitor.pipeline.audio_buffer.stats.queued_frames == queued_frames
    [caption] = history.get_messages(session_id)
    assert caption.original_text == "Hello"
    assert caption.translated_text == "Bonjour"


@pytest.mark.parametrize("stage", [WorkerStage.TRANSLATION, WorkerStage.SPEAKER])
def test_optional_worker_failure_preserves_captions(worker_session, stage):
    window, monitor, history, _release = worker_session(stage)
    session_id = history.list_sessions()[0].id
    samples = np.ones(16_000, dtype=np.float32)
    monitor.pipeline._handle_speech_segment(SpeechSegment(samples, 0, samples.size))
    expected_state = "failed" if stage is WorkerStage.TRANSLATION else "complete"
    wait_until(
        lambda: any(
            caption.translation_state == expected_state
            and (stage is WorkerStage.TRANSLATION or caption.speaker_label == "Unknown")
            for caption in history.get_messages(session_id)
        )
    )
    assert window.runtime_state is RuntimeState.LIVE
    wait_until(lambda: window.device_status.text().startswith(f"{stage.value} failed"))
    [caption] = history.get_messages(session_id)
    assert caption.original_text == "Hello"
    if stage is WorkerStage.TRANSLATION:
        assert caption.translated_text is None
        assert caption.warning
    else:
        assert caption.translated_text == "Bonjour"
        assert caption.speaker_label == "Unknown"
    window.stop_button.click()
    wait_until(lambda: window.runtime_state is RuntimeState.IDLE)
    assert history.list_sessions()[0].status == "completed"


def test_originals_appear_first_and_deferred_translations_survive_restart(
    worker_session, monkeypatch, tmp_path
):
    history_path = tmp_path / "history.sqlite3"
    translating = Event()
    release_translation = Event()
    last_caption_recognizing = Event()
    release_recognition = Event()
    originals = iter(["First caption", "Second caption", "Third caption"])

    def translate(_text):
        translating.set()
        assert release_translation.wait(timeout=5.0)
        return "Premier sous-titre"

    def transcribe(*_args, **_kwargs):
        original = next(originals)
        if original == "Third caption":
            last_caption_recognizing.set()
            assert release_recognition.wait(timeout=5.0)
        return [SimpleNamespace(text=original)], SimpleNamespace(language="en")

    def configure(monitor, _history):
        monitor.pipeline.recognition_worker._model_factory = lambda: SimpleNamespace(
            transcribe=transcribe
        )
        monitor.pipeline.translation_worker._model_factory = lambda *_: SimpleNamespace(
            translate=translate
        )

    window, monitor, history, _ = worker_session(
        configure=configure, history_path=history_path
    )
    session_id = history.list_sessions()[0].id
    samples = np.ones(16_000, dtype=np.float32)
    try:
        for index in range(3):
            monitor.pipeline._handle_speech_segment(
                SpeechSegment(samples, index * samples.size, (index + 1) * samples.size)
            )
        wait_until(
            lambda: translating.is_set()
            and last_caption_recognizing.is_set()
            and len(window.caption_chat.messages) == 2
        )
        first, second = window.caption_chat.messages
        [first_saved, second_saved] = history.get_messages(session_id)
        assert first.message_label.text() == "EN: First caption\nTranslation pending"
        assert second.message_label.text() == "EN: Second caption\nTranslation pending"
        assert first_saved.translation_state == second_saved.translation_state == "pending"

        window.stop_button.click()
        wait_until(lambda: window._finishing_dialog is not None)
        window._finishing_dialog.translate_later_button.click()
        release_recognition.set()
        wait_until(lambda: len(window.caption_chat.messages) == 3)
        release_translation.set()
        wait_until(lambda: window.runtime_state is RuntimeState.IDLE)
        assert window.caption_chat.messages[:2] == (first, second)
        assert first.message_label.text() == "EN: First caption\nFR: Premier sous-titre"
        assert "Third caption" in window.caption_overlay.caption_label.text()
        saved = history.get_messages(session_id)
        assert [caption.translation_state for caption in saved] == [
            "complete", "pending", "pending"
        ]
        assert all(caption.caption_completed_at is not None for caption in saved)
        assert datetime.fromisoformat(saved[0].caption_completed_at) <= datetime.fromisoformat(
            saved[0].translation_completed_at
        )
        assert all(caption.translation_completed_at is None for caption in saved[1:])
        assert monitor.pipeline.translation_stats.deferred_captions == 2
        assert monitor.pipeline.translation_stats.failed_captions == 0
        assert [caption.id for caption in saved][:2] == [first_saved.id, second_saved.id]
    finally:
        release_recognition.set()
        release_translation.set()
    window.close()
    wait_until(lambda: window._close_completed)
    history.close()

    calls = []

    def translate_saved(text, source, target):
        calls.append((text, source, target))
        if text == "Third caption" and len(calls) == 2:
            raise RuntimeError("Simulated translation error")
        return {
            "Second caption": "Deuxieme sous-titre",
            "Third caption": "Troisieme sous-titre",
        }[text]

    monkeypatch.setattr(
        session, "LocalTranslator", lambda: SimpleNamespace(translate=translate_saved)
    )
    with closing(HistoryDatabase(history_path)) as reopened:
        replay = MainWindow(
            device_provider=lambda: [],
            output_device_provider=lambda: [],
            history_database=reopened,
            interface_settings=MemorySettings(),
        )
        try:
            button = replay.finish_pending_translations_button
            wait_until(button.isEnabled)
            assert button.text() == "Finish pending translate captions"
            assert button.isEnabled()
            before = replay.caption_chat.messages
            button.click()
            wait_until(lambda: replay._session.saved_translation is None)
            assert before[-1].translation_state == "failed"
            assert "Translation failed" in before[-1].message_label.text()
            assert reopened.get_messages(session_id)[-1].translation_completed_at is None
            assert button.isEnabled()
            button.click()
            wait_until(lambda: replay._session.saved_translation is None)
            assert replay.caption_chat.messages == before
            assert [bubble.translated_text for bubble in before] == [
                "Premier sous-titre", "Deuxieme sous-titre", "Troisieme sous-titre"
            ]
            assert calls == [
                ("Second caption", "en", "fr"),
                ("Third caption", "en", "fr"),
                ("Third caption", "en", "fr"),
            ]
            translated = reopened.get_messages(session_id)
            assert [caption.id for caption in translated] == [caption.id for caption in saved]
            assert [caption.caption_completed_at for caption in translated] == [
                caption.caption_completed_at for caption in saved
            ]
            assert translated[0].translation_completed_at == saved[0].translation_completed_at
            assert all(
                datetime.fromisoformat(caption.caption_completed_at)
                <= datetime.fromisoformat(caption.translation_completed_at)
                for caption in translated
            )
            assert [item.id for item in reopened.list_sessions("Troisieme")] == [session_id]
            assert not button.isEnabled()
        finally:
            replay.close()
            wait_until(lambda: replay._session.saved_translation is None)


def test_slow_speaker_detection_updates_the_original_bubble(worker_session):
    speaker_started = Event()
    release_speaker = Event()

    def compute(_samples):
        speaker_started.set()
        assert release_speaker.wait(timeout=5.0)
        return np.array([1.0, 0.0], dtype=np.float32)

    def configure(monitor, _history):
        monitor.pipeline.speaker_worker._model_factory = lambda: SimpleNamespace(
            dimension=2, compute=compute
        )

    window, monitor, history, _ = worker_session(WorkerStage.SPEAKER, configure=configure)
    session_id = history.list_sessions()[0].id
    samples = np.ones(16_000, dtype=np.float32)
    try:
        monitor.pipeline._handle_speech_segment(SpeechSegment(samples, 0, samples.size))
        wait_until(
            lambda: speaker_started.is_set()
            and bool(window.caption_chat.messages)
            and window.caption_chat.messages[0].translated_text == "Bonjour"
        )
        [bubble] = window.caption_chat.messages
        assert bubble.session_person_id is None
        release_speaker.set()
        wait_until(lambda: bubble.session_person_id is not None)
        assert window.caption_chat.messages == (bubble,)
        [row] = history.get_messages(session_id)
        assert row.session_person_id == bubble.session_person_id
        assert row.speaker_label == bubble.speaker_label.text() == "Person A"
    finally:
        release_speaker.set()
    window.stop_button.click()
    wait_until(lambda: window.runtime_state is RuntimeState.IDLE)


def test_speaker_can_finish_while_original_history_write_is_blocked(worker_session, monkeypatch):
    saving, release_save, release_speaker, speaker_delivered = (
        Event(), Event(), Event(), Event()
    )

    def configure(monitor, _history):
        worker = monitor.pipeline.speaker_worker
        on_result = worker._result_callback

        def compute(_samples):
            assert release_speaker.wait(3)
            return np.array([1.0, 0.0], dtype=np.float32)

        def deliver(result):
            on_result(result)
            speaker_delivered.set()

        worker._model_factory = lambda: SimpleNamespace(dimension=2, compute=compute)
        worker._result_callback = deliver

    window, monitor, history, _ = worker_session(WorkerStage.SPEAKER, configure=configure)
    session_id = window._session.history_session_id
    add_message = history.add_message

    def delayed_write(**kwargs):
        saving.set()
        assert release_save.wait(3)
        return add_message(**kwargs)

    monkeypatch.setattr(history, "add_message", delayed_write)
    samples = np.ones(16_000, dtype=np.float32)
    try:
        monitor.pipeline._handle_speech_segment(SpeechSegment(samples, 0, samples.size))
        assert saving.wait(3)
        release_speaker.set()
        assert speaker_delivered.wait(1)
        assert history.get_messages(session_id) == []
    finally:
        release_save.set()
        release_speaker.set()
    window.stop_button.click()
    wait_until(lambda: window.runtime_state is RuntimeState.IDLE)
    [stored] = history.get_messages(session_id)
    assert stored.speaker_label == "Person A"
    assert stored.translated_text == "Bonjour"


def test_missing_speaker_callback_does_not_block_live_caption_or_shutdown(worker_session):
    discarded = Event()

    def configure(monitor, _history):
        worker = monitor.pipeline.speaker_worker
        worker._model_factory = lambda: SimpleNamespace(
            dimension=2, compute=lambda _: np.array([1.0, 0.0], dtype=np.float32),
        )
        worker._result_callback = lambda _: discarded.set()

    window, monitor, history, _ = worker_session(WorkerStage.SPEAKER, configure=configure)
    session_id = window._session.history_session_id
    try:
        monitor.pipeline._handle_speech_segment(SpeechSegment(np.ones(16_000), 0, 16_000))
        assert discarded.wait(timeout=3)
        wait_until(lambda: bool(window.caption_chat.messages))
    finally:
        window.stop_button.click()
        wait_until(lambda: window.runtime_state is RuntimeState.IDLE)
    [stored] = history.get_messages(session_id)
    assert (stored.original_text, stored.translated_text) == ("Hello", "Bonjour")
    assert stored.speaker_label == "Microphone"
    assert stored.session_person_id is None
    assert not monitor.pipeline._awaiting_speaker


def test_repeated_skip_finishes_active_work_and_cancels_each_queued_stage_once(worker_session):
    recognition_started = Event()
    speaker_started = Event()
    translation_started = Event()
    release = Event()
    recognized, matched, translated = [], [], []

    def recognize(samples, **_options):
        caption = int(samples[0])
        recognized.append(caption)
        if caption == 2:
            recognition_started.set()
            assert release.wait(5)
        return [SimpleNamespace(text=f"Caption {caption}")], SimpleNamespace(language="en")

    def match(samples):
        matched.append(int(samples[0]))
        speaker_started.set()
        assert release.wait(5)
        return np.array([1.0, 0.0], dtype=np.float32)

    def translate(text):
        translated.append(text)
        translation_started.set()
        assert release.wait(5)
        return "Traduit"

    def configure(monitor, _history):
        pipeline = monitor.pipeline
        pipeline.recognition_worker._model_factory = lambda: SimpleNamespace(transcribe=recognize)
        pipeline.speaker_worker._model_factory = lambda: SimpleNamespace(dimension=2, compute=match)
        pipeline.translation_worker._model_factory = lambda *_: SimpleNamespace(translate=translate)

    window, monitor, history, _ = worker_session(WorkerStage.SPEAKER, configure=configure)
    session_id = window._session.history_session_id
    try:
        for caption in (1, 2, 3):
            start = (caption - 1) * 16_000
            monitor.pipeline._handle_speech_segment(SpeechSegment(
                np.full(16_000, caption, dtype=np.float32), start, start + 16_000,
            ))
        wait_until(lambda: recognition_started.is_set() and speaker_started.is_set() and translation_started.is_set())
        window.stop_button.click()
        assert window.runtime_state is RuntimeState.STOPPING
        assert window._session.skip_remaining()
        assert window._session.skip_remaining()
    finally:
        release.set()

    wait_until(lambda: window.runtime_state is RuntimeState.IDLE)
    first, second, third = history.get_messages(session_id)
    assert recognized == [1, 2]
    assert matched == [1]
    assert translated == ["Caption 1"]
    assert (first.translation_state, first.speaker_label) == ("complete", "Person A")
    assert (second.translation_state, second.speaker_label) == ("skipped", "Unknown")
    assert third.warning and "cancelled" in third.original_text
    assert monitor.pipeline.recognition_stats.cancelled_segments == 1
    assert monitor.pipeline.translation_stats.cancelled_captions == 1
    assert monitor.pipeline.speaker_identification_stats.unknown_segments == 2
    assert not monitor.pipeline.has_pending_captions


def test_failure_during_stop_marks_history_incomplete_before_queued_gui_event(
    worker_session, monkeypatch
):
    window, monitor, history, _release = worker_session()
    entered = Event()
    release = Event()

    def fail_while_draining(_sample_rate):
        entered.set()
        assert release.wait(timeout=5.0)
        fail()

    try:
        monkeypatch.setattr(monitor.pipeline.processing_worker, "_create_resampler", fail_while_draining)
        monitor._stream.callback(np.ones(512, dtype=np.float32), 512, None, None)
        assert entered.wait(timeout=1.0)
        window.stop_button.click()
        release.set()
        assert window._session.stop_operation is not None
        window._session.stop_operation.thread.join(timeout=3.0)
        window._poll_microphone_stop()
        assert window.runtime_state is RuntimeState.ERROR
        assert history.list_sessions()[0].status == "incomplete"
        assert window.statusBar().currentMessage() == "Audio preparation failed"
    finally:
        release.set()


def test_health_check_detects_inactive_microphone(worker_session):
    window, monitor, history, _release = worker_session(None)
    monitor._stream.active = False
    window._update_performance_stats()

    wait_until(lambda: window.runtime_state is RuntimeState.ERROR)
    assert history.list_sessions()[0].status == "incomplete"
    assert "device stopped unexpectedly" in window.device_status.text()


@pytest.mark.parametrize(
    ("worker_name", "stage"),
    [
        ("voice_activity_worker", WorkerStage.VAD),
        ("recognition_worker", WorkerStage.RECOGNITION),
    ],
)
def test_health_check_detects_worker_exit_without_event(worker_session, worker_name, stage):
    window, monitor, history, _release = worker_session(None)
    getattr(monitor.pipeline, worker_name).stop()
    window._update_performance_stats()

    wait_until(lambda: window.runtime_state is RuntimeState.ERROR)
    assert history.list_sessions()[0].status == "incomplete"
    assert window.statusBar().currentMessage() == f"{stage.value} failed"
    assert "worker exited unexpectedly" in window.device_status.text()


def test_loopback_read_failure_stops_session(worker_session, monkeypatch):
    release_read = Event()

    class Recorder:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def record(self, **_kwargs):
            assert release_read.wait(timeout=5.0)
            fail()

    monkeypatch.setattr(
        loopback.sc, "get_microphone",
        lambda *_args, **_kwargs: SimpleNamespace(recorder=lambda **_options: Recorder()),
    )
    try:
        window, monitor, history, _release = worker_session(None, use_loopback=True)
        release_read.set()
        wait_until(lambda: window.runtime_state is RuntimeState.ERROR)
        assert history.list_sessions()[0].status == "incomplete"
        assert window.statusBar().currentMessage() == "Audio capture failed"
        assert not monitor.is_running
    finally:
        release_read.set()


@pytest.mark.parametrize("use_loopback", [False, True])
def test_capture_sources_use_the_same_caption_lifecycle(worker_session, monkeypatch, use_loopback):
    class Recorder:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def record(self, numframes):
            sleep(0.01)
            return np.zeros((numframes, 2), dtype=np.float32)

    monkeypatch.setattr(
        loopback.sc, "get_microphone",
        lambda *_args, **_kwargs: SimpleNamespace(recorder=lambda **_options: Recorder()),
    )
    window, monitor, history, _ = worker_session(use_loopback=use_loopback)
    session_id = window._session.history_session_id
    recognition = monitor.pipeline.recognition_worker

    window.pause_resume_button.click()
    wait_until(lambda: window.runtime_state is RuntimeState.PAUSED)
    assert history.get_session(session_id).status == "paused"
    assert recognition.is_running

    window.pause_resume_button.click()
    wait_until(lambda: window.runtime_state is RuntimeState.LIVE)
    assert monitor.pipeline.recognition_worker is recognition
    samples = np.ones(512, dtype=np.float32)
    monitor.pipeline._handle_speech_segment(SpeechSegment(samples, 0, samples.size))
    window.stop_button.click()
    wait_until(lambda: window.runtime_state is RuntimeState.IDLE)
    [message] = history.get_messages(session_id)
    assert message.translated_text == "Bonjour"
    assert history.get_session(session_id).status == "completed"
    assert not recognition.is_running


def test_failed_device_close_keeps_capture_owned_until_retry(worker_session, monkeypatch):
    window, monitor, history, _ = worker_session()
    stream = monitor._stream
    original_close = stream.close
    attempts = []

    def close():
        attempts.append("close")
        if len(attempts) == 1:
            raise RuntimeError("Simulated device close failure")
        original_close()

    monkeypatch.setattr(stream, "close", close)
    window.stop_button.click()
    wait_until(lambda: window.runtime_state is RuntimeState.ERROR)
    assert window._session.capture.monitor is monitor
    assert monitor.is_running
    assert not monitor.pipeline.has_running_workers
    assert not window.start_stop_button.isEnabled()
    assert window.stop_button.text() == "Retry Stop"

    window.stop_button.click()
    wait_until(lambda: window._session.capture is None)
    assert attempts == ["close", "close"]
    assert not monitor.is_running
    assert history.list_sessions()[0].status == "incomplete"
    assert window.start_stop_button.isEnabled()


def test_unexpected_error_during_stop_saves_incomplete_history(worker_session, monkeypatch):
    window, monitor, history, _ = worker_session()
    monkeypatch.setattr(monitor.pipeline, "log_capture_summary", fail)
    window.stop_button.click()
    wait_until(lambda: window.runtime_state is RuntimeState.ERROR)
    assert "Simulated worker failure" in window.device_status.text()
    assert history.list_sessions()[0].status == "incomplete"
    assert not monitor.is_running
    assert not monitor.pipeline.has_running_workers


def test_caption_storage_failure_stops_admission_and_keeps_the_unsaved_text(
    worker_session, monkeypatch
):
    window, monitor, history, _ = worker_session()
    add_message = history.add_message

    def fail_write(**_kwargs):
        raise sqlite3.OperationalError("Simulated full disk")

    monkeypatch.setattr(history, "add_message", fail_write)
    samples = np.ones(512, dtype=np.float32)
    monitor.pipeline._handle_speech_segment(SpeechSegment(samples, 0, samples.size))

    wait_until(lambda: window.runtime_state is RuntimeState.ERROR)
    [saved_session] = history.list_sessions()
    assert saved_session.status == "incomplete"
    assert "Caption history failed" in window.device_status.text()
    [unsaved] = window.caption_chat.messages
    assert unsaved.original_text == "Hello"
    assert unsaved.findChild(QLabel, "captionSaveStatus").text() == "Unsaved"
    assert "Unsaved history changes" in window.history_save_status.text()
    assert not monitor.is_running

    window._refresh_conversations_by_user()
    [unsaved] = window.caption_chat.messages
    assert unsaved.findChild(QLabel, "captionSaveStatus") is not None
    window.retry_history_button.click()
    wait_until(lambda: window._session.history_retry is None)
    assert window._session.unsaved_captions(saved_session.id)

    monkeypatch.setattr(history, "add_message", add_message)
    window.retry_history_button.click()
    wait_until(lambda: window._session.history_retry is None
               and bool(window.caption_chat.messages)
               and window.caption_chat.messages[0].translated_text == "Bonjour")
    [bubble] = window.caption_chat.messages
    [stored] = history.get_messages(saved_session.id)
    assert bubble.findChild(QLabel, "captionSaveStatus") is None
    assert bubble.original_text == stored.original_text == "Hello"
    assert bubble.translated_text == stored.translated_text == "Bonjour"
    assert not window.history_save_status.text()


def test_close_with_locked_history_can_keep_open_and_retry(worker_session, tmp_path):
    database_path = tmp_path / "locked-history.sqlite3"
    window, _, history, _ = worker_session(history_path=database_path)
    session_id = window._session.history_session_id
    history._connection.execute("PRAGMA busy_timeout = 0")

    with closing(sqlite3.connect(database_path)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        window.close()
        wait_until(lambda: window.runtime_state is RuntimeState.IDLE)
        assert history.get_session(session_id).status == "live"
        assert "Unsaved history changes: 1" in window.history_save_status.text()
        dialog = window._unsaved_close_dialog
        assert dialog is not None
        assert not window._close_completed
        dialog.defaultButton().click()
        assert window._unsaved_close_dialog is None
        window.close()
        next(button for button in window._unsaved_close_dialog.buttons() if button.text() == "Retry").click()
        wait_until(lambda: window._session.history_retry is None)
        assert not window._close_completed
        writer.rollback()

    window.close()
    next(button for button in window._unsaved_close_dialog.buttons() if button.text() == "Retry").click()
    wait_until(lambda: window._close_completed)
    assert history.get_session(session_id).status == "completed"
    assert [event.event_type for event in history.get_events(session_id)] == ["start", "stop"]


def test_close_can_discard_unsaved_history_explicitly(worker_session, monkeypatch):
    window, _, history, _ = worker_session()

    def fail_finish(*args, **kwargs):
        raise sqlite3.OperationalError("Could not save final session status")

    monkeypatch.setattr(history, "finish_session", fail_finish)
    window.close()
    wait_until(lambda: window._unsaved_close_dialog is not None)
    assert not window._close_completed
    dialog = window._unsaved_close_dialog
    next(button for button in dialog.buttons() if button.text() == "Discard").click()
    wait_until(lambda: window._close_completed)


def test_audio_waits_for_required_models_and_history(worker_session):
    entered = Event()
    release = Event()

    def configure(monitor, _history):
        create_model = monitor.pipeline.recognition_worker._model_factory

        def delayed_model():
            entered.set()
            assert release.wait(timeout=5.0)
            return create_model()

        monitor.pipeline.recognition_worker._model_factory = delayed_model

    try:
        window, monitor, history, _ = worker_session(wait_for_live=False, configure=configure)
        assert entered.wait(timeout=1.0)
        assert window.runtime_state is RuntimeState.STARTING
        assert window.stop_button.text() == "Cancel"
        assert window.stop_button.isEnabled()
        assert monitor._stream is None
        assert history.list_sessions() == []

        release.set()
        wait_until(lambda: window.runtime_state is RuntimeState.LIVE)
        assert history.list_sessions()[0].status == "live"
        assert monitor.pipeline.recognition_worker.is_ready
        assert monitor.pipeline.voice_activity_worker.is_ready
        # FakeStream sent a frame during its start call, before history was committed.
        assert monitor.pipeline.audio_buffer.stats.queued_frames == 0
        assert monitor.pipeline.processing_worker.stats.input_frames == 0

        monitor._stream.callback(np.ones(512, dtype=np.float32), 512, None, None)
        wait_until(lambda: monitor.pipeline.processing_worker.stats.input_frames == 1)
    finally:
        release.set()


def test_missing_recognition_model_rolls_back_before_opening_device(worker_session):
    window, monitor, history, release = worker_session(
        WorkerStage.RECOGNITION, wait_for_live=False,
    )
    release.set()
    wait_until(lambda: window.runtime_state is RuntimeState.ERROR)
    assert history.list_sessions() == []
    assert not monitor.is_running
    assert not monitor.pipeline.voice_activity_worker.is_running
    assert not monitor.pipeline.translation_worker.is_running
    assert window.statusBar().currentMessage() == "Speech recognition failed"
    assert window.start_stop_button.isEnabled()


def test_cancel_during_model_load_allows_retry_after_cleanup(worker_session):
    entered = Event()
    release = Event()

    def configure(monitor, _history):
        create_model = monitor.pipeline.recognition_worker._model_factory

        def delayed_model():
            entered.set()
            assert release.wait(timeout=5.0)
            return create_model()

        monitor.pipeline.recognition_worker._model_factory = delayed_model

    try:
        window, monitor, history, _ = worker_session(wait_for_live=False, configure=configure)
        assert entered.wait(timeout=1.0)
        window.stop_button.click()
        wait_until(lambda: window.runtime_state is RuntimeState.STOPPING)
        assert not window.start_stop_button.isEnabled()
        assert monitor._stream is None
        assert history.list_sessions() == []

        release.set()
        wait_until(lambda: window.runtime_state is RuntimeState.IDLE)
        assert not monitor.pipeline.recognition_worker.is_running
        assert history.list_sessions() == []

        window.start_stop_button.click()
        wait_until(lambda: window.runtime_state is RuntimeState.LIVE)
        assert len(history.list_sessions()) == 1
    finally:
        release.set()


@pytest.mark.parametrize("failure_point", ["device", "worker", "history"])
def test_prepare_failure_releases_started_workers(worker_session, monkeypatch, failure_point):
    streams = []
    base_stream = microphone.sd.InputStream

    class TrackedStream(base_stream):
        def __init__(self, **options):
            if failure_point == "device":
                raise PermissionError("Microphone access denied")
            super().__init__(**options)
            streams.append(self)

    monkeypatch.setattr(microphone.sd, "InputStream", TrackedStream)

    def configure(monitor, history):
        if failure_point == "worker":
            monitor.pipeline.processing_worker.start = fail
        if failure_point == "history":
            def unavailable(**_options):
                raise sqlite3.OperationalError("history unavailable")

            monkeypatch.setattr(history, "create_session", unavailable)

    window, monitor, history, _ = worker_session(wait_for_live=False, configure=configure)
    wait_until(lambda: window.runtime_state is RuntimeState.ERROR)
    assert history.list_sessions() == []
    assert not monitor.is_running
    assert not monitor.pipeline.recognition_worker.is_running
    assert not monitor.pipeline.voice_activity_worker.is_running
    assert not monitor.pipeline.processing_worker.is_running
    assert not monitor.pipeline.translation_worker.is_running
    if failure_point == "history":
        assert len(streams) == 1
        assert streams[0].closed
    else:
        assert streams == []
    assert window.start_stop_button.isEnabled()


def test_close_during_device_start_waits_for_release(worker_session, monkeypatch):
    entered = Event()
    release = Event()
    streams = []
    start = microphone.sd.InputStream.start

    def blocked_start(stream):
        streams.append(stream)
        entered.set()
        assert release.wait(timeout=5.0)
        start(stream)

    monkeypatch.setattr(microphone.sd.InputStream, "start", blocked_start)
    try:
        window, monitor, history, _ = worker_session(wait_for_live=False)
        exits = []
        window.application_exit_requested.connect(lambda: exits.append(True))
        assert entered.wait(timeout=1.0)
        assert window.close() is False
        assert not exits
        assert history.list_sessions() == []

        release.set()
        wait_until(lambda: bool(exits))
        assert streams[0].closed
        assert not monitor.is_running
        assert history.list_sessions() == []
    finally:
        release.set()


def test_resume_waits_for_speech_detection_and_keeps_same_session(worker_session):
    entered = Event()
    release = Event()
    window, monitor, history, _ = worker_session()
    session_id = history.list_sessions()[0].id
    recognition_thread = monitor.pipeline.recognition_worker._thread
    window.pause_resume_button.click()
    wait_until(lambda: window.runtime_state is RuntimeState.PAUSED)

    def delayed_detector():
        entered.set()
        assert release.wait(timeout=5.0)
        return lambda _samples: None

    try:
        monitor.pipeline.voice_activity_worker._detector_factory = delayed_detector
        window.pause_resume_button.click()
        assert entered.wait(timeout=1.0)
        assert window.runtime_state is RuntimeState.RESUMING
        assert history.get_session(session_id).status == "paused"
        assert monitor._stream is None

        release.set()
        wait_until(lambda: window.runtime_state is RuntimeState.LIVE)
        assert history.get_session(session_id).status == "live"
        assert len(history.list_sessions()) == 1
        assert monitor.pipeline.recognition_worker._thread is recognition_thread
    finally:
        release.set()

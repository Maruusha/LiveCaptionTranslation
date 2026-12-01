"""Exercise capture preparation and worker failures through the live window."""

import sqlite3
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from app.audio import loopback, microphone
from app.audio.devices import AudioDevice
from app.core.state import RuntimeState, WorkerStage
from app.history.database import HistoryDatabase
from app.main import create_application
from app.speech.vad import SpeechSegment
from app.ui.main_window import MainWindow
from app.ui.overlay_settings import MemorySettings


def fail(*_args):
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

    def open_session(stage=None, *, use_loopback=False, wait_for_live=True, configure=None):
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

            monitor.recognition_worker._model_factory = create_model
            detector = fail if stage is WorkerStage.VAD else lambda _samples: None
            monitor.voice_activity_worker._detector_factory = lambda: detector
            monitor.translation_worker._model_factory = (
                fail if stage is WorkerStage.TRANSLATION
                else lambda *_args: SimpleNamespace(translate=lambda _text: "Bonjour")
            )
            if monitor.speaker_worker is not None:
                monitor.speaker_worker._model_factory = fail
            if configure is not None:
                configure(monitor, history)
            return monitor

        history = HistoryDatabase(":memory:")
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
    monitor._handle_speech_segment(SpeechSegment(recorded_audio, 0, 512))

    if stage is WorkerStage.CAPTURE:
        monkeypatch.setattr(monitor, "_accept_audio", fail)
    elif stage is WorkerStage.AUDIO_PROCESSING:
        monkeypatch.setattr(monitor.processing_worker, "_create_resampler", fail)
    monitor._stream.callback(recorded_audio, 512, None, None)

    wait_until(lambda: window.runtime_state is RuntimeState.ERROR)
    assert window._capture_stop is None
    assert window.start_stop_button.isEnabled()
    assert window.statusBar().currentMessage() == f"{stage.value} failed"
    assert "Simulated worker failure" in window.device_status.text()
    assert history.list_sessions()[0].status == "incomplete"
    assert not monitor.is_running
    if stage is not WorkerStage.CAPTURE:
        queued_frames = monitor.audio_buffer.stats.queued_frames
        monitor._accept_audio(recorded_audio, 16_000)
        assert monitor.audio_buffer.stats.queued_frames == queued_frames
    [caption] = history.get_messages(session_id)
    assert caption.original_text == "Hello"
    assert caption.translated_text == "Bonjour"


@pytest.mark.parametrize("stage", [WorkerStage.TRANSLATION, WorkerStage.SPEAKER])
def test_optional_worker_failure_preserves_captions(worker_session, stage):
    window, monitor, history, _release = worker_session(stage)
    session_id = history.list_sessions()[0].id
    samples = np.ones(16_000, dtype=np.float32)
    monitor._handle_speech_segment(SpeechSegment(samples, 0, samples.size))
    wait_until(lambda: bool(history.get_messages(session_id)))
    assert window.runtime_state is RuntimeState.LIVE
    assert window.device_status.text().startswith(f"{stage.value} failed")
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
        monkeypatch.setattr(monitor.processing_worker, "_create_resampler", fail_while_draining)
        monitor._stream.callback(np.ones(512, dtype=np.float32), 512, None, None)
        assert entered.wait(timeout=1.0)
        window.stop_button.click()
        release.set()
        assert window._capture_stop is not None
        window._capture_stop.thread.join(timeout=3.0)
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
    getattr(monitor, worker_name).stop()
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


def test_audio_waits_for_required_models_and_history(worker_session):
    entered = Event()
    release = Event()

    def configure(monitor, _history):
        create_model = monitor.recognition_worker._model_factory

        def delayed_model():
            entered.set()
            assert release.wait(timeout=5.0)
            return create_model()

        monitor.recognition_worker._model_factory = delayed_model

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
        assert monitor.recognition_worker.is_ready
        assert monitor.voice_activity_worker.is_ready
        # FakeStream sent a frame during its start call, before history was committed.
        assert monitor.audio_buffer.stats.queued_frames == 0
        assert monitor.processing_worker.stats.input_frames == 0

        monitor._stream.callback(np.ones(512, dtype=np.float32), 512, None, None)
        wait_until(lambda: monitor.processing_worker.stats.input_frames == 1)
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
    assert not monitor.voice_activity_worker.is_running
    assert not monitor.translation_worker.is_running
    assert window.statusBar().currentMessage() == "Speech recognition failed"
    assert window.start_stop_button.isEnabled()


def test_cancel_during_model_load_allows_retry_after_cleanup(worker_session):
    entered = Event()
    release = Event()

    def configure(monitor, _history):
        create_model = monitor.recognition_worker._model_factory

        def delayed_model():
            entered.set()
            assert release.wait(timeout=5.0)
            return create_model()

        monitor.recognition_worker._model_factory = delayed_model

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
        assert not monitor.recognition_worker.is_running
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
            monitor.processing_worker.start = fail
        if failure_point == "history":
            def unavailable(**_options):
                raise sqlite3.OperationalError("history unavailable")

            monkeypatch.setattr(history, "create_session", unavailable)

    window, monitor, history, _ = worker_session(wait_for_live=False, configure=configure)
    wait_until(lambda: window.runtime_state is RuntimeState.ERROR)
    assert history.list_sessions() == []
    assert not monitor.is_running
    assert not monitor.recognition_worker.is_running
    assert not monitor.voice_activity_worker.is_running
    assert not monitor.processing_worker.is_running
    assert not monitor.translation_worker.is_running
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
    recognition_thread = monitor.recognition_worker._thread
    window.pause_resume_button.click()
    wait_until(lambda: window.runtime_state is RuntimeState.PAUSED)

    def delayed_detector():
        entered.set()
        assert release.wait(timeout=5.0)
        return lambda _samples: None

    try:
        monitor.voice_activity_worker._detector_factory = delayed_detector
        window.pause_resume_button.click()
        assert entered.wait(timeout=1.0)
        assert window.runtime_state is RuntimeState.RESUMING
        assert history.get_session(session_id).status == "paused"
        assert monitor._stream is None

        release.set()
        wait_until(lambda: window.runtime_state is RuntimeState.LIVE)
        assert history.get_session(session_id).status == "live"
        assert len(history.list_sessions()) == 1
        assert monitor.recognition_worker._thread is recognition_thread
    finally:
        release.set()

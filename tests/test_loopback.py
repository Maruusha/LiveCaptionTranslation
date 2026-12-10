"""Tests for Windows computer-output discovery and loopback capture."""

from contextlib import contextmanager
from threading import Event, get_ident
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from app.audio import loopback
from app.audio.microphone import MicrophoneCaptureError
from app.core import session
from app.core.state import RuntimeState
from app.main import create_application
from app.ui.main_window import MainWindow
from app.ui.overlay_settings import MemorySettings


def test_output_devices_are_cleaned_deduplicated_and_default_first(
    monkeypatch,
) -> None:
    speakers = [
        SimpleNamespace(id="speaker-2", name="  Monitor\nAudio "),
        SimpleNamespace(id="speaker-1", name="Headphones"),
        SimpleNamespace(id="speaker-1", name="Headphones"),
    ]
    monkeypatch.setattr(loopback.sc, "all_speakers", lambda: speakers)
    monkeypatch.setattr(
        loopback.sc,
        "default_speaker",
        lambda: SimpleNamespace(id="speaker-1", name="Headphones"),
    )

    result = loopback.list_output_devices()

    assert [device.id for device in result] == ["speaker-1", "speaker-2"]
    assert result[0].display_name == "Headphones (Default)"
    assert result[1].name == "Monitor Audio"


def test_output_device_errors_are_explained(monkeypatch) -> None:
    monkeypatch.setattr(
        loopback.sc,
        "all_speakers",
        lambda: (_ for _ in ()).throw(RuntimeError("WASAPI unavailable")),
    )

    with pytest.raises(MicrophoneCaptureError, match="could not be read"):
        loopback.list_output_devices()


@pytest.mark.parametrize("has_endpoints", [False, True])
def test_output_discovery_can_list_devices_without_a_default(monkeypatch, has_endpoints):
    speaker = SimpleNamespace(id="only-speaker", name="Headphones")
    monkeypatch.setattr(loopback.sc, "all_speakers", lambda: [speaker] if has_endpoints else [])

    def missing_default():
        assert has_endpoints
        raise RuntimeError("Error 0x80070490")

    monkeypatch.setattr(loopback.sc, "default_speaker", missing_default)

    expected = [loopback.OutputAudioDevice("only-speaker", "Headphones")] if has_endpoints else []
    assert loopback.list_output_devices() == expected


def test_loopback_capture_downmixes_stereo_into_shared_pipeline(monkeypatch) -> None:
    com_events = []

    @contextmanager
    def capture_com():
        com_events.append(("initialize", get_ident()))
        yield
        com_events.append(("uninitialize", get_ident()))

    monkeypatch.setattr(loopback, "_capture_com", capture_com)

    class FakeRecorder:
        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            com_events.append(("recorder released", get_ident()))

        def record(self, numframes: int):
            sleep(0.005)
            left = np.full(numframes, 0.25, dtype=np.float32)
            right = np.full(numframes, 0.75, dtype=np.float32)
            return np.column_stack((left, right))

    class FakeMicrophone:
        def recorder(self, **options):
            assert options["channels"] == 2
            assert options["samplerate"] == 48_000
            return FakeRecorder()

    monkeypatch.setattr(
        loopback.sc,
        "get_microphone",
        lambda device_id, include_loopback: (
            FakeMicrophone()
            if device_id == "speaker-1" and include_loopback
            else None
        ),
    )
    levels: list[float] = []
    monitor = loopback.LoopbackCaptureMonitor(
        loopback.OutputAudioDevice("speaker-1", "Headphones", True),
        levels.append,
        lambda _warning: None,
    )

    monitor.start()
    deadline = monotonic() + 1.0
    while monotonic() < deadline and monitor.pipeline.processing_worker.stats.input_frames == 0:
        sleep(0.01)
    monitor.stop()

    assert levels
    assert monitor.pipeline.processing_worker.stats.input_frames > 0
    assert monitor.pipeline.performance_report is not None
    thread_id = com_events[0][1]
    assert thread_id != get_ident()
    assert com_events == [
        ("initialize", thread_id), ("recorder released", thread_id), ("uninitialize", thread_id)
    ]


@pytest.mark.parametrize("block_start", [True, False], ids=["startup", "read"])
def test_window_waits_for_loopback_release_before_retry(monkeypatch, block_start):
    entered_block = Event()
    release = Event()
    release_warning = Event()
    closed_recorders = []
    monitors = []

    def wait_until(predicate):
        deadline = monotonic() + 2.0
        while not predicate() and monotonic() < deadline:
            QApplication.processEvents()
            sleep(0.01)
        assert predicate()

    class FakeRecorder:
        def __init__(self):
            self.first_run = not closed_recorders
            self.read_calls = 0

        def __enter__(self):
            if self.first_run and block_start:
                entered_block.set()
                assert release.wait(timeout=5.0)
            return self

        def __exit__(self, *_args):
            closed_recorders.append(self)

        def record(self, numframes):
            self.read_calls += 1
            if self.first_run:
                entered_block.set()
                assert release.wait(timeout=5.0)
            else:
                sleep(0.005)
            return np.ones((numframes, 2), dtype=np.float32)

    def monitor_factory(device, level, warning, *_options):
        monitor = loopback.LoopbackCaptureMonitor(device, level, warning)
        monitors.append(monitor)
        return monitor

    monkeypatch.setattr(
        loopback.sc,
        "get_microphone",
        lambda *_args, **_kwargs: SimpleNamespace(
            recorder=lambda **_options: FakeRecorder()
        ),
    )
    monkeypatch.setattr(loopback, "LOOPBACK_START_TIMEOUT", 0.3)
    monkeypatch.setattr(loopback, "LOOPBACK_RELEASE_WARNING_AFTER", 0.01)
    monkeypatch.setattr(loopback.logger, "warning", lambda _message: release_warning.set())

    create_application(["loopback-test"])
    window = MainWindow(
        device_provider=lambda: [],
        output_device_provider=lambda: [loopback.OutputAudioDevice("speaker-1", "Headphones")],
        loopback_monitor_factory=monitor_factory,
        interface_settings=MemorySettings(),
    )
    window.computer_audio_source_button.click()
    try:
        window.start_stop_button.click()
        wait_until(entered_block.is_set)
        if not block_start:
            wait_until(lambda: window.runtime_state is RuntimeState.LIVE)
            window.stop_button.click()

        wait_until(release_warning.is_set)
        monitor = monitors[0]
        assert monitor.is_releasing_device
        assert window.runtime_state is RuntimeState.STOPPING
        assert not window.start_stop_button.isEnabled()
        assert window._session.capture.monitor is monitor
        pending_stop = window._session.stop_operation
        assert pending_stop is not None
        window._stop_session()
        window.toggle_microphone()
        assert window._session.stop_operation is pending_stop
        assert len(monitors) == 1
        assert not closed_recorders
        with pytest.raises(MicrophoneCaptureError, match="changing state"):
            monitor.start()

        window._show_finishing_dialog_if_needed(pending_stop)
        assert window._finishing_dialog is not None
        assert "Releasing the audio device" in window._finishing_dialog.detail.text()

        monkeypatch.setattr(session, "DEVICE_WAIT_NOTICE_SECONDS", 0.0)
        window._poll_microphone_stop()
        assert "Still waiting for Windows" in window._finishing_dialog.detail.text()
        assert not window.start_stop_button.isEnabled()

        release.set()
        pending_stop.thread.join(timeout=2.0)
        window._poll_microphone_stop()
        assert window._session.stop_operation is None
        assert not monitor.is_running
        assert len(closed_recorders) == 1
        assert closed_recorders[0].read_calls == (0 if block_start else 1)
        assert monitor.pipeline.processing_worker.stats.input_frames == 0
        history = window._history.list_sessions()
        if block_start:
            assert history == []
        else:
            assert history[0].status == "completed"
        assert window.start_stop_button.isEnabled()

        window.start_stop_button.click()
        assert len(monitors) == 2
        wait_until(lambda: window.runtime_state is RuntimeState.LIVE)
    finally:
        release.set()
        window.close()


def test_loopback_resume_uses_fresh_stop_signal(monkeypatch):
    class FakeRecorder:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def record(self, numframes):
            sleep(0.005)
            return np.zeros((numframes, 2), dtype=np.float32)

    monkeypatch.setattr(
        loopback.sc,
        "get_microphone",
        lambda *_args, **_kwargs: SimpleNamespace(
            recorder=lambda **_options: FakeRecorder()
        ),
    )
    monitor = loopback.LoopbackCaptureMonitor(
        loopback.OutputAudioDevice("speaker-1", "Headphones"),
        lambda _level: None,
        lambda _warning: None,
    )
    try:
        monitor.start()
        first_run = monitor._capture_run
        assert first_run is not None
        monitor.pause()
        assert not first_run.thread.is_alive()

        monitor.start()
        second_run = monitor._capture_run
        assert second_run is not None
        assert second_run.stop_requested is not first_run.stop_requested
        assert first_run.stop_requested.is_set()
        assert not second_run.stop_requested.is_set()
        assert monitor.is_running
    finally:
        monitor.stop()


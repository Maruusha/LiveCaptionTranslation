"""Exercise the session service without creating a Qt application."""

from contextlib import closing
from datetime import datetime, timezone
from queue import Queue

import pytest

from app.audio.devices import AudioDevice
from app.audio.pipeline import OriginalCaption
from app.core.session import (
    MAX_PENDING_HISTORY_WRITES, ActiveCapture, CaptionAdded, CaptionTranslated, SessionService,
)
from app.core.state import RuntimeState
from app.history.database import HistoryDatabase
from app.speech.recognition import RecognitionResult
from app.speech.vad import AudioGap
from app.translation.translator import TranslationResult


@pytest.mark.parametrize("fail_observers", [False, True])
def test_session_lifecycle_and_caption_updates_without_a_window(fail_observers) -> None:
    class CaptureMonitor:
        def start(self) -> None:
            calls.append("start")

        def pause(self) -> None:
            calls.append("pause")

        def stop(self) -> None:
            calls.append("stop")

    events = []
    calls = []
    preparations = Queue()

    def present(event):
        events.append(event)
        if fail_observers and isinstance(event, CaptionAdded):
            raise RuntimeError("Simulated display failure after accepting a caption")

    def wake_consumer():
        if fail_observers:
            raise RuntimeError("Simulated wake-up notification failure")

    with closing(HistoryDatabase(":memory:")) as history:
        service = SessionService(
            history,
            on_event=present,
            notify_start_finished=preparations.put,
            notify_worker_failure=lambda *_: None,
            notify_captions_ready=wake_consumer,
        )
        device = AudioDevice(1, "Test mic", "Test API", 1, 16_000)
        service.start(ActiveCapture(device, CaptureMonitor()), "en")
        service.finish_preparation(preparations.get(timeout=3))
        assert service.state is RuntimeState.LIVE
        session_id = service.history_session_id
        assert session_id is not None

        recognition = RecognitionResult(
            32_000, 48_000, "Hello", "en", 0.99, 0.2,
            live_chunk_key="32000:48000",
            capture_origin=datetime(2026, 12, 1, tzinfo=timezone.utc),
        )
        service.queue_caption(AudioGap(0, 32_000, recognition.capture_origin))
        service.queue_caption(OriginalCaption(recognition, None))
        service.drain_captions()
        [original] = [event for event in events if isinstance(event, CaptionAdded)]
        assert original.translation_state == "pending"

        service.toggle_pause()
        assert service.stop_operation is not None
        service.stop_operation.thread.join(timeout=3)
        service.poll_stop()
        assert service.state is RuntimeState.PAUSED
        assert history.get_session(session_id).status == "paused"

        service.queue_caption(TranslationResult(recognition, "Bonjour", "fr", 0.1))
        service.drain_captions()
        translated = events[-1]
        assert isinstance(translated, CaptionTranslated)
        assert translated.message_id == original.message_id

        service.toggle_pause()
        service.finish_preparation(preparations.get(timeout=3))
        assert service.state is RuntimeState.LIVE
        assert service.history_session_id == session_id
        service.request_stop()
        assert service.stop_operation is not None
        service.stop_operation.thread.join(timeout=3)
        service.poll_stop()
        assert service.state is RuntimeState.IDLE
        assert service.capture is None
        assert service.history_session_id is None
        assert history.get_session(session_id).status == "completed"
        [message] = history.get_messages(session_id)
        assert message.translated_text == "Bonjour"
        assert message.start_offset_seconds == 2.0
        assert message.end_offset_seconds == 3.0
        assert message.capture_started_at == "2026-12-01T00:00:02.000000+00:00"
        assert message.capture_ended_at == "2026-12-01T00:00:03.000000+00:00"
        [gap] = [event for event in history.get_events(session_id) if event.event_type == "audio_gap"]
        assert (gap.start_offset_seconds, gap.end_offset_seconds) == (0.0, 2.0)
        assert gap.ended_at == message.capture_started_at
        assert calls == ["start", "pause", "start", "stop"]


def test_read_only_history_retries_a_bounded_set_in_the_original_session():
    with closing(HistoryDatabase(":memory:")) as history:
        finished = Queue()
        service = SessionService(history, lambda *_: None, lambda *_: None, lambda *_: None, lambda: None)
        session_id, next_session = (
            history.create_session(
                title=title, audio_source="microphone", language_mode="automatic",
                preferred_source_language=None, target_language=None,
            )
            for title in ("Original session", "Next session")
        )
        service.history_session_id = session_id
        history._connection.execute("PRAGMA query_only = ON")
        for index in range(MAX_PENDING_HISTORY_WRITES + 1):
            recognition = RecognitionResult(
                index * 16_000, (index + 1) * 16_000, f"Caption {index}", "en", 0.9, 0.1,
                live_chunk_key=f"test:{index}",
            )
            service.queue_caption(OriginalCaption(recognition, None))
        assert service.pending_history_counts() == (MAX_PENDING_HISTORY_WRITES, 1)
        assert history.get_messages(session_id) == []

        history._connection.execute("PRAGMA query_only = OFF")
        service.history_session_id = next_session
        assert service.start_history_retry(finished.put)
        assert finished.get(timeout=3) == MAX_PENDING_HISTORY_WRITES
        service.finish_history_retry()
        assert service.pending_history_counts() == (0, 1)
        assert len(history.get_messages(session_id)) == MAX_PENDING_HISTORY_WRITES
        assert history.get_messages(next_session) == []

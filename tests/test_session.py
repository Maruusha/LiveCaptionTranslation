"""Exercise the session service without creating a Qt application."""

from contextlib import closing
from datetime import datetime, timezone
from queue import Queue
from types import SimpleNamespace

import pytest

from app.audio.devices import AudioDevice
from app.audio.pipeline import CaptionSpeakerUpdate, OriginalCaption
from app.core.session import (
    MAX_PENDING_HISTORY_WRITES, ActiveCapture, CaptionAdded, CaptionTranslated, SessionService,
)
from app.core.state import RuntimeState
from app.history.database import HistoryDatabase
from app.speech.recognition import RecognitionResult
from app.speakers.identification import SpeakerIdentification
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


def test_worker_callbacks_stay_with_their_capture_when_chunk_keys_repeat() -> None:
    class CaptureMonitor:
        def __init__(self):
            self.pipeline = SimpleNamespace(
                fatal_failure=None, has_running_workers=False, capture_wall_time=lambda: None,
            )
            self.is_running = False

        def start(self, **kwargs):
            self.is_running = True

        def enable_audio(self):
            pass

        def is_active(self):
            return self.is_running

        def pause(self):
            self.is_running = False

        def stop(self):
            self.is_running = False

    def caption(text, start=0, end=16_000):
        return RecognitionResult(start, end, text, "en", 0.99, 0.3, live_chunk_key=f"{start}:{end}")

    device = AudioDevice(1, "Test mic", "Test API", 1, 16_000)
    preparations = Queue()
    with closing(HistoryDatabase(":memory:")) as history:
        service = SessionService(history, lambda *_: None, preparations.put, lambda *_: None, lambda: None)
        old = CaptureMonitor()
        service.start(ActiveCapture(device, old), "en")
        service.finish_preparation(preparations.get(timeout=3))
        old_session = service.history_session_id
        old_caption = caption("Old caption")
        old.pipeline.original_caption_callback(OriginalCaption(old_caption, None))
        service.request_stop()
        service.stop_operation.thread.join(timeout=3)
        service.poll_stop()

        current = CaptureMonitor()
        service.start(ActiveCapture(device, current), "en")
        service.finish_preparation(preparations.get(timeout=3))
        current_session = service.history_session_id
        current_caption = caption("Current caption")
        current.pipeline.original_caption_callback(OriginalCaption(current_caption, None))

        old.pipeline.original_caption_callback(OriginalCaption(caption("Stale original", 16_000, 32_000), None))
        old.pipeline.caption_callback(TranslationResult(old_caption, "Stale translation", "fr", 0.1))
        old.pipeline.caption_speaker_callback(CaptionSpeakerUpdate(
            "0:16000", SpeakerIdentification(0, 16_000, "Stale speaker", None, None, 1.0, None),
        ))
        old.pipeline.audio_gap_callback(AudioGap(16_000, 32_000, None))

        [message] = history.get_messages(current_session)
        assert message.original_text == "Current caption"
        assert message.translated_text is None and message.speaker_label == "Microphone"
        assert len(history.get_messages(old_session)) == 1
        assert all(event.event_type != "audio_gap" for event in history.get_events(current_session))

        service.toggle_pause()
        service.stop_operation.thread.join(timeout=3)
        service.poll_stop()
        current.pipeline.caption_callback(TranslationResult(current_caption, "Traduction actuelle", "fr", 0.1))
        assert history.get_messages(current_session)[0].translated_text == "Traduction actuelle"
        service.request_stop()
        service.stop_operation.thread.join(timeout=3)
        service.poll_stop()


def test_history_retry_saves_independent_captions_and_keeps_failed_dependencies() -> None:
    def original(text):
        return RecognitionResult(0, 16_000, text, "en", 0.99, 0.3, live_chunk_key="0:16000")

    finished = Queue()
    with closing(HistoryDatabase(":memory:")) as history:
        service = SessionService(history, lambda *_: None, lambda *_: None, lambda *_: None, lambda: None)
        first, second = (
            history.create_session(title=title, audio_source="microphone", language_mode="en",
                                   preferred_source_language="en", target_language="fr")
            for title in ("First", "Second")
        )
        history._connection.execute("""
            CREATE TRIGGER reject_caption BEFORE INSERT ON messages
            WHEN NEW.original_text = 'Bad caption'
            BEGIN SELECT RAISE(ABORT, 'record constraint'); END
        """)
        service.history_session_id = first
        bad = original("Bad caption")
        service.queue_caption(OriginalCaption(bad, None))
        service.queue_caption(TranslationResult(bad, "Première traduction", "fr", 0.1))
        history._connection.execute("PRAGMA query_only = ON")
        service.history_session_id = second
        good = original("Good caption")
        service.queue_caption(OriginalCaption(good, None))
        service.queue_caption(TranslationResult(good, "Seconde traduction", "fr", 0.1))

        def retry(expected):
            assert service.start_history_retry(finished.put)
            assert finished.get(timeout=3) == expected
            service.finish_history_retry()

        retry(0)
        assert service.pending_history_counts() == (4, 0)
        history._connection.execute("PRAGMA query_only = OFF")
        retry(2)
        assert service.pending_history_counts() == (2, 0)
        assert history.get_messages(first) == []
        [good_message] = history.get_messages(second)
        assert good_message.translated_text == "Seconde traduction"
        retry(0)
        assert [message.id for message in history.get_messages(second)] == [good_message.id]

        history._connection.execute("DROP TRIGGER reject_caption")
        retry(2)
        assert service.pending_history_counts() == (0, 0)
        [recovered] = history.get_messages(first)
        assert recovered.translated_text == "Première traduction"

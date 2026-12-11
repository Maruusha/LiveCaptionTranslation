"""Tests for level-only microphone capture."""

import numpy as np
from dataclasses import replace

from app.audio import microphone
from app.audio.pipeline import MAX_SPEAKER_MATCHES_WAITING, CaptionPipeline, calculate_input_level
from app.speakers.identification import SpeakerIdentification
from app.speech.recognition import RecognitionResult
from app.speech.vad import SpeechSegment


def test_level_calculation_covers_silence_and_full_scale() -> None:
    assert calculate_input_level(np.zeros((32, 1), dtype=np.float32)) == 0
    assert calculate_input_level(np.ones((32, 1), dtype=np.float32)) == 100


def test_live_caption_backlog_sheds_optional_work_until_capture_pauses() -> None:
    captions = []
    originals = []
    pipeline = CaptionPipeline(
        lambda _level: None, lambda _warning: None, caption_callback=captions.append, speaker_profiles=(),
    )
    pipeline.original_caption_callback = originals.append
    pipeline.begin_capture()
    for index in range(5):
        pipeline._handle_speech_segment(SpeechSegment(
            np.ones(512, dtype=np.float32), index * 512, (index + 1) * 512,
        ))
    assert pipeline.recognition_stats.queued_segments == 5
    assert pipeline.speaker_work_shed == 2
    assert pipeline.speaker_identification_stats.queued_segments == 3

    pipeline._handle_recognition_result(RecognitionResult(0, 512, "Hello", "en", 1.0, 0.1))
    assert originals[0].recognition.text == "Hello"
    assert captions[0].deferred
    assert pipeline.translation_stats.priority_deferred_captions == 1
    assert pipeline.translation_stats.queued_captions == 0

    pipeline.pause()
    pipeline._handle_recognition_result(RecognitionResult(512, 1024, "Goodbye", "en", 1.0, 0.1))
    assert pipeline.translation_stats.queued_captions == 1


def test_skipped_speaker_jobs_do_not_displace_a_real_late_result(monkeypatch):
    originals, updates = [], []
    pipeline = CaptionPipeline(
        lambda _: None, lambda _: None, caption_callback=lambda _: None, speaker_profiles=(),
    )
    pipeline.original_caption_callback = originals.append
    pipeline.caption_speaker_callback = updates.append
    pipeline.begin_capture()

    def recognize(segment, *, audio_ended_at):
        pipeline._handle_recognition_result(RecognitionResult(
            segment.start_sample, segment.end_sample, "Hello", "en", 1.0, 0.1,
        ))
        return True

    monkeypatch.setattr(pipeline.recognition_worker, "submit", recognize)
    samples = np.ones(512, dtype=np.float32)
    pipeline._handle_speech_segment(SpeechSegment(samples, 0, 512))
    monkeypatch.setattr(pipeline, "_caption_priority_active", lambda: True)
    for index in range(1, MAX_SPEAKER_MATCHES_WAITING + 1):
        pipeline._handle_speech_segment(SpeechSegment(samples, index * 512, (index + 1) * 512))

    assert len(originals) == MAX_SPEAKER_MATCHES_WAITING + 1
    assert pipeline.speaker_identification_stats.queued_segments == 1
    assert pipeline.speaker_work_shed == MAX_SPEAKER_MATCHES_WAITING
    speaker = SpeakerIdentification(0, 512, "Person A", 0, None, 1.0, None)
    pipeline._handle_speaker_result(speaker)
    assert [(update.chunk_key, update.speaker) for update in updates] == [("0:512", speaker)]
    assert not pipeline._awaiting_speaker


def test_monitor_passes_maximum_chunk_length_to_vad() -> None:
    monitor = microphone.MicrophoneLevelMonitor(
        12,
        lambda _level: None,
        lambda _warning: None,
        speech_event_callback=lambda _event: None,
        caption_callback=lambda _caption: None,
        max_segment_seconds=45.0,
        speech_threshold=0.35,
    )

    assert monitor.pipeline.voice_activity_worker is not None
    assert monitor.pipeline.voice_activity_worker.max_segment_seconds == 45.0
    assert monitor.pipeline.voice_activity_worker.speech_threshold == 0.35
    assert monitor.pipeline.recognition_worker is not None
    assert monitor.pipeline.recognition_worker.is_running is False


def test_monitor_starts_reports_level_and_stops(monkeypatch) -> None:
    levels: list[float] = []
    warnings: list[str] = []
    created_streams = []

    class FakeInputStream:
        def __init__(self, **settings) -> None:
            self.settings = settings
            self.samplerate = 48_000.0
            self.started = False
            self.stopped = False
            self.closed = False
            created_streams.append(self)

        def start(self) -> None:
            self.started = True

        def stop(self) -> None:
            self.stopped = True

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(microphone.sd, "InputStream", FakeInputStream)

    monitor = microphone.MicrophoneLevelMonitor(12, levels.append, warnings.append)
    monitor.start()

    stream = created_streams[0]
    assert stream.settings["device"] == 12
    assert stream.started
    assert monitor.is_running

    stream.settings["callback"](
        np.ones((32, 1), dtype=np.float32),
        32,
        None,
        "input overflow",
    )
    assert levels == [100.0]
    assert warnings == ["input overflow"]
    monitor.stop()
    assert stream.stopped
    assert stream.closed
    assert not monitor.is_running
    assert monitor.pipeline.audio_buffer.stats.queued_frames == 0
    assert monitor.pipeline.processing_worker.stats.input_frames == 1
    assert monitor.pipeline.processed_audio_buffer.stats.queued_seconds > 0


def test_monitor_falls_back_to_another_backend(monkeypatch) -> None:
    attempted_indices: list[int] = []

    class FakeInputStream:
        def __init__(self, **settings) -> None:
            self.settings = settings
            self.samplerate = 48_000.0

        def start(self) -> None:
            device_index = self.settings["device"]
            attempted_indices.append(device_index)
            if device_index == 12:
                raise RuntimeError("WASAPI alias unavailable")

        def stop(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(microphone.sd, "InputStream", FakeInputStream)

    monitor = microphone.MicrophoneLevelMonitor(
        (12, 17),
        lambda _level: None,
        lambda _warning: None,
    )
    monitor.start()

    assert attempted_indices == [12, 17]
    assert monitor.active_device_index == 17

    monitor.stop()


def test_monitor_pause_releases_capture_but_keeps_session_resumable(
    monkeypatch,
) -> None:
    created_streams = []

    class FakeInputStream:
        def __init__(self, **settings) -> None:
            self.settings = settings
            self.samplerate = 48_000.0
            self.stopped = False
            self.closed = False
            created_streams.append(self)

        def start(self) -> None:
            pass

        def stop(self) -> None:
            self.stopped = True

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(microphone.sd, "InputStream", FakeInputStream)
    monitor = microphone.MicrophoneLevelMonitor(
        12,
        lambda _level: None,
        lambda _warning: None,
    )

    monitor.start()
    monitor.pause()

    assert not monitor.is_running
    assert created_streams[0].stopped
    assert created_streams[0].closed
    assert monitor.pipeline.performance_report is not None

    monitor.start()
    assert monitor.is_running
    assert len(created_streams) == 2

    monitor.stop()
    assert created_streams[1].stopped
    assert created_streams[1].closed


def test_monitor_joins_recognition_and_speaker_results_by_timestamp() -> None:
    monitor = microphone.MicrophoneLevelMonitor(
        12,
        lambda _level: None,
        lambda _warning: None,
        speech_event_callback=lambda _event: None,
        caption_callback=lambda _caption: None,
        speaker_profiles=(),
    )
    submitted = []
    monitor.pipeline.translation_worker = type(
        "TranslationSink",
        (),
        {"submit": lambda self, recognition, speaker: submitted.append(
            (recognition, speaker)
        )},
    )()
    recognition = RecognitionResult(
        0,
        16_000,
        "Hello",
        "en",
        0.99,
        0.2,
    )
    speaker = SpeakerIdentification(
        0,
        16_000,
        "Person A",
        0,
        None,
        1.0,
        np.array([1.0, 0.0], dtype=np.float32),
    )

    monitor.pipeline._handle_recognition_result(recognition)
    assert submitted == []
    monitor.pipeline._handle_speaker_result(speaker)

    assert submitted == [(recognition, speaker)]

    submitted.clear()
    later_recognition = replace(recognition, start_sample=32_000, end_sample=48_000)
    later_speaker = replace(speaker, start_sample=32_000, end_sample=48_000)
    monitor.pipeline._handle_recognition_result(recognition)
    monitor.pipeline._handle_recognition_result(later_recognition)
    monitor.pipeline._handle_speaker_result(later_speaker)
    assert submitted == []
    monitor.pipeline._handle_speaker_result(speaker)
    assert submitted == [(recognition, speaker), (later_recognition, later_speaker)]

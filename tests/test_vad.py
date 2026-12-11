from threading import Event

import numpy as np
import pytest

from app.core.queues import AudioPosition, BoundedAudioFrameQueue
from app.speech.vad import SpeechEvent, SpeechSegment, VoiceActivityError, VoiceActivityWorker


def test_processed_queue_drop_separates_speech_and_resets_detector() -> None:
    source = BoundedAudioFrameQueue(max_frames=1)
    entered_detector = Event()
    release_detector = Event()
    gaps = []
    segments = []

    class Detector:
        resets = 0

        def __call__(self, _samples):
            entered_detector.set()
            assert release_detector.wait(timeout=3)
            return {"start": 0}

        def reset_states(self):
            self.resets += 1

    detector = Detector()
    worker = VoiceActivityWorker(
        source, lambda _event: None, lambda _warning: None,
        segment_callback=segments.append, detector_factory=lambda: detector,
        min_segment_seconds=0.0, gap_callback=gaps.append,
    )
    samples = np.ones(512, dtype=np.float32)
    source.put(samples, sample_rate=16_000)
    worker.start()
    try:
        assert entered_detector.wait(timeout=3)
        source.put(samples * 2, sample_rate=16_000)
        assert source.put(samples * 3, sample_rate=16_000) == 1
    finally:
        release_detector.set()
        worker.stop()

    assert detector.resets == 1
    assert [(gap.start_sample, gap.end_sample) for gap in gaps] == [(512, 1_024)]
    assert [(segment.start_sample, segment.end_sample) for segment in segments] == [
        (0, 512), (1_024, 1_536)
    ]
    assert np.all(segments[0].samples == 1)
    assert np.all(segments[1].samples == 3)


def test_vad_counts_a_dropped_tail_after_resume_without_counting_the_pause() -> None:
    source = BoundedAudioFrameQueue(max_seconds=0.1)
    segments = []
    gaps = []
    worker = VoiceActivityWorker(
        source, lambda _event: None, lambda _warning: None,
        segment_callback=segments.append,
        detector_factory=lambda: lambda _samples: {"start": 0},
        min_segment_seconds=0.0, gap_callback=gaps.append,
    )
    source.put(np.ones(512, dtype=np.float32), sample_rate=16_000)
    worker.start()
    worker.stop()

    # Resume at 5 seconds and lose the only block of the new capture run.
    assert source.put(
        np.ones(3_200, dtype=np.float32),
        sample_rate=16_000,
        position=AudioPosition(5.0, run_start_seconds=5.0),
    ) == 1
    worker.start()
    worker.stop()

    assert len(segments) == 1
    assert [(gap.start_sample, gap.end_sample) for gap in gaps] == [(80_000, 83_200)]


def test_vad_worker_emits_speech_boundaries() -> None:
    source = BoundedAudioFrameQueue(max_seconds=2.0)
    source.put(np.ones(1_536, dtype=np.float32), sample_rate=16_000)
    events: list[SpeechEvent] = []
    warnings: list[str] = []
    results = iter(({"start": 412}, None, {"end": 1_124}))

    worker = VoiceActivityWorker(
        source_queue=source,
        event_callback=events.append,
        warning_callback=warnings.append,
        detector_factory=lambda: lambda _samples: next(results),
    )
    worker.start()
    worker.stop()

    assert [event.kind for event in events] == ["speech_start", "speech_end"]
    assert [event.sample_index for event in events] == [412, 1_124]
    assert events[0].audio_seconds == 412 / 16_000
    assert worker.stats.processed_windows == 3
    assert worker.stats.processed_audio_seconds == 1_536 / 16_000
    assert worker.stats.speech_starts == 1
    assert worker.stats.speech_ends == 1
    assert worker.stats.average_inference_milliseconds >= 0.0
    assert warnings == []


def test_vad_worker_keeps_selected_speech_threshold() -> None:
    source = BoundedAudioFrameQueue(max_seconds=1.0)
    source.put(np.zeros(512, dtype=np.float32), sample_rate=16_000)
    worker = VoiceActivityWorker(
        source_queue=source,
        event_callback=lambda _event: None,
        warning_callback=lambda _warning: None,
        detector_factory=lambda: lambda _samples: None,
        speech_threshold=0.3,
    )

    worker.start()
    worker.stop()

    assert worker.speech_threshold == 0.3


def test_vad_worker_closes_active_speech_when_capture_stops() -> None:
    source = BoundedAudioFrameQueue()
    source.put(np.ones(512, dtype=np.float32), sample_rate=16_000)
    events: list[SpeechEvent] = []

    worker = VoiceActivityWorker(
        source_queue=source,
        event_callback=events.append,
        warning_callback=lambda _warning: None,
        detector_factory=lambda: lambda _samples: {"start": 0},
    )
    worker.start()
    worker.stop()

    assert [event.kind for event in events] == ["speech_start", "speech_end"]
    assert events[-1].sample_index == 512
    assert worker.stats.speech_starts == 1
    assert worker.stats.speech_ends == 1


def test_vad_worker_keeps_timestamps_continuous_after_restart() -> None:
    source = BoundedAudioFrameQueue(max_seconds=2.0)
    events: list[SpeechEvent] = []
    detector_runs = iter(
        (
            iter(({"start": 0},)),
            iter(({"start": 0}, {"end": 800})),
        )
    )

    def detector_factory():
        results = next(detector_runs)
        return lambda _samples: next(results)

    worker = VoiceActivityWorker(
        source_queue=source,
        event_callback=events.append,
        warning_callback=lambda _warning: None,
        detector_factory=detector_factory,
        min_segment_seconds=0.0,
    )
    source.put(np.ones(512, dtype=np.float32), sample_rate=16_000)
    worker.start()
    worker.stop()

    source.put(np.ones(1_024, dtype=np.float32), sample_rate=16_000)
    worker.start()
    worker.stop()

    assert [event.sample_index for event in events] == [0, 512, 512, 1_312]
    assert worker.stats.processed_windows == 3


def test_vad_worker_builds_a_read_only_completed_speech_segment() -> None:
    source = BoundedAudioFrameQueue(max_seconds=2.0)
    source.put(np.arange(1_024, dtype=np.float32), sample_rate=16_000)
    segments: list[SpeechSegment] = []
    results = iter(({"start": 100}, {"end": 900}))

    worker = VoiceActivityWorker(
        source_queue=source,
        event_callback=lambda _event: None,
        warning_callback=lambda _warning: None,
        segment_callback=segments.append,
        detector_factory=lambda: lambda _samples: next(results),
        min_segment_seconds=0.0,
    )
    worker.start()
    worker.stop()

    assert len(segments) == 1
    assert segments[0].start_sample == 100
    assert segments[0].end_sample == 900
    assert segments[0].samples.size == 800
    assert segments[0].samples[0] == 100
    assert not segments[0].samples.flags.writeable
    assert worker.stats.completed_segments == 1


def test_vad_worker_splits_a_long_speech_segment_at_the_memory_limit() -> None:
    source = BoundedAudioFrameQueue(max_seconds=2.0)
    source.put(np.ones(1_536, dtype=np.float32), sample_rate=16_000)
    segments: list[SpeechSegment] = []
    results = iter(({"start": 0}, None, None))

    worker = VoiceActivityWorker(
        source_queue=source,
        event_callback=lambda _event: None,
        warning_callback=lambda _warning: None,
        segment_callback=segments.append,
        detector_factory=lambda: lambda _samples: next(results),
        max_segment_seconds=1_024 / 16_000,
        min_segment_seconds=800 / 16_000,
    )
    worker.start()
    worker.stop()

    assert [segment.samples.size for segment in segments] == [1_024, 512]
    assert segments[0].forced_split
    assert not segments[1].forced_split
    assert worker.stats.completed_segments == 2


def test_vad_worker_filters_a_very_short_non_speech_segment() -> None:
    source = BoundedAudioFrameQueue(max_seconds=2.0)
    source.put(np.ones(1_024, dtype=np.float32), sample_rate=16_000)
    segments: list[SpeechSegment] = []
    results = iter(({"start": 100}, {"end": 2_000}))

    worker = VoiceActivityWorker(
        source_queue=source,
        event_callback=lambda _event: None,
        warning_callback=lambda _warning: None,
        segment_callback=segments.append,
        detector_factory=lambda: lambda _samples: next(results),
    )
    worker.start()
    worker.stop()

    assert segments == []
    assert worker.stats.completed_segments == 0
    assert worker.stats.filtered_short_segments == 1


@pytest.mark.parametrize("detected_end", [True, False])
def test_chunk_cap_applies_to_the_last_window_and_partial_tail(detected_end):
    source = BoundedAudioFrameQueue()
    audio = np.arange(1024 if detected_end else 850, dtype=np.float32)
    source.put(audio, sample_rate=16_000)
    segments = []
    events = iter(({"start": 0}, {"end": 850}))
    worker = VoiceActivityWorker(
        source, lambda _event: None, lambda _warning: None, segments.append,
        detector_factory=lambda: lambda _window: next(events),
        max_segment_seconds=700 / 16_000, min_segment_seconds=600 / 16_000,
    )
    worker.start()
    worker.stop()
    assert [(s.start_sample, s.end_sample, s.forced_split) for s in segments] == [
        (0, 700, True), (700, 850, False),
    ]
    assert all(not s.samples.flags.writeable for s in segments)
    assert worker.stats.filtered_short_segments == 0
    np.testing.assert_array_equal(np.concatenate([s.samples for s in segments]), audio[:850])


def test_vad_failure_is_reported_to_the_session_stopper() -> None:
    def fail_to_load():
        raise RuntimeError("Missing VAD model")

    warnings = []
    worker = VoiceActivityWorker(
        BoundedAudioFrameQueue(), lambda _event: None, warnings.append,
        detector_factory=fail_to_load,
    )
    worker.start()
    with pytest.raises(VoiceActivityError, match="failed"):
        worker.stop()
    assert len(warnings) == 1


def test_partial_silent_window_keeps_its_time_when_resuming() -> None:
    source = BoundedAudioFrameQueue()
    events = []
    worker = VoiceActivityWorker(
        source, events.append, lambda _warning: None,
        detector_factory=lambda: lambda _samples: {"start": 0},
    )
    source.put(np.zeros(100, dtype=np.float32), sample_rate=16_000)
    worker.start()
    worker.stop()
    source.put(np.ones(512, dtype=np.float32), sample_rate=16_000)
    worker.start()
    worker.stop()
    assert [event.sample_index for event in events] == [100, 612]

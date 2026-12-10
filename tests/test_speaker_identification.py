from types import SimpleNamespace
from threading import Event

import numpy as np

from app.speakers.identification import (
    RememberedSpeakerProfile,
    SessionSpeakerProfile,
    SpeakerIdentificationWorker,
)
from app.speech.vad import SpeechSegment


def segment(start: int, value: float = 1.0) -> SpeechSegment:
    samples = np.full(16_000, value, dtype=np.float32)
    samples.setflags(write=False)
    return SpeechSegment(samples, start, start + samples.size)


def test_model_load_failure_during_admission_reports_each_chunk_once(monkeypatch) -> None:
    admission_entered = Event()
    model_failing = Event()
    results = []
    failures = []

    def load_model():
        assert admission_entered.wait(timeout=3)
        model_failing.set()
        raise RuntimeError("Simulated model load failure")

    worker = SpeakerIdentificationWorker(
        results.append, lambda _warning: None,
        model_factory=load_model, failure_callback=failures.append,
    )
    enqueue = worker._queue.put_nowait

    def pause_admission(chunk):
        admission_entered.set()
        assert model_failing.wait(timeout=3)
        enqueue(chunk)

    monkeypatch.setattr(worker._queue, "put_nowait", pause_admission)
    worker.start()
    assert worker.submit(segment(0))
    worker.stop()
    assert not worker.submit(segment(16_000))

    assert [(item.start_sample, item.label) for item in results] == [
        (0, "Unknown"), (16_000, "Unknown")
    ]
    assert worker.stats.queued_segments == 0
    assert len(failures) == 1


def test_speaker_callback_error_does_not_deliver_a_second_outcome() -> None:
    attempts = []
    failures = []

    def receive(result):
        attempts.append((result.start_sample, result.label))
        if result.start_sample == 0:
            raise RuntimeError("Result receiver failed after accepting a speaker")

    worker = SpeakerIdentificationWorker(
        receive, lambda _warning: None,
        model_factory=lambda: SimpleNamespace(
            dimension=2,
            compute=lambda _samples: np.array([1.0, 0.0], dtype=np.float32),
        ),
        failure_callback=failures.append,
    )
    worker.start()
    assert worker.submit(segment(0))
    assert worker.submit(segment(16_000))
    worker.stop()

    assert attempts == [(0, "Person A"), (16_000, "Person A")]
    assert len(failures) == 1
    assert "delivery" in failures[0].description.lower()


def test_skip_speakers_finishes_only_the_active_segment() -> None:
    active = Event()
    release = Event()
    results = []
    warnings = []

    def compute(_samples):
        active.set()
        assert release.wait(timeout=3)
        return np.array([1.0, 0.0], dtype=np.float32)

    worker = SpeakerIdentificationWorker(
        results.append, warnings.append,
        model_factory=lambda: SimpleNamespace(dimension=2, compute=compute),
    )
    worker.start()
    try:
        assert worker.submit(segment(0))
        assert active.wait(timeout=3)
        assert worker.submit(segment(16_000))
        assert worker.cancel_pending() == 1
        assert worker.cancel_pending() == 0
        assert not worker.submit(segment(32_000))
    finally:
        release.set()
        worker.stop()

    assert sorted((item.start_sample, item.label) for item in results) == [
        (0, "Person A"), (16_000, "Unknown"), (32_000, "Unknown")
    ]
    assert worker.stats.unknown_segments == 2
    assert worker.stats.failed_segments == 0
    assert not warnings


def test_worker_reuses_session_label_and_finds_remembered_person() -> None:
    embeddings = iter(
        (
            np.array([1.0, 0.0], dtype=np.float32),
            np.array([0.99, 0.01], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
        )
    )
    model = SimpleNamespace(
        dimension=2,
        compute=lambda _samples: next(embeddings),
    )
    results = []
    worker = SpeakerIdentificationWorker(
        result_callback=results.append,
        warning_callback=lambda _warning: None,
        remembered_profiles=(
            RememberedSpeakerProfile(
                person_id=7,
                name="Alice",
                embeddings=(np.array([0.0, 1.0], dtype=np.float32),),
            ),
        ),
        model_factory=lambda: model,
    )

    worker.start()
    worker.submit(segment(0))
    worker.submit(segment(16_000))
    worker.submit(segment(32_000))
    worker.stop()

    assert [result.label for result in results] == [
        "Person A",
        "Person A",
        "Alice",
    ]
    assert results[0].session_speaker_index == results[1].session_speaker_index
    assert results[2].remembered_person_id == 7
    assert results[2].session_speaker_index == 1
    assert worker.stats.completed_segments == 3
    assert worker.stats.unknown_segments == 0
    assert worker.stats.failed_segments == 0
    assert worker.stats.processing_seconds >= 0.0


def test_corrupt_signatures_do_not_disable_healthy_profiles_or_reuse_saved_labels() -> None:
    healthy = np.array([1.0, 0.0], dtype=np.float32)
    corrupt = (
        np.array([0.0, 0.0]), np.array([np.nan, 1.0]), np.array([1.0]),
    )
    computed = iter((healthy, np.array([0.0, 1.0], dtype=np.float32)))
    results = []
    warnings = []
    worker = SpeakerIdentificationWorker(
        results.append, warnings.append,
        remembered_profiles=(
            RememberedSpeakerProfile(1, "Broken", corrupt),
            RememberedSpeakerProfile(2, "Healthy", corrupt + (healthy,)),
        ),
        session_profiles=(SessionSpeakerProfile(2, None, None, corrupt),),
        model_factory=lambda: SimpleNamespace(dimension=2, compute=lambda _: next(computed)),
    )
    worker.start()
    try:
        assert worker.submit(segment(0))
        assert worker.submit(segment(16_000))
    finally:
        worker.stop()

    assert [result.label for result in results] == ["Healthy", "Person E"]
    assert results[0].session_speaker_index == 3
    assert not warnings


def test_short_speech_stays_unknown_and_does_not_create_person() -> None:
    model = SimpleNamespace(
        dimension=2,
        compute=lambda _samples: np.array([1.0, 0.0], dtype=np.float32),
    )
    short = np.ones(4_000, dtype=np.float32)
    result = []
    worker = SpeakerIdentificationWorker(
        result.append,
        lambda _warning: None,
        model_factory=lambda: model,
    )

    worker.start()
    worker.submit(SpeechSegment(short, 0, short.size))
    worker.submit(segment(16_000))
    worker.stop()

    assert result[0].label == "Unknown"
    assert result[1].label == "Person A"
    assert worker.stats.completed_segments == 1
    assert worker.stats.unknown_segments == 1


def test_worker_restores_session_labels_after_pause() -> None:
    embeddings = iter(
        (
            np.array([1.0, 0.01], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
        )
    )
    model = SimpleNamespace(
        dimension=2,
        compute=lambda _samples: next(embeddings),
    )
    results = []
    worker = SpeakerIdentificationWorker(
        results.append,
        lambda _warning: None,
        session_profiles=(
            SessionSpeakerProfile(
                speaker_index=3,
                remembered_person_id=9,
                display_name="Alice",
                embeddings=(np.array([1.0, 0.0], dtype=np.float32),),
            ),
        ),
        model_factory=lambda: model,
    )

    worker.start()
    worker.submit(segment(0))
    worker.submit(segment(16_000))
    worker.stop()

    assert results[0].label == "Alice"
    assert results[0].session_speaker_index == 3
    assert results[1].label == "Person E"
    assert results[1].session_speaker_index == 4


def test_profile_changes_while_paused_remove_cached_remembered_identity() -> None:
    first_result = Event()
    results = []
    embedding = np.array([1.0, 0.0], dtype=np.float32)

    def receive(result):
        results.append(result)
        first_result.set()

    worker = SpeakerIdentificationWorker(
        receive, lambda _warning: None,
        remembered_profiles=(RememberedSpeakerProfile(7, "Alice", (embedding,)),),
        model_factory=lambda: SimpleNamespace(dimension=2, compute=lambda _audio: embedding),
    )
    worker.start()
    try:
        worker.submit(segment(0))
        assert first_result.wait(timeout=1.0)
        worker.refresh_profiles((), (SessionSpeakerProfile(0, None, None, (embedding,)),))
        worker.submit(segment(16_000))
    finally:
        worker.stop()
    assert [result.label for result in results] == ["Alice", "Person A"]
    assert results[1].remembered_person_id is None

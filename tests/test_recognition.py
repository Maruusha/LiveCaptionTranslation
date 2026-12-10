from types import SimpleNamespace
from threading import Event, Thread
import numpy as np

from app.speech import recognition
from app.speech.recognition import RecognitionResult, RecognitionWorker
from app.speech.vad import SpeechSegment


def speech_segment(start: int = 0, size: int = 1_600) -> SpeechSegment:
    samples = np.ones(size, dtype=np.float32)
    samples.setflags(write=False)
    return SpeechSegment(samples, start, start + size)


def test_recognition_worker_transcribes_a_completed_chunk() -> None:
    results: list[RecognitionResult] = []
    warnings: list[str] = []

    class FakeModel:
        def transcribe(self, audio, **options):
            assert audio.size == 1_600
            assert options["beam_size"] == 1
            assert options["language"] is None
            return iter(
                [SimpleNamespace(text=" Bonjour "), SimpleNamespace(text="le monde")]
            ), SimpleNamespace(language="fr", language_probability=0.98)

    worker = RecognitionWorker(
        result_callback=results.append,
        warning_callback=warnings.append,
        model_factory=FakeModel,
    )
    worker.start()
    worker.submit(speech_segment())
    worker.stop()

    assert len(results) == 1
    assert results[0].text == "Bonjour le monde"
    assert results[0].language == "fr"
    assert results[0].language_probability == 0.98
    assert results[0].error is None
    assert worker.stats.completed_segments == 1
    assert warnings == []


def test_recognition_uses_configured_thread_count_when_loading_model(monkeypatch) -> None:
    thread_counts = []

    def create_model(cpu_threads):
        thread_counts.append(cpu_threads)
        return SimpleNamespace(transcribe=lambda *_args, **_kwargs: (
            [SimpleNamespace(text="Hello")], SimpleNamespace(language="en"),
        ))

    monkeypatch.setattr(recognition, "create_faster_whisper_model", create_model)
    worker = RecognitionWorker(lambda *_: None, lambda *_: None)
    worker.set_cpu_threads(2)
    assert worker.submit(speech_segment())
    worker.start()
    worker.stop()
    assert thread_counts == [2]


def test_automatic_language_checks_again_after_locking_and_can_switch() -> None:
    requested_languages = []
    results = []

    def transcribe(audio, *, language, **_options):
        index = int(audio[0])
        requested_languages.append(language)
        detected = language or ("fr" if index < 14 else "en")
        probability = 0.85 if index == 4 else 0.96
        return [SimpleNamespace(text="Caption", avg_logprob=-0.3)], SimpleNamespace(
            language=detected, language_probability=probability,
        )

    worker = RecognitionWorker(
        results.append, lambda _: None, max_queued_segments=20,
        model_factory=lambda: SimpleNamespace(transcribe=transcribe),
    )
    for index in range(20):
        assert worker.submit(SpeechSegment(
            np.full(1_600, index, dtype=np.float32), index * 1_600, (index + 1) * 1_600,
        ))
    worker.start()
    worker.stop()

    assert requested_languages == [None] * 10 + ["fr"] * 4 + [None] * 5 + ["en"]
    assert [result.language for result in results] == ["fr"] * 14 + ["en"] * 6
    assert results[10].language_probability is None
    assert results[14].language_probability == 0.96
    assert worker.stats.completed_segments == 20


def test_automatic_language_retries_third_weak_caption_and_ignores_silence() -> None:
    calls = []
    results = []

    def transcribe(audio, *, language, **_options):
        index = int(audio[0])
        calls.append((index, language))
        parts = [] if index == 6 else [SimpleNamespace(
            text="Weak" if language else "Detected", avg_logprob=-1.3 if language else -0.3,
        )]
        detected = language or ("fr" if index < 5 else "en")
        return iter(parts), SimpleNamespace(language=detected, language_probability=0.98)

    worker = RecognitionWorker(
        results.append, lambda _: None, max_queued_segments=10,
        model_factory=lambda: SimpleNamespace(transcribe=transcribe),
    )
    for index in range(10):
        assert worker.submit(SpeechSegment(
            np.full(1_600, index, dtype=np.float32), index * 1_600, (index + 1) * 1_600,
        ))
    worker.start()
    worker.stop()

    assert calls == [(index, None) for index in range(5)] + [
        (5, "fr"), (6, "fr"), (7, "fr"), (8, "fr"), (8, None), (9, None),
    ]
    assert results[6].text == ""
    assert results[8].text == "Detected"
    assert results[8].language == "en"
    assert results[8].language_probability == 0.98
    assert len(results) == worker.stats.completed_segments == 10
    assert worker.stats.failed_segments == 0


def test_recognition_queue_reports_visible_overload() -> None:
    results: list[RecognitionResult] = []
    warnings: list[str] = []
    worker = RecognitionWorker(
        result_callback=results.append,
        warning_callback=warnings.append,
        model_factory=lambda: None,
        max_queued_segments=1,
    )

    assert worker.submit(speech_segment())
    assert not worker.submit(speech_segment(start=2_000))

    # The overload result waits behind the older caption to preserve time order.
    assert results == []
    assert worker.cancel_pending() == 1
    assert results[1].skipped
    assert results[1].text == "[caption skipped: processing too slow]"
    assert "behind" in warnings[0]


def test_stalled_recognition_coalesces_many_rejected_chunks() -> None:
    entered = Event()
    release = Event()
    results = []
    warnings = []

    def transcribe(*_args, **_kwargs):
        entered.set()
        assert release.wait(timeout=3)
        return [SimpleNamespace(text="Hello")], SimpleNamespace(language="en")

    worker = RecognitionWorker(
        results.append, warnings.append,
        model_factory=lambda: SimpleNamespace(transcribe=transcribe),
    )
    worker.start()
    try:
        assert worker.submit(speech_segment())
        assert entered.wait(timeout=3)
        for index in range(1, 100):
            worker.submit(speech_segment(start=index * 1_600))
        assert worker.stats.queued_segments == 8
        assert len(worker._pending_results) == 1
        assert len(warnings) == 1
    finally:
        release.set()
        worker.stop()

    assert len(results) == 10
    assert sum(result.chunk_count for result in results) == 100
    assert results[-1].chunk_count == 91
    assert (results[-1].start_sample, results[-1].end_sample) == (9 * 1_600, 100 * 1_600)
    assert all(not result.skipped for result in results[:-1])


def test_aged_queue_runs_newest_then_remaining_live_then_deferred(monkeypatch) -> None:
    now = [0.0]
    monkeypatch.setattr(recognition, "monotonic", lambda: now[0])
    entered, finish_first, latest_entered, finish_latest = Event(), Event(), Event(), Event()
    results = []

    def transcribe(audio, **_options):
        if audio[0] == 0:
            entered.set()
            assert finish_first.wait(3)
        if audio[0] == 4:
            latest_entered.set()
            assert finish_latest.wait(3)
        return [SimpleNamespace(text=str(int(audio[0])))], SimpleNamespace(language="en")

    def submit(index):
        return worker.submit(SpeechSegment(
            np.full(1_600, index, dtype=np.float32), index * 1_600, (index + 1) * 1_600
        ))

    worker = RecognitionWorker(
        results.append, lambda _: None,
        model_factory=lambda: SimpleNamespace(transcribe=transcribe),
    )
    worker.start()
    try:
        assert submit(0)
        assert entered.wait(3)
        assert submit(1)
        now[0] = 45
        assert submit(2)
        now[0] = 60
        assert submit(3)
        assert submit(4)
        assert worker.stats.deferred_segments == 3
        assert worker.stats.deferred_audio_seconds == 0.3
        assert worker.stats.deferred_ranges == ((0.1, 0.2), (0.2, 0.3), (0.3, 0.4))
        finish_first.set()
        assert latest_entered.wait(3)
        assert submit(5)
    finally:
        finish_first.set()
        finish_latest.set()
        worker.stop()

    assert [result.text for result in results] == ["0", "4", "5", "1", "2", "3"]
    assert {result.start_sample for result in results} == {i * 1600 for i in range(6)}
    assert worker.stats.deferred_segments == worker.stats.failed_segments == 0


def test_catch_up_bounds_deferred_audio_and_skip_cancels_both_queues(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(recognition, "monotonic", lambda: now[0])
    monkeypatch.setattr(recognition, "MAX_DEFERRED_BYTES", 6_400)
    results = []
    worker = RecognitionWorker(results.append, lambda _: None)
    assert worker.submit(speech_segment())
    now[0] = 60
    for index in range(1, 100):
        assert worker.submit(speech_segment(index * 1_600))
    assert worker.stats.deferred_segments == 1
    assert worker.stats.queued_segments == 2
    assert len(worker._pending_results) == 2
    assert worker.cancel_pending() == 2
    assert sum(result.chunk_count for result in results) == 100
    assert all(result.skipped for result in results)
    assert worker.stats.queued_segments == 0


def test_slow_recognition_callback_keeps_admission_available() -> None:
    entered, release, submitted = Event(), Event(), Event()
    delivered = []

    def receive(result):
        if result.start_sample == 0:
            entered.set()
            assert release.wait(3)
        delivered.append(result.start_sample)

    worker = RecognitionWorker(
        receive, lambda _: None,
        model_factory=lambda: SimpleNamespace(
            transcribe=lambda *_args, **_kwargs: (
                [SimpleNamespace(text="Hello")], SimpleNamespace(language="en")
            )
        ),
    )
    worker.start()
    thread = Thread(target=lambda: (worker.submit(speech_segment(1_600)), submitted.set()))
    try:
        assert worker.submit(speech_segment())
        assert entered.wait(3)
        thread.start()
        assert submitted.wait(1)
    finally:
        release.set()
        worker.stop()
    thread.join(3)
    assert delivered == [0, 1_600]


def test_pending_recognition_can_be_cancelled_during_shutdown() -> None:
    results: list[RecognitionResult] = []
    worker = RecognitionWorker(
        result_callback=results.append,
        warning_callback=lambda _warning: None,
        model_factory=lambda: None,
        max_queued_segments=2,
    )
    worker.submit(speech_segment())
    worker.submit(speech_segment(start=2_000))

    assert worker.cancel_pending() == 2
    assert worker.stats.queued_segments == 0
    assert worker.stats.failed_segments == 2
    assert all(result.skipped for result in results)
    assert all("processing cancelled" in result.text for result in results)
    assert not worker.submit(speech_segment(start=4_000))
    assert worker.stats.queued_segments == 0
    assert results[-1].skipped


def test_recognition_worker_uses_a_manual_language() -> None:
    results: list[RecognitionResult] = []

    class FakeModel:
        def transcribe(self, _audio, **options):
            assert options["language"] == "fr"
            return iter([SimpleNamespace(text=" Bonjour")]), SimpleNamespace(
                language="en",
                language_probability=0.25,
            )

    worker = RecognitionWorker(
        result_callback=results.append,
        warning_callback=lambda _warning: None,
        model_factory=FakeModel,
        language="fr",
    )
    worker.start()
    worker.submit(speech_segment())
    worker.stop()

    assert results[0].language == "fr"


def test_model_load_failure_also_rejects_later_chunks_without_stranding_them() -> None:
    results = []

    def fail_to_load():
        raise RuntimeError("Missing local model")

    worker = RecognitionWorker(results.append, lambda _warning: None,
                               model_factory=fail_to_load)
    worker.submit(speech_segment())
    worker.start()
    worker.stop()
    assert not worker.submit(speech_segment(start=2_000))

    assert len(results) == 2
    assert all(result.error for result in results)
    assert worker.stats.queued_segments == 0
    assert worker.stats.failed_segments == 2


def test_one_failed_caption_does_not_report_recognition_worker_failure() -> None:
    results = []
    failures = []

    class Model:
        def transcribe(self, audio, **_options):
            if audio[0] == 0:
                raise RuntimeError("Could not transcribe this chunk")
            return [SimpleNamespace(text="Hello")], SimpleNamespace(language="en")

    worker = RecognitionWorker(
        results.append, lambda _warning: None, model_factory=Model,
        failure_callback=failures.append,
    )
    worker.submit(SpeechSegment(np.zeros(512, dtype=np.float32), 0, 512))
    worker.submit(SpeechSegment(np.ones(512, dtype=np.float32), 512, 1024))
    worker.start()
    worker.stop()

    assert results[0].error == "Could not transcribe this chunk"
    assert results[1].text == "Hello"
    assert failures == []


def test_result_callback_error_does_not_strand_later_captions() -> None:
    attempts = []
    failures = []

    def receive(result):
        attempts.append(result.start_sample)
        if result.start_sample == 0:
            raise RuntimeError("Result receiver failed after accepting a caption")

    model = SimpleNamespace(
        transcribe=lambda *_args, **_kwargs: (
            [SimpleNamespace(text="Hello")], SimpleNamespace(language="en"),
        ),
    )
    worker = RecognitionWorker(
        receive, lambda _warning: None, model_factory=lambda: model,
        failure_callback=failures.append,
    )
    assert worker.submit(speech_segment())
    assert worker.submit(speech_segment(start=2_000))
    worker.start()
    worker.stop()

    assert attempts == [0, 2_000]
    assert len(failures) == 1
    assert "delivery" in failures[0].description.lower()
    assert not failures[0].requires_stop



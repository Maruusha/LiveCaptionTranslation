from types import SimpleNamespace
from threading import Event
import numpy as np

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



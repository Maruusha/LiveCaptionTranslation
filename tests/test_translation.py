from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import pytest

from app.speech.recognition import RecognitionResult
from app.speakers.identification import SpeakerIdentification
from app.translation.translator import (
    MAX_COMBINED_RESULT_WAITING, CTranslate2TranslationModel, LocalTranslator,
    TranslationError, TranslationResult, TranslationWorker, translation_target,
)


def recognition(text: str, language: str | None) -> RecognitionResult:
    return RecognitionResult(
        start_sample=0,
        end_sample=16_000,
        text=text,
        language=language,
        language_probability=0.99,
        processing_seconds=0.2,
    )


@pytest.mark.parametrize(("language", "target"), [
    ("en", "fr"), ("FR", "en"), (" en-US ", "fr"), ("fr_CA", "en"),
    ("en-Latn-GB", "fr"), ("en-", None), ("fr!!", None), ("de-DE", None),
    ("eng", None), ("", None), (None, None),
])
def test_translation_routes_only_recognized_language_codes(language, target):
    assert translation_target(language) == target


def test_model_load_failure_is_cached_by_direction_until_a_new_retry():
    attempts = []

    def factory(source, target):
        attempts.append((source, target))
        if source == "en" and len(attempts) == 1:
            raise OSError("Tokenizer file is missing")
        return SimpleNamespace(translate=lambda text: f"{target}: {text}")

    translator = LocalTranslator(factory)
    with pytest.raises(OSError, match="Tokenizer"):
        translator.translate("First", "en", "fr")
    assert translator.translate("Bonjour", "fr", "en") == "en: Bonjour"
    with pytest.raises(TranslationError, match="Tokenizer"):
        translator.translate("Again", "en-US", "fr")
    assert attempts == [("en", "fr"), ("fr", "en")]
    assert LocalTranslator(factory).translate("Retry", "en", "fr") == "fr: Retry"


@pytest.mark.parametrize("tokens", [
    ["▁One", "▁two", "▁three", "▁four.", "▁Five", "▁six", "▁seven", "▁eight"],
    ["▁One", "▁two", "▁three", "▁four", "▁five", "▁six", "▁seven", "▁eight"],
    ["▁first", "a", "b", "c", "d", "e", "f", "g"],
])
def test_long_translation_preserves_order_and_detects_truncation(monkeypatch, tokens):
    monkeypatch.setattr("app.translation.translator.MAX_SOURCE_TOKENS", 5)
    requests = []
    model = CTranslate2TranslationModel.__new__(CTranslate2TranslationModel)
    model._source_tokenizer = SimpleNamespace(encode=lambda *_args, **_kwargs: tokens)
    model._target_tokenizer = SimpleNamespace(decode=lambda parts: "".join(parts))

    def translate(batch, **options):
        [source] = batch
        assert options["return_end_token"] and options["max_input_length"] == 0
        assert len(source) <= 6 and source[-1] == "</s>"
        requests.append(source[:-1])
        return [SimpleNamespace(hypotheses=[source])]

    model._translator = SimpleNamespace(translate_batch=translate)
    model.translate("fixture")
    assert sum(requests, []) == tokens
    assert len(requests[0]) == (4 if tokens[3].endswith(".") else 5)
    model._translator.translate_batch = (
        lambda *_args, **_options: [SimpleNamespace(hypotheses=[["partial"]])]
    )
    with pytest.raises(TranslationError, match="output limit"):
        model.translate("fixture")


@pytest.mark.parametrize("keyed", [False, True])
def test_translation_callback_error_leaves_later_captions_running(keyed) -> None:
    attempts = []
    failures = []

    def receive(result):
        attempts.append(result.recognition.text)
        if result.recognition.text == "First":
            raise RuntimeError("Result receiver failed")

    worker = TranslationWorker(
        receive, lambda _warning: None,
        model_factory=lambda *_: SimpleNamespace(translate=lambda text: f"FR {text}"),
        failure_callback=failures.append,
    )
    worker.start()
    for text in ("First", "Second"):
        caption = recognition(text, "en")
        if keyed:
            caption = replace(caption, live_chunk_key=text)
        assert worker.submit(caption)
    worker.stop()

    assert attempts == ["First", "Second"]
    assert len(failures) == 1
    assert "delivery" in failures[0].description.lower()


def test_translation_worker_translates_both_directions() -> None:
    results: list[TranslationResult] = []
    warnings: list[str] = []
    loaded_directions: list[tuple[str, str]] = []

    class FakeModel:
        def __init__(self, target_language: str) -> None:
            self.target_language = target_language

        def translate(self, text: str) -> str:
            translations = {
                ("fr", "Hello world"): "Bonjour le monde",
                ("en", "Bonjour le monde"): "Hello world",
            }
            return translations[(self.target_language, text)]

    def model_factory(source_language: str, target_language: str) -> FakeModel:
        loaded_directions.append((source_language, target_language))
        return FakeModel(target_language)

    worker = TranslationWorker(
        result_callback=results.append,
        warning_callback=warnings.append,
        model_factory=model_factory,
    )
    worker.start()
    worker.submit(recognition("Hello world", "en"))
    worker.submit(recognition("Bonjour le monde", "fr-FR"))
    worker.stop()

    assert loaded_directions == [("en", "fr"), ("fr", "en")]
    assert [result.translated_text for result in results] == [
        "Bonjour le monde",
        "Hello world",
    ]
    assert [result.target_language for result in results] == ["fr", "en"]
    assert worker.stats.completed_captions == 2
    assert worker.stats.failed_captions == 0
    assert warnings == []


def test_translation_worker_preserves_an_unsupported_language_caption() -> None:
    results: list[TranslationResult] = []
    loaded_directions: list[tuple[str, str]] = []

    def model_factory(source: str, target: str) -> None:
        loaded_directions.append((source, target))

    worker = TranslationWorker(
        result_callback=results.append,
        warning_callback=lambda _warning: None,
        model_factory=model_factory,
    )

    assert not worker.submit(recognition("Guten Tag", "de"))
    assert results[0].recognition.text == "Guten Tag"
    assert results[0].translated_text is None
    assert results[0].error is None
    assert results[0].skipped
    assert worker.stats.unsupported_captions == 1
    assert worker.stats.failed_captions == 0
    assert loaded_directions == []


def test_translation_queue_reports_overload_without_losing_original_text() -> None:
    results: list[TranslationResult] = []
    warnings: list[str] = []
    worker = TranslationWorker(
        result_callback=results.append,
        warning_callback=warnings.append,
        model_factory=lambda _source, _target: None,
        max_queued_captions=1,
    )

    assert worker.submit(recognition("First", "en"))
    assert not worker.submit(recognition("Second", "en"))

    assert results == []
    worker.cancel_pending()
    assert [result.recognition.text for result in results] == ["First", "Second"]
    assert results[1].skipped
    assert "behind" in warnings[0]


def test_legacy_translation_limits_ordered_results_during_a_stall() -> None:
    entered = Event()
    release = Event()
    results = []

    def translate(text):
        entered.set()
        assert release.wait(timeout=3)
        return f"FR {text}"

    worker = TranslationWorker(
        results.append, lambda _warning: None,
        model_factory=lambda *_: SimpleNamespace(translate=translate),
        max_queued_captions=1,
    )
    worker.start()
    try:
        assert worker.submit(recognition("0", "en"))
        assert entered.wait(timeout=3)
        for index in range(1, 100):
            worker.submit(recognition(str(index), "en"))
        assert len(worker._pending_results) <= MAX_COMBINED_RESULT_WAITING
    finally:
        release.set()
        worker.stop()
    assert sorted(int(result.recognition.text) for result in results) == list(range(100))


def test_pending_translation_can_be_cancelled_during_shutdown() -> None:
    results: list[TranslationResult] = []
    worker = TranslationWorker(
        result_callback=results.append,
        warning_callback=lambda _warning: None,
        model_factory=lambda _source, _target: None,
        max_queued_captions=2,
    )
    worker.submit(recognition("First", "en"))
    worker.submit(recognition("Second", "fr"))

    assert worker.cancel_pending() == 2
    assert worker.stats.queued_captions == 0
    assert worker.stats.failed_captions == 2
    assert all(result.skipped for result in results)
    assert all(result.recognition.text in {"First", "Second"} for result in results)


def test_translation_preserves_speaker_identification() -> None:
    results: list[TranslationResult] = []
    speaker = SpeakerIdentification(
        start_sample=0,
        end_sample=16_000,
        label="Alice",
        session_speaker_index=0,
        remembered_person_id=7,
        confidence=0.92,
        embedding=None,
    )

    worker = TranslationWorker(
        result_callback=results.append,
        warning_callback=lambda _warning: None,
        model_factory=lambda _source, _target: type(
            "Model",
            (),
            {"translate": lambda self, _text: "Bonjour"},
        )(),
    )
    worker.start()
    worker.submit(recognition("Hello", "en"), speaker)
    worker.stop()

    assert results[0].speaker is speaker


def test_unsupported_caption_cannot_overtake_an_active_translation() -> None:
    entered = Event()
    release = Event()
    results = []

    class SlowModel:
        def translate(self, _text):
            entered.set()
            assert release.wait(timeout=2.0)
            return "Bonjour"

    worker = TranslationWorker(results.append, lambda _warning: None,
                               model_factory=lambda _source, _target: SlowModel())
    worker.start()
    worker.submit(recognition("Hello", "en"))
    try:
        assert entered.wait(timeout=1.0)
        worker.submit(recognition("Guten Tag", "de"))
        assert results == []
    finally:
        release.set()
        worker.stop()
    assert [result.recognition.text for result in results] == ["Hello", "Guten Tag"]

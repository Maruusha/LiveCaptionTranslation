"""Bounded local French and English translation using CTranslate2."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty, Full, Queue
import re
from threading import Event, Lock, Thread
from time import perf_counter
from typing import Protocol

from app.core.state import WorkerFailure, WorkerStage, deliver_worker_result, notify_worker
from app.speech.recognition import RecognitionResult
from app.speakers.identification import SpeakerIdentification


MODEL_ROOT = Path(__file__).resolve().parents[2] / "models" / "translation"
TRANSLATION_TARGETS = {"en": "fr", "fr": "en"}
LANGUAGE_CODE = re.compile(r"[a-z]{2,3}(?:[-_][a-z0-9]{2,8})*", re.ASCII)
MAX_SOURCE_TOKENS = 160
MAX_TRANSLATED_TOKENS = 256
MAX_COMBINED_RESULT_WAITING = 32
logger = logging.getLogger(__name__)


class TranslationError(RuntimeError):
    """Raised when the translation worker cannot stop safely."""


class TextTranslationModel(Protocol):
    def translate(self, text: str) -> str: ...


@dataclass(frozen=True, slots=True)
class TranslationResult:
    """One final recognition result and its optional translation."""

    recognition: RecognitionResult
    translated_text: str | None
    target_language: str | None
    processing_seconds: float
    error: str | None = None
    skipped: bool = False
    speaker: SpeakerIdentification | None = None
    deferred: bool = False
    completed_at: str | None = None


@dataclass(frozen=True, slots=True)
class TranslationStats:
    queued_captions: int
    active_captions: int
    active_elapsed_seconds: float
    completed_captions: int
    unsupported_captions: int
    failed_captions: int
    processing_seconds: float
    deferred_captions: int = 0
    priority_deferred_captions: int = 0
    cancelled_captions: int = 0


class CTranslate2TranslationModel:
    """Tokenize and translate with one local OPUS-MT model."""

    def __init__(self, model_directory: Path) -> None:
        import ctranslate2
        import sentencepiece

        self._source_tokenizer = sentencepiece.SentencePieceProcessor(
            model_file=str(model_directory / "source.spm")
        )
        self._target_tokenizer = sentencepiece.SentencePieceProcessor(
            model_file=str(model_directory / "target.spm")
        )
        self._translator = ctranslate2.Translator(
            str(model_directory),
            device="cpu",
            compute_type="int8",
            inter_threads=1,
            intra_threads=4,
        )

    def translate(self, text: str) -> str:
        source_tokens = self._source_tokenizer.encode(text, out_type=str)
        translated = []
        start = 0
        while start < len(source_tokens):
            end = min(start + MAX_SOURCE_TOKENS, len(source_tokens))
            if end < len(source_tokens):
                end = self._split_boundary(source_tokens, start, end)
            result = self._translator.translate_batch(
                [[*source_tokens[start:end], "</s>"]],
                beam_size=1,
                max_input_length=0,
                max_decoding_length=MAX_TRANSLATED_TOKENS,
                return_end_token=True,
            )[0]
            hypothesis = result.hypotheses[0]
            if not hypothesis or hypothesis[-1] != "</s>":
                raise TranslationError("The translation did not finish within the output limit.")
            target_tokens = [token for token in hypothesis[:-1] if token != "<pad>"]
            part = self._target_tokenizer.decode(target_tokens).strip()
            if not part:
                raise TranslationError("The translation model returned an empty text segment.")
            translated.append(part)
            start = end
        return " ".join(translated)

    @staticmethod
    def _split_boundary(tokens: list[str], start: int, limit: int) -> int:
        # Prefer a sentence ending in the latter half of the available range.
        for end in range(limit, (start + limit) // 2, -1):
            if tokens[end - 1].endswith((".", "!", "?", "…")) and tokens[end].startswith("▁"):
                return end
        for end in range(limit, start, -1):
            if tokens[end].startswith("▁"):
                return end
        return limit


def create_translation_model(
    source_language: str,
    target_language: str,
) -> TextTranslationModel:
    """Load one translation direction strictly from the project folder."""
    if source_language not in TRANSLATION_TARGETS or TRANSLATION_TARGETS[source_language] != target_language:
        raise TranslationError(
            f"Unsupported translation direction: {source_language} to "
            f"{target_language}."
        )

    model_directory = (
        MODEL_ROOT
        / f"opus-mt-{source_language}-{target_language}-ct2-int8"
    )
    required_files = ("config.json", "model.bin", "source.spm", "target.spm")
    missing_files = [
        filename
        for filename in required_files
        if not (model_directory / filename).is_file()
    ]
    if missing_files:
        raise TranslationError(
            f"The local {source_language}-to-{target_language} translation "
            f"model is incomplete in {model_directory}."
        )
    return CTranslate2TranslationModel(model_directory)


def normalized_language(language: str | None) -> str:
    code = (language or "").strip().lower()
    if not LANGUAGE_CODE.fullmatch(code):
        return ""
    return code.replace("_", "-").split("-", 1)[0]


def translation_target(language: str | None) -> str | None:
    return TRANSLATION_TARGETS.get(normalized_language(language))


class LocalTranslator:
    """Keep local models warm for one live worker or one saved conversation run."""

    def __init__(
        self,
        model_factory: Callable[[str, str], TextTranslationModel] = create_translation_model,
    ) -> None:
        self._model_factory = model_factory
        self._models: dict[tuple[str, str], TextTranslationModel] = {}
        self._load_errors: dict[tuple[str, str], str] = {}

    def translate(self, text: str, source: str | None, target: str) -> str:
        direction = (normalized_language(source), target)
        if TRANSLATION_TARGETS.get(direction[0]) != target:
            raise TranslationError("Unsupported translation direction.")
        if direction in self._load_errors:
            raise TranslationError(self._load_errors[direction])
        model = self._models.get(direction)
        if model is None:
            try:
                model = self._models[direction] = self._model_factory(*direction)
            except Exception as error:
                self._load_errors[direction] = str(error) or "The local translation model could not load."
                raise
        translated = model.translate(text).strip()
        if not translated:
            raise TranslationError("The translation model returned empty text.")
        return translated


class TranslationWorker:
    """Translate final captions without blocking recognition or the interface."""

    def __init__(
        self,
        result_callback: Callable[[TranslationResult], None],
        warning_callback: Callable[[str], None],
        model_factory: Callable[
            [str, str], TextTranslationModel
        ] = create_translation_model,
        max_queued_captions: int = 8,
        *,
        failure_callback: Callable[[WorkerFailure], None] | None = None,
    ) -> None:
        if max_queued_captions <= 0:
            raise ValueError("max_queued_captions must be greater than zero.")
        self._result_callback = result_callback
        self._warning_callback = warning_callback
        self._failure_callback = failure_callback or (
            lambda failure: warning_callback(failure.description)
        )
        self._model_factory = model_factory
        self._queue: Queue[
            tuple[int | None, RecognitionResult, SpeakerIdentification | None]
        ] = Queue(maxsize=max_queued_captions)
        self._stop_event = Event()
        self._thread: Thread | None = None
        self._stats_lock = Lock()
        self._result_lock = Lock()
        self._delivering = False
        self._next_sequence = 0
        self._next_result_sequence = 0
        self._pending_results: dict[int, TranslationResult] = {}
        self._completed_captions = 0
        self._unsupported_captions = 0
        self._failed_captions = 0
        self._deferred_captions = 0
        self._priority_deferred_captions = 0
        self._cancelled_captions = 0
        self._processing_seconds = 0.0
        self._active_started_at: float | None = None
        self._cancel_as_deferred: bool | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def stats(self) -> TranslationStats:
        with self._stats_lock:
            active_started_at = self._active_started_at
            return TranslationStats(
                queued_captions=self._queue.qsize(),
                active_captions=int(active_started_at is not None),
                active_elapsed_seconds=(
                    perf_counter() - active_started_at
                    if active_started_at is not None
                    else 0.0
                ),
                completed_captions=self._completed_captions,
                unsupported_captions=self._unsupported_captions,
                failed_captions=self._failed_captions,
                processing_seconds=self._processing_seconds,
                deferred_captions=self._deferred_captions,
                priority_deferred_captions=self._priority_deferred_captions,
                cancelled_captions=self._cancelled_captions,
            )

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        with self._stats_lock:
            self._cancel_as_deferred = None
        thread = Thread(
            target=self._run,
            name="caption-translation-worker",
            daemon=True,
        )
        thread.start()
        self._thread = thread

    def submit(
        self,
        recognition: RecognitionResult,
        speaker: SpeakerIdentification | None = None,
        *, defer_for_captions: bool = False,
    ) -> bool:
        """Queue a final caption, preserving captions that cannot be translated."""
        sequence = None
        if recognition.live_chunk_key is None:
            with self._result_lock:
                if self._next_sequence - self._next_result_sequence < MAX_COMBINED_RESULT_WAITING:
                    sequence = self._next_sequence
                    self._next_sequence += 1
                # When the ordered slots are full, deliver the original with its
                # outcome as soon as possible. Keyed live updates always do this.
        if recognition.skipped or recognition.error or not recognition.text.strip():
            self._complete_result(
                sequence,
                TranslationResult(recognition, None, None, 0.0, speaker=speaker)
            )
            return False

        source_language = normalized_language(recognition.language)
        if source_language not in TRANSLATION_TARGETS:
            with self._stats_lock:
                self._unsupported_captions += 1
            logger.info(
                "Translation skipped for unsupported detected language: %s",
                source_language or "unknown",
            )
            self._complete_result(
                sequence,
                TranslationResult(
                    recognition,
                    None,
                    None,
                    0.0,
                    skipped=True,
                    speaker=speaker,
                )
            )
            return False

        with self._stats_lock:
            cancelled = self._cancel_as_deferred
            if cancelled is None:
                if defer_for_captions:
                    self._priority_deferred_captions += 1
                else:
                    try:
                        self._queue.put_nowait((sequence, recognition, speaker))
                        return True
                    except Full:
                        pass
        if cancelled is None and defer_for_captions:
            self._finish_untranslated(sequence, recognition, speaker, True)
        elif cancelled is None:
            message = "Translation is behind. One caption was saved to translate later."
            notify_worker(self._warning_callback, message)
            self._finish_untranslated(sequence, recognition, speaker, True, message)
        else:
            self._finish_untranslated(sequence, recognition, speaker, cancelled)
        return False

    def stop(self, timeout: float | None = 60.0) -> None:
        """Finish accepted captions before stopping."""
        thread = self._thread
        if thread is None:
            return
        self._stop_event.set()
        thread.join(timeout=timeout)
        if thread.is_alive():
            raise TranslationError("Translation did not stop in time.")
        self._thread = None

    def cancel_pending(self, *, defer: bool = False) -> int:
        """Apply one stop choice to queued and later submissions."""
        with self._stats_lock:
            if self._cancel_as_deferred is not None:
                return 0
            self._cancel_as_deferred = defer
        cancelled = 0
        while True:
            try:
                sequence, recognition, speaker = self._queue.get_nowait()
            except Empty:
                break
            cancelled += 1
            self._finish_untranslated(sequence, recognition, speaker, defer)
        return cancelled

    def _finish_untranslated(
        self,
        sequence: int | None,
        recognition: RecognitionResult,
        speaker: SpeakerIdentification | None,
        deferred: bool,
        error: str | None = None,
    ) -> None:
        with self._stats_lock:
            if deferred:
                self._deferred_captions += 1
            else:
                self._failed_captions += 1
                self._cancelled_captions += 1
        self._complete_result(
            sequence,
            TranslationResult(
                recognition,
                None,
                translation_target(recognition.language),
                0.0,
                error=error or (
                    None if deferred else "Queued translation was cancelled by the user."
                ),
                skipped=True,
                speaker=speaker,
                deferred=deferred,
            ),
        )

    def _run(self) -> None:
        translator = LocalTranslator(self._model_factory)
        while True:
            try:
                sequence, recognition, speaker = self._queue.get(timeout=0.05)
            except Empty:
                if self._stop_event.is_set():
                    break
                continue

            source_language = normalized_language(recognition.language)
            target_language = translation_target(source_language)
            assert target_language is not None
            started = perf_counter()
            with self._stats_lock:
                cancelled = self._cancel_as_deferred
                if cancelled is None:
                    self._active_started_at = started
            if cancelled is not None:
                self._finish_untranslated(sequence, recognition, speaker, cancelled)
                continue
            try:
                translated_text = translator.translate(
                    recognition.text, source_language, target_language
                )
                processing_seconds = perf_counter() - started
                result = TranslationResult(
                    recognition,
                    translated_text,
                    target_language,
                    processing_seconds,
                    speaker=speaker,
                    completed_at=datetime.now(timezone.utc).isoformat(timespec="microseconds"),
                )
                with self._stats_lock:
                    self._completed_captions += 1
                    self._processing_seconds += processing_seconds
            except Exception as error:
                processing_seconds = perf_counter() - started
                notify_worker(
                    self._failure_callback,
                    WorkerFailure(
                        WorkerStage.TRANSLATION,
                        f"{source_language.upper()} → {target_language.upper()}. {error}",
                    )
                )
                result = TranslationResult(
                    recognition,
                    None,
                    target_language,
                    processing_seconds,
                    error=str(error),
                    speaker=speaker,
                )
                with self._stats_lock:
                    self._failed_captions += 1
                    self._processing_seconds += processing_seconds
            finally:
                with self._stats_lock:
                    self._active_started_at = None
            self._complete_result(sequence, result)

    def _complete_result(self, sequence: int | None, result: TranslationResult) -> None:
        """Publish keyed updates directly and preserve order for combined captions."""
        if sequence is None:
            self._deliver_result(result)
            return
        with self._result_lock:
            self._pending_results[sequence] = result
            if self._delivering:
                return
            self._delivering = True
        while True:
            with self._result_lock:
                if self._next_result_sequence not in self._pending_results:
                    self._delivering = False
                    return
                ready = self._pending_results.pop(self._next_result_sequence)
                self._next_result_sequence += 1
            self._deliver_result(ready)

    def _deliver_result(self, result: TranslationResult) -> None:
        deliver_worker_result(
            self._result_callback, result, self._failure_callback,
            stage=WorkerStage.TRANSLATION,
            start_sample=result.recognition.start_sample,
            end_sample=result.recognition.end_sample,
        )


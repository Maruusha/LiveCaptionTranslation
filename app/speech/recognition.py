"""Bounded local speech recognition using faster-whisper."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import logging
from pathlib import Path
from threading import Condition, Event, Thread
from time import monotonic, perf_counter
from typing import Protocol

from app.core.state import WorkerFailure, WorkerStage, deliver_worker_result, notify_worker
from app.speech.vad import SpeechSegment, VAD_SAMPLE_RATE


MODEL_DIRECTORY = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "speech"
    / "faster-whisper-small"
)

CATCH_UP_AFTER_SECONDS = 60.0
MAX_DEFERRED_SECONDS = 120
MAX_DEFERRED_BYTES = 8 * 1024 * 1024
MAX_DEFERRED_SEGMENTS = 32
LANGUAGE_LOCK_CHUNKS = 5
LANGUAGE_RECHECK_CHUNKS = 5
LANGUAGE_RETRY_FAILURES = 3
LANGUAGE_LOCK_MIN_PROBABILITY = 0.90
WEAK_TRANSCRIPTION_LOG_PROB = -1.0

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RecognitionJob:
    sequence: int
    segment: SpeechSegment
    audio_ended_at: float


class RecognitionError(RuntimeError):
    """Raised when the recognition worker cannot start or stop safely."""


class WhisperLikeModel(Protocol):
    def transcribe(self, audio, **options): ...


@dataclass(frozen=True, slots=True)
class _Transcription:
    text: str
    language: str | None
    language_probability: float | None = None
    weak: bool = False
    error: str | None = None

    @property
    def confident_language(self) -> str | None:
        if self.text and not self.weak and (self.language_probability or 0) >= LANGUAGE_LOCK_MIN_PROBABILITY:
            return self.language
        return None


def _transcribe(model: WhisperLikeModel, segment: SpeechSegment, language: str | None) -> _Transcription:
    try:
        parts, info = model.transcribe(
            segment.samples,
            task="transcribe",
            language=language,
            beam_size=1,
            vad_filter=False,
            condition_on_previous_text=False,
            word_timestamps=False,
        )
        words = []
        scores = []
        for part in parts:
            text = part.text.strip()
            if text:
                words.append(text)
                score = getattr(part, "avg_logprob", None)
                if score is not None:
                    scores.append(score)
        weak = sum(scores) < WEAK_TRANSCRIPTION_LOG_PROB * len(scores)
        return _Transcription(
            " ".join(words), language or getattr(info, "language", None),
            getattr(info, "language_probability", None), weak,
        )
    except Exception as error:
        return _Transcription("", language, error=str(error))


class _AutomaticLanguage:
    """Use a stable French or English language between detection checks."""

    def __init__(self) -> None:
        self.locked_language: str | None = None
        self._candidate: str | None = None
        self._streak = 0
        self._chunks_since_check = 0
        self._weak_streak = 0

    def reset(self, reason: str) -> None:
        if self.locked_language is not None:
            logger.info("Automatic language released %s: %s", self.locked_language, reason)
        self.locked_language = self._candidate = None
        self._streak = self._chunks_since_check = self._weak_streak = 0

    def _observe_detection(self, result: _Transcription) -> None:
        if not result.text and result.error is None:
            return  # Empty Whisper output can be silence.
        language = result.confident_language
        if language not in {"fr", "en"}:
            self._candidate = None
            self._streak = 0
            return
        self._streak = self._streak + 1 if language == self._candidate else 1
        self._candidate = language
        if self._streak == LANGUAGE_LOCK_CHUNKS:
            self.locked_language = language
            logger.info("Automatic language locked to %s after %d chunks", language, self._streak)

    def transcribe(self, model: WhisperLikeModel, segment: SpeechSegment) -> _Transcription:
        if self.locked_language is None:
            result = _transcribe(model, segment, None)
            self._observe_detection(result)
            return result

        self._chunks_since_check += 1
        recheck = self._chunks_since_check == LANGUAGE_RECHECK_CHUNKS
        if recheck:
            self._chunks_since_check = 0
            result = _transcribe(model, segment, None)
            detected = result.confident_language
            if detected is not None and detected != self.locked_language:
                self.reset(f"language check detected {detected}")
                self._observe_detection(result)
                return result
        else:
            # Whisper reports 1.0 for a supplied language without detecting it.
            result = replace(_transcribe(model, segment, self.locked_language), language_probability=None)

        if result.weak or result.error is not None:
            self._weak_streak += 1
        elif result.text:
            self._weak_streak = 0
        if self._weak_streak == LANGUAGE_RETRY_FAILURES:
            self.reset("three weak captions in a row")
            if not recheck:
                result = _transcribe(model, segment, None)
            self._observe_detection(result)
        return result


@dataclass(frozen=True, slots=True)
class RecognitionResult:
    """Final text or a visible failure for one completed speech chunk."""

    start_sample: int
    end_sample: int
    text: str
    language: str | None
    language_probability: float | None
    processing_seconds: float
    error: str | None = None
    skipped: bool = False
    live_chunk_key: str | None = None
    capture_origin: datetime | None = None
    unadmitted: bool = False
    chunk_count: int = 1
    completed_at: str | None = None


@dataclass(frozen=True, slots=True)
class RecognitionStats:
    queued_segments: int
    active_segments: int
    active_elapsed_seconds: float
    completed_segments: int
    failed_segments: int
    processing_seconds: float
    deferred_segments: int = 0
    deferred_audio_seconds: float = 0.0
    deferred_ranges: tuple[tuple[float, float], ...] = ()


def create_faster_whisper_model(cpu_threads: int = 4) -> WhisperLikeModel:
    """Load the multilingual small model strictly from the project folder."""
    if not (MODEL_DIRECTORY / "model.bin").is_file():
        raise RecognitionError(
            "The local speech-recognition model is missing from "
            f"{MODEL_DIRECTORY}."
        )

    from faster_whisper import WhisperModel

    return WhisperModel(
        str(MODEL_DIRECTORY),
        device="cpu",
        compute_type="int8",
        cpu_threads=cpu_threads,
        local_files_only=True,
    )


class RecognitionWorker:
    """Transcribe final VAD chunks without blocking capture or the interface."""

    def __init__(
        self,
        result_callback: Callable[[RecognitionResult], None],
        warning_callback: Callable[[str], None],
        model_factory: Callable[[], WhisperLikeModel] | None = None,
        max_queued_segments: int = 8,
        language: str | None = None,
        *,
        failure_callback: Callable[[WorkerFailure], None] | None = None,
    ) -> None:
        if max_queued_segments <= 0:
            raise ValueError("max_queued_segments must be greater than zero.")
        if language not in {None, "en", "fr"}:
            raise ValueError("language must be None, 'en', or 'fr'.")
        self._result_callback = result_callback
        self._warning_callback = warning_callback
        self._failure_callback = failure_callback or (
            lambda failure: warning_callback(failure.description)
        )
        self._model_factory = model_factory or create_faster_whisper_model
        self._language = language
        self._max_queued_segments = max_queued_segments
        self._live_jobs: deque[RecognitionJob] = deque()
        self._deferred_jobs: deque[SpeechSegment] = deque()
        self._deferred_samples = 0
        self._deferred_bytes = 0
        self._prefer_latest = False
        self._stopping = False
        self._model_ready = Event()
        self._thread: Thread | None = None
        self._condition = Condition()
        self._delivering = False
        self._next_sequence = 0
        self._next_result_sequence = 0
        self._pending_results: dict[int, RecognitionResult | None] = {}
        self._last_rejected_range: int | None = None
        self._completed_segments = 0
        self._failed_segments = 0
        self._processing_seconds = 0.0
        self._active_started_at: float | None = None
        self._model_error: str | None = None
        self._cancel_requested = False

    @property
    def is_running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    @property
    def is_ready(self) -> bool:
        return self._model_ready.is_set()

    @property
    def stats(self) -> RecognitionStats:
        with self._condition:
            active_started_at = self._active_started_at
            return RecognitionStats(
                queued_segments=len(self._live_jobs) + len(self._deferred_jobs),
                deferred_segments=len(self._deferred_jobs),
                deferred_audio_seconds=self._deferred_samples / VAD_SAMPLE_RATE,
                deferred_ranges=tuple(
                    (segment.start_sample / VAD_SAMPLE_RATE, segment.end_sample / VAD_SAMPLE_RATE)
                    for segment in self._deferred_jobs
                ),
                active_segments=int(active_started_at is not None),
                active_elapsed_seconds=(
                    perf_counter() - active_started_at
                    if active_started_at is not None
                    else 0.0
                ),
                completed_segments=self._completed_segments,
                failed_segments=self._failed_segments,
                processing_seconds=self._processing_seconds,
            )

    def start(self) -> None:
        if self.is_running:
            return
        self._model_ready.clear()
        with self._condition:
            self._stopping = False
            self._model_error = None
            self._cancel_requested = False
        thread = Thread(
            target=self._run,
            name="speech-recognition-worker",
            daemon=True,
        )
        thread.start()
        self._thread = thread

    def submit(self, segment: SpeechSegment, *, audio_ended_at: float | None = None) -> bool:
        """Queue a chunk, giving current audio priority once the backlog is old."""
        now = monotonic()
        with self._condition:
            sequence = self._next_sequence
            self._next_sequence += 1
            model_error = self._model_error
            cancelled = self._cancel_requested
            if model_error is None and not cancelled:
                self._start_catch_up(now)
                if self._prefer_latest and self._live_jobs:
                    self._defer_job(self._live_jobs.popleft())
                if len(self._live_jobs) < self._max_queued_segments:
                    self._live_jobs.append(RecognitionJob(
                        sequence, segment, now if audio_ended_at is None else audio_ended_at
                    ))
                    self._condition.notify_all()
                    return True

            self._failed_segments += 1
            if cancelled:
                result = self._cancelled_result(segment)
            elif model_error is not None:
                result = self._unavailable_result(segment, model_error)
            else:
                result = self._overload_result(segment)
            new_range = self._record_rejection(sequence, replace(result, unadmitted=True))
        self._deliver_ready_results()
        if new_range and not cancelled and model_error is None:
            notify_worker(
                self._warning_callback,
                "Speech recognition is behind; one completed audio chunk was skipped."
            )
        return False

    def _start_catch_up(self, now: float) -> None:
        if not self._live_jobs or now - self._live_jobs[0].audio_ended_at < CATCH_UP_AFTER_SECONDS:
            return
        self._prefer_latest = True
        while len(self._live_jobs) > 1:
            self._defer_job(self._live_jobs.popleft())

    def _defer_job(self, job: RecognitionJob) -> None:
        segment = job.segment
        samples = self._deferred_samples + segment.samples.size
        bytes_used = self._deferred_bytes + segment.samples.nbytes
        if (
            len(self._deferred_jobs) < MAX_DEFERRED_SEGMENTS
            and samples <= MAX_DEFERRED_SECONDS * VAD_SAMPLE_RATE
            and bytes_used <= MAX_DEFERRED_BYTES
        ):
            self._deferred_jobs.append(segment)
            self._deferred_samples = samples
            self._deferred_bytes = bytes_used
            self._pending_results[job.sequence] = None
        else:
            self._failed_segments += 1
            self._record_rejection(job.sequence, self._overload_result(segment))

    def _next_job(self) -> tuple[int, SpeechSegment, bool] | None:
        with self._condition:
            self._condition.wait_for(
                lambda: not self._delivering
                and (self._live_jobs or self._deferred_jobs or self._stopping)
            )
            if self._live_jobs:
                self._start_catch_up(monotonic())
                job = self._live_jobs.popleft()
                self._prefer_latest = False
                return job.sequence, job.segment, False
            if self._deferred_jobs:
                segment = self._deferred_jobs.popleft()
                self._deferred_samples -= segment.samples.size
                self._deferred_bytes -= segment.samples.nbytes
                sequence = self._next_sequence
                self._next_sequence += 1
                return sequence, segment, True
            return None

    def _overload_result(self, segment: SpeechSegment) -> RecognitionResult:
        return RecognitionResult(
            segment.start_sample, segment.end_sample,
            "[caption skipped: processing too slow]", self._language, None, 0.0,
            skipped=True, capture_origin=segment.capture_origin,
        )

    def _unavailable_result(self, segment: SpeechSegment, message: str) -> RecognitionResult:
        return RecognitionResult(
            segment.start_sample, segment.end_sample, "[caption unavailable]",
            self._language, None, 0.0, error=message, capture_origin=segment.capture_origin,
        )

    def _record_rejection(self, sequence: int, result: RecognitionResult) -> bool:
        """Store consecutive unadmitted chunks as one range under the result lock."""
        first = self._last_rejected_range
        previous = self._pending_results.get(first) if first is not None else None
        if (
            first is None
            or previous is None
            or first + previous.chunk_count != sequence
            or previous.error != result.error
            or previous.skipped != result.skipped
        ):
            self._last_rejected_range = sequence
            self._pending_results[sequence] = result
            return True
        count = previous.chunk_count + 1
        action = "skipped" if result.skipped else "unavailable"
        detail = " while recognition was behind" if result.skipped and not result.error else ""
        self._pending_results[first] = replace(
            previous,
            end_sample=result.end_sample,
            text=f"[{count} captions {action}{detail}]",
            chunk_count=count,
        )
        return False

    def stop(self, timeout: float | None = 60.0) -> None:
        """Finish accepted chunks before stopping."""
        thread = self._thread
        if thread is None:
            return
        with self._condition:
            self._stopping = True
            self._condition.notify_all()
        thread.join(timeout=timeout)
        if thread.is_alive():
            raise RecognitionError("Speech recognition did not stop in time.")
        self._thread = None
        self._model_ready.clear()

    def cancel_pending(self) -> int:
        """Discard queued chunks while leaving an active transcription untouched."""
        with self._condition:
            self._cancel_requested = True
            cancelled = self._finish_waiting(self._cancelled_result)
        self._deliver_ready_results()
        return cancelled

    def _finish_waiting(self, outcome: Callable[[SpeechSegment], RecognitionResult]) -> int:
        count = len(self._live_jobs) + len(self._deferred_jobs)
        while self._live_jobs:
            job = self._live_jobs.popleft()
            self._pending_results[job.sequence] = outcome(job.segment)
        while self._deferred_jobs:
            self._pending_results[self._next_sequence] = outcome(self._deferred_jobs.popleft())
            self._next_sequence += 1
        self._deferred_samples = self._deferred_bytes = 0
        self._prefer_latest = False
        self._failed_segments += count
        return count

    @staticmethod
    def _cancelled_result(segment: SpeechSegment) -> RecognitionResult:
        return RecognitionResult(
            segment.start_sample, segment.end_sample,
            "[caption skipped: queued processing cancelled]", None, None, 0.0,
            error="Queued caption processing was cancelled by the user.",
            skipped=True,
            capture_origin=segment.capture_origin,
        )

    def _run(self) -> None:
        try:
            model = self._model_factory()
        except Exception as error:
            with self._condition:
                self._model_error = "The local speech-recognition model could not load."
                self._finish_waiting(lambda segment: self._unavailable_result(segment, self._model_error))
            notify_worker(
                self._failure_callback,
                WorkerFailure(
                    WorkerStage.RECOGNITION,
                    f"{self._model_error} {error}",
                )
            )
            self._deliver_ready_results()
            return

        self._model_ready.set()
        automatic = _AutomaticLanguage() if self._language is None else None
        previous_sequence: int | None = None
        while True:
            job = self._next_job()
            if job is None:
                break
            sequence, segment, deferred = job

            started = perf_counter()
            with self._condition:
                self._active_started_at = started
            try:
                if automatic is not None and not deferred:
                    if previous_sequence is not None and sequence != previous_sequence + 1:
                        automatic.reset("skipped or deferred audio")
                    transcription = automatic.transcribe(model, segment)
                else:
                    transcription = _transcribe(model, segment, self._language)
                previous_sequence = sequence
                processing_seconds = perf_counter() - started
                error = transcription.error
                if error is not None:
                    notify_worker(self._warning_callback, f"Speech recognition failed: {error}")
                result = RecognitionResult(
                    start_sample=segment.start_sample,
                    end_sample=segment.end_sample,
                    text=transcription.text if error is None else "[caption unavailable]",
                    language=transcription.language,
                    language_probability=transcription.language_probability,
                    processing_seconds=processing_seconds,
                    error=error,
                    capture_origin=segment.capture_origin,
                    completed_at=(
                        datetime.now(timezone.utc).isoformat(timespec="microseconds")
                        if transcription.text else None
                    ),
                )
            finally:
                with self._condition:
                    self._active_started_at = None
            with self._condition:
                self._completed_segments += int(error is None)
                self._failed_segments += int(error is not None)
                self._processing_seconds += processing_seconds
                self._pending_results[sequence] = result
            self._deliver_ready_results()

    def _deliver_ready_results(self) -> None:
        with self._condition:
            if self._delivering:
                return
            self._delivering = True
        while True:
            with self._condition:
                if self._next_result_sequence not in self._pending_results:
                    self._delivering = False
                    self._condition.notify_all()
                    return
                ready = self._pending_results.pop(self._next_result_sequence)
                self._next_result_sequence += ready.chunk_count if ready is not None else 1
            if ready is not None:
                deliver_worker_result(
                    self._result_callback, ready, self._failure_callback,
                    stage=WorkerStage.RECOGNITION,
                    start_sample=ready.start_sample, end_sample=ready.end_sample,
                )

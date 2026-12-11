"""Shared audio preparation, speech detection, and caption workers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
import logging
from math import isfinite
from threading import Condition, Event, Lock
from time import monotonic
from typing import Protocol, runtime_checkable

import numpy as np

from app.audio.processing import AudioProcessingWorker
from app.core.performance import (
    PerformanceReport,
    build_performance_report,
    format_mebibytes,
    take_process_snapshot,
)
from app.core.queues import AudioPosition, BoundedAudioFrameQueue
from app.core.state import WorkerFailure, WorkerStage, deliver_worker_result, notify_worker
from app.speech.recognition import (
    RecognitionResult,
    RecognitionStats,
    RecognitionWorker,
)
from app.speech.vad import (
    AudioGap,
    SpeechEvent,
    SpeechSegment,
    VAD_SAMPLE_RATE,
    VoiceActivityStats,
    VoiceActivityWorker,
)
from app.speakers.identification import (
    RememberedSpeakerProfile,
    SessionSpeakerProfile,
    SpeakerIdentification,
    SpeakerIdentificationStats,
    SpeakerIdentificationWorker,
)
from app.translation.translator import (
    TranslationResult,
    TranslationStats,
    TranslationWorker,
)


logger = logging.getLogger(__name__)
MAX_SPEAKER_MATCHES_WAITING = 32


class MicrophoneCaptureError(RuntimeError):
    """Raised when a microphone stream cannot start or stop safely."""


class CaptureStartCancelled(MicrophoneCaptureError):
    """Preparation ended after a cancellation request."""


@dataclass(frozen=True, slots=True)
class OriginalCaption:
    recognition: RecognitionResult
    speaker: SpeakerIdentification | None


@dataclass(frozen=True, slots=True)
class CaptionSpeakerUpdate:
    chunk_key: str
    speaker: SpeakerIdentification


def check_capture_cancelled(cancel_event: Event) -> None:
    if cancel_event.is_set():
        raise CaptureStartCancelled("Audio preparation was cancelled.")


def calculate_input_level(samples: np.ndarray) -> int:
    """Convert float audio samples to a 0-100 meter value using dBFS."""
    if samples.size == 0:
        return 0

    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    decibels = 20.0 * np.log10(max(rms, 1e-6))
    return int(round(np.clip((decibels + 60.0) / 60.0 * 100.0, 0.0, 100.0)))


@runtime_checkable
class CaptureSource(Protocol):
    """Audio source with its own device lifetime and a shared caption pipeline."""

    pipeline: CaptionPipeline

    @property
    def is_running(self) -> bool: ...

    def is_active(self) -> bool: ...

    def start(self, *, cancel_event: Event | None = None, defer_audio: bool = False) -> None: ...
    def enable_audio(self) -> None: ...
    def pause(self) -> None: ...
    def stop(self) -> None: ...


class CaptionPipeline:
    """Process audio from any capture source."""

    def __init__(
        self,
        level_callback: Callable[[float], None],
        warning_callback: Callable[[str], None],
        speech_event_callback: Callable[[SpeechEvent], None] | None = None,
        speech_segment_callback: Callable[[SpeechSegment], None] | None = None,
        caption_callback: Callable[[TranslationResult], None] | None = None,
        recognition_language: str | None = None,
        max_segment_seconds: float = 30.0,
        speech_threshold: float = 0.5,
        speaker_profiles: tuple[RememberedSpeakerProfile, ...] | None = None,
        session_speaker_profiles: tuple[SessionSpeakerProfile, ...] = (),
        speaker_match_threshold: float = 0.65,
        audio_buffer: BoundedAudioFrameQueue | None = None,
    ) -> None:
        self._level_callback = level_callback
        self._warning_callback = lambda warning: notify_worker(warning_callback, warning)
        self.failure_callback: Callable[[WorkerFailure], None] | None = None
        self._failure_lock = Lock()
        self._fatal_failure: WorkerFailure | None = None
        self._reported_failures: set[WorkerStage] = set()
        self._speech_segment_callback = speech_segment_callback
        self.caption_callback = caption_callback
        self.original_caption_callback: Callable[[OriginalCaption], None] | None = None
        self.caption_speaker_callback: Callable[[CaptionSpeakerUpdate], None] | None = None
        self.audio_gap_callback: Callable[[AudioGap], None] | None = None
        self._caption_count_lock = Lock()
        self._pending_caption_count = 0
        self._speaker_work_shed = 0
        self._live_audio_active = Event()
        self._last_level_update = 0.0
        self._last_invalid_audio_warning = float("-inf")
        self._invalid_audio_blocks = 0
        self._capture_origin: float | None = None
        self._wall_origin: datetime | None = None
        self._capture_end = 0.0
        self._run_start = 0.0
        self._new_run = True
        self._continuity = 0
        self.audio_buffer = audio_buffer or BoundedAudioFrameQueue(
            max_seconds=5.0,
            max_frames=2_048,
        )
        self.processed_audio_buffer = BoundedAudioFrameQueue(
            max_seconds=5.0,
            max_frames=2_048,
        )
        self.processing_worker = AudioProcessingWorker(
            source_queue=self.audio_buffer,
            output_queue=self.processed_audio_buffer,
            warning_callback=self._warning_callback,
            output_sample_rate=16_000,
            failure_callback=self.report_worker_failure,
        )
        self.recognition_worker = (
            RecognitionWorker(
                result_callback=self._handle_recognition_result,
                warning_callback=self._warning_callback,
                language=recognition_language,
                failure_callback=self.report_worker_failure,
            )
            if caption_callback is not None
            else None
        )
        self.translation_worker = (
            TranslationWorker(
                result_callback=self._handle_caption_result,
                warning_callback=self._warning_callback,
                failure_callback=self.report_worker_failure,
            )
            if caption_callback is not None
            else None
        )
        self.speaker_worker = (
            SpeakerIdentificationWorker(
                result_callback=self._handle_speaker_result,
                warning_callback=self._warning_callback,
                remembered_profiles=speaker_profiles,
                session_profiles=session_speaker_profiles,
                match_threshold=speaker_match_threshold,
                failure_callback=self.report_worker_failure,
            )
            if caption_callback is not None and speaker_profiles is not None
            else None
        )
        self._speaker_join_lock = Condition()
        self._delivering_joined = False
        self._pending_recognition_results: dict[
            tuple[int, int], RecognitionResult
        ] = {}
        self._pending_speaker_results: dict[
            tuple[int, int], SpeakerIdentification
        ] = {}
        # A live speaker job is ready for a late update once its original has been saved.
        self._awaiting_speaker: dict[tuple[int, int], bool] = {}
        self.voice_activity_worker = (
            VoiceActivityWorker(
                source_queue=self.processed_audio_buffer,
                event_callback=lambda event: notify_worker(speech_event_callback, event),
                warning_callback=self._warning_callback,
                segment_callback=self._handle_speech_segment,
                max_segment_seconds=max_segment_seconds,
                speech_threshold=speech_threshold,
                failure_callback=self.report_worker_failure,
                gap_callback=self._handle_audio_gap,
            )
            if speech_event_callback is not None
            else None
        )
        self._performance_start = None
        self.last_performance_report: PerformanceReport | None = None

    @property
    def fatal_failure(self) -> WorkerFailure | None:
        with self._failure_lock:
            return self._fatal_failure

    def report_worker_failure(self, failure: WorkerFailure) -> None:
        with self._failure_lock:
            if failure.stage in self._reported_failures:
                return
            self._reported_failures.add(failure.stage)
            if failure.requires_stop and self._fatal_failure is None:
                self._fatal_failure = failure

        if self.failure_callback is None:
            self._warning_callback(failure.description)
        else:
            notify_worker(self.failure_callback, failure)

    def check_worker_health(self, *, capture_active: bool, source_is_active: Callable[[], bool]) -> None:
        """Check required workers while the session expects them to be running."""
        if self.fatal_failure is not None:
            return
        if capture_active:
            try:
                active = source_is_active()
            except Exception as error:
                self.report_worker_failure(WorkerFailure(WorkerStage.CAPTURE, str(error)))
                return
            if not active:
                self.report_worker_failure(
                    WorkerFailure(WorkerStage.CAPTURE, "The device stopped unexpectedly.")
                )
                return
            for stage, worker in (
                (WorkerStage.AUDIO_PROCESSING, self.processing_worker),
                (WorkerStage.VAD, self.voice_activity_worker),
            ):
                if worker is not None and not worker.is_running:
                    self.report_worker_failure(
                        WorkerFailure(stage, "The worker exited unexpectedly.")
                    )
                    return

        if self.recognition_worker is not None and not self.recognition_worker.is_running:
            self.report_worker_failure(
                WorkerFailure(WorkerStage.RECOGNITION, "The worker exited unexpectedly.")
            )

    @property
    def performance_report(self) -> PerformanceReport | None:
        """Return current measurements while running, or the final measurements."""
        start = self._performance_start
        if start is not None:
            return build_performance_report(start, take_process_snapshot())
        return self.last_performance_report

    @property
    def audio_drop_seconds(self) -> tuple[float, float]:
        return self.audio_buffer.stats.dropped_seconds, self.processed_audio_buffer.stats.dropped_seconds

    @property
    def voice_activity_stats(self) -> VoiceActivityStats | None:
        worker = self.voice_activity_worker
        return worker.stats if worker is not None else None

    @property
    def recognition_stats(self) -> RecognitionStats | None:
        worker = self.recognition_worker
        return worker.stats if worker is not None else None

    @property
    def translation_stats(self) -> TranslationStats | None:
        worker = self.translation_worker
        return worker.stats if worker is not None else None

    @property
    def speaker_identification_stats(self) -> SpeakerIdentificationStats | None:
        worker = self.speaker_worker
        return worker.stats if worker is not None else None

    @property
    def speaker_work_shed(self) -> int:
        with self._caption_count_lock:
            return self._speaker_work_shed

    def _caption_priority_active(self) -> bool:
        worker = self.recognition_worker
        return (
            self.original_caption_callback is not None and self._live_audio_active.is_set()
            and worker is not None and worker.live_backlogged
        )

    @property
    def has_pending_captions(self) -> bool:
        with self._caption_count_lock:
            return self._pending_caption_count > 0

    def cancel_pending_captions(self) -> int:
        """Discard queued caption work while active inference finishes."""
        cancelled = 0
        if self.translation_worker is not None:
            cancelled += self.translation_worker.cancel_pending()
        if self.recognition_worker is not None:
            cancelled += self.recognition_worker.cancel_pending()
        if self.speaker_worker is not None:
            self.speaker_worker.cancel_pending()
        return cancelled

    def defer_pending_translations(self) -> None:
        if self.translation_worker is not None:
            self.translation_worker.cancel_pending(defer=True)

    def begin_capture(self) -> None:
        """Mark the next captured block as the start of an active run."""
        self._live_audio_active.set()
        with self._failure_lock:
            self._new_run = True

    def capture_wall_time(self) -> str | None:
        """Timestamp a control event using the same clock as its captions."""
        with self._failure_lock:
            if self._capture_origin is None or self._wall_origin is None:
                return None
            timestamp = self._wall_origin + timedelta(seconds=monotonic() - self._capture_origin)
        return timestamp.isoformat(timespec="microseconds")

    def accept_audio(
        self,
        input_data: object,
        sample_rate: int,
        *,
        captured_at: float | None = None,
        discontinuity: bool = False,
    ) -> None:
        """Downmix one capture block and submit it to the shared pipeline."""
        if self.fatal_failure is not None:
            return
        now = monotonic()
        try:
            samples = np.asarray(input_data, dtype=np.float32)
        except (TypeError, ValueError, OverflowError):
            self._warn_invalid_audio(now)
            return
        if samples.ndim not in (1, 2):
            self._warn_invalid_audio(now)
            return
        if samples.size == 0:
            return
        minimum, maximum = float(samples.min()), float(samples.max())
        valid = isfinite(minimum) and isfinite(maximum)
        if valid:
            if minimum < -1.0 or maximum > 1.0:
                samples = np.clip(samples, -1.0, 1.0)
            mono_samples = (
                np.mean(samples, axis=1, dtype=np.float32)
                if samples.ndim == 2 and samples.shape[1] > 1
                else samples.reshape(-1)
            )
            if now - self._last_level_update >= 0.05:
                self._last_level_update = now
                notify_worker(self._level_callback, float(calculate_input_level(mono_samples)))
        else:
            self._warn_invalid_audio(now)
        duration = samples.shape[0] / sample_rate
        if captured_at is None:
            # Some backends only expose the completed block, not its first-sample time.
            captured_at = now - duration
        with self._failure_lock:
            if self._fatal_failure is not None:
                return
            if self._capture_origin is None:
                self._capture_origin = captured_at
                self._wall_origin = datetime.now(timezone.utc) + timedelta(
                    seconds=captured_at - now
                )
            # Sample counts avoid callback jitter within a run. At a real
            # restart or discontinuity, the capture clock restores elapsed time.
            offset = self._capture_end
            if self._new_run or discontinuity:
                offset = max(offset, captured_at - self._capture_origin)
                self._continuity += 1
            if self._new_run:
                self._run_start = offset
                self._new_run = False
            position = AudioPosition(offset, self._run_start, self._wall_origin, self._continuity)
            if valid:
                self.audio_buffer.put(
                    mono_samples, sample_rate=sample_rate, captured_at=captured_at, position=position,
                )
            else:
                self.audio_buffer.discard_frame(duration, position=position)
            self._capture_end = offset + duration

    def _warn_invalid_audio(self, now: float) -> None:
        self._invalid_audio_blocks += 1
        if now - self._last_invalid_audio_warning >= 1.0:
            self._last_invalid_audio_warning = now
            self._warning_callback(f"Invalid audio blocks dropped: {self._invalid_audio_blocks}.")

    def prepare(self, cancel_event: Event) -> None:
        check_capture_cancelled(cancel_event)
        self.audio_buffer.reopen()
        self.processed_audio_buffer.reopen()
        if self._performance_start is None:
            self._performance_start = take_process_snapshot()
            self.last_performance_report = None
        if self.translation_worker is not None:
            self.translation_worker.start()
        if self.recognition_worker is not None:
            self.recognition_worker.start()
        if self.speaker_worker is not None:
            self.speaker_worker.start()
        if self.voice_activity_worker is not None:
            self.voice_activity_worker.start()
        self.processing_worker.start()

        for stage, worker in (
            (WorkerStage.RECOGNITION, self.recognition_worker),
            (WorkerStage.VAD, self.voice_activity_worker),
        ):
            if worker is None:
                continue
            while not worker.is_ready:
                check_capture_cancelled(cancel_event)
                failure = self.fatal_failure
                if failure is not None:
                    raise MicrophoneCaptureError(failure.description)
                if not worker.is_running:
                    raise MicrophoneCaptureError(f"{stage.value} exited during preparation.")
                cancel_event.wait(0.05)

        check_capture_cancelled(cancel_event)

    def pause(self) -> Exception | None:
        """Flush accepted audio but leave caption-model workers running."""
        self._live_audio_active.clear()
        self.audio_buffer.close()
        processing_error = self._stop_workers(self.processing_worker)
        self.processed_audio_buffer.close()
        vad_error = self._stop_workers(self.voice_activity_worker)
        return processing_error or vad_error

    def stop(self) -> Exception | None:
        audio_error = self.pause()
        stop_error = self._stop_workers(self.recognition_worker, self.speaker_worker)
        if not any(
            worker is not None and worker.is_running
            for worker in (self.recognition_worker, self.speaker_worker)
        ):
            self._deliver_joined_captions(flush=True)
            with self._speaker_join_lock:
                self._pending_speaker_results.clear()
                self._awaiting_speaker.clear()
        translation_error = self._stop_workers(self.translation_worker)
        return audio_error or stop_error or translation_error

    @staticmethod
    def _stop_workers(
        *workers: AudioProcessingWorker | VoiceActivityWorker | RecognitionWorker
        | SpeakerIdentificationWorker | TranslationWorker | None,
    ) -> Exception | None:
        first_error = None
        for worker in workers:
            if worker is None:
                continue
            try:
                worker.stop(timeout=None)
            except Exception as error:
                logger.exception("Could not stop %s", type(worker).__name__)
                first_error = first_error or error
        return first_error

    @property
    def has_running_workers(self) -> bool:
        return any(
            worker is not None and worker.is_running
            for worker in (
                self.processing_worker, self.voice_activity_worker,
                self.recognition_worker, self.speaker_worker, self.translation_worker,
            )
        )

    def _handle_audio_gap(self, gap: AudioGap) -> None:
        if self.audio_gap_callback is not None:
            notify_worker(self.audio_gap_callback, gap)

    def _handle_speech_segment(self, segment: SpeechSegment) -> None:
        if self._speech_segment_callback is not None:
            notify_worker(self._speech_segment_callback, segment)
        if self.recognition_worker is None:
            return
        with self._caption_count_lock:
            self._pending_caption_count += 1
        audio_end = (
            None if self._capture_origin is None
            else self._capture_origin + segment.end_sample / VAD_SAMPLE_RATE
        )
        key = (segment.start_sample, segment.end_sample)
        track_speaker = self.speaker_worker is not None and self.original_caption_callback is not None
        if track_speaker:
            # Recognition can finish before submit returns and before the speaker job starts.
            with self._speaker_join_lock:
                self._awaiting_speaker[key] = False
        admitted = self.recognition_worker.submit(segment, audio_ended_at=audio_end)
        if self.speaker_worker is None:
            return
        if admitted and not self._caption_priority_active():
            self.speaker_worker.submit(segment)
            if track_speaker:
                with self._speaker_join_lock:
                    if len(self._awaiting_speaker) > MAX_SPEAKER_MATCHES_WAITING:
                        self._awaiting_speaker.pop(next(iter(self._awaiting_speaker)))
            return
        if track_speaker:
            with self._speaker_join_lock:
                self._awaiting_speaker.pop(key, None)
        if admitted:
            with self._caption_count_lock:
                self._speaker_work_shed += 1

    def _handle_caption_result(self, result: TranslationResult) -> None:
        try:
            if self.caption_callback is not None:
                self.caption_callback(result)
        finally:
            with self._caption_count_lock:
                self._pending_caption_count -= result.recognition.chunk_count

    def _handle_recognition_result(self, result: RecognitionResult) -> None:
        if self.translation_worker is None:
            return
        if self.original_caption_callback is not None:
            key = (result.start_sample, result.end_sample)
            audio_end = (
                None if self._capture_origin is None
                else self._capture_origin + result.end_sample / VAD_SAMPLE_RATE
            )
            result = replace(result, live_chunk_key=f"{key[0]}:{key[1]}", speech_ended_monotonic=audio_end)
            with self._speaker_join_lock:
                speaker = self._pending_speaker_results.pop(key, None)
            deliver_worker_result(
                self.original_caption_callback, OriginalCaption(result, speaker),
                self.report_worker_failure, stage=WorkerStage.RECOGNITION,
                start_sample=result.start_sample, end_sample=result.end_sample,
            )
            if self.speaker_worker is not None and speaker is None and not result.unadmitted:
                # A speaker result can arrive during the original's database write.
                with self._speaker_join_lock:
                    late_speaker = self._pending_speaker_results.pop(key, None)
                    if key in self._awaiting_speaker:
                        self._awaiting_speaker[key] = True
                if late_speaker is not None:
                    self._deliver_speaker_update(key, late_speaker)
            if self._caption_priority_active():
                self.translation_worker.submit(result, defer_for_captions=True)
            else:
                self.translation_worker.submit(result)
            return
        if self.speaker_worker is None:
            self.translation_worker.submit(result)
            return
        key = (result.start_sample, result.end_sample)
        with self._speaker_join_lock:
            self._speaker_join_lock.wait_for(
                lambda: len(self._pending_recognition_results) <= MAX_SPEAKER_MATCHES_WAITING
            )
            self._pending_recognition_results[key] = result
        self._deliver_joined_captions()

    def _handle_speaker_result(self, result: SpeakerIdentification) -> None:
        key = (result.start_sample, result.end_sample)
        with self._speaker_join_lock:
            late = self._awaiting_speaker.pop(key, False)
            if not late:
                self._pending_speaker_results[key] = result
                if len(self._pending_speaker_results) > MAX_SPEAKER_MATCHES_WAITING:
                    self._pending_speaker_results.pop(next(iter(self._pending_speaker_results)))
        if late:
            self._deliver_speaker_update(key, result)
        elif self.original_caption_callback is None:
            self._deliver_joined_captions()

    def _deliver_speaker_update(
        self, key: tuple[int, int], result: SpeakerIdentification
    ) -> None:
        if self.caption_speaker_callback is not None:
            deliver_worker_result(
                self.caption_speaker_callback, CaptionSpeakerUpdate(f"{key[0]}:{key[1]}", result),
                self.report_worker_failure, stage=WorkerStage.SPEAKER,
                start_sample=key[0], end_sample=key[1],
            )

    def _deliver_joined_captions(self, *, flush: bool = False) -> None:
        translator = self.translation_worker
        if translator is None:
            return
        with self._speaker_join_lock:
            if self._delivering_joined:
                return
            self._delivering_joined = True
        while True:
            with self._speaker_join_lock:
                if not self._pending_recognition_results:
                    self._delivering_joined = False
                    return
                key = next(iter(self._pending_recognition_results))
                recognition = self._pending_recognition_results[key]
                speaker = self._pending_speaker_results.get(key)
                over_capacity = len(self._pending_recognition_results) > MAX_SPEAKER_MATCHES_WAITING
                if speaker is None and not (flush or over_capacity or recognition.unadmitted):
                    self._delivering_joined = False
                    return
                self._pending_recognition_results.pop(key)
                self._pending_speaker_results.pop(key, None)
                self._speaker_join_lock.notify_all()
            deliver_worker_result(
                lambda pair: translator.submit(*pair), (recognition, speaker),
                self.report_worker_failure, stage=WorkerStage.TRANSLATION,
                start_sample=recognition.start_sample, end_sample=recognition.end_sample,
            )

    def log_capture_summary(self, source_name: str = "Microphone") -> None:
        start = self._performance_start
        self._performance_start = None
        if start is None:
            return

        report = build_performance_report(start, take_process_snapshot())
        self.last_performance_report = report
        input_queue = self.audio_buffer.stats
        output_queue = self.processed_audio_buffer.stats
        processing = self.processing_worker.stats
        logger.info(
            "%s capture stopped: duration=%.1fs, average CPU=%.1f%%, "
            "memory start=%s, end=%s, change=%s, process peak=%s, "
            "processed input=%.1fs, output=%.1fs, capture queue dropped=%.3fs, "
            "processed queue dropped=%.3fs",
            source_name,
            report.elapsed_seconds,
            report.average_cpu_percent,
            format_mebibytes(report.memory_start_bytes),
            format_mebibytes(report.memory_end_bytes),
            format_mebibytes(report.memory_change_bytes),
            format_mebibytes(report.peak_memory_bytes),
            processing.input_seconds,
            processing.output_seconds,
            input_queue.dropped_seconds,
            output_queue.dropped_seconds,
        )
        vad_stats = self.voice_activity_stats
        if vad_stats is not None:
            logger.info(
                "Voice activity summary: model load=%.3fs, audio=%.3fs, "
                "windows=%d, average inference=%.3fms, real-time use=%.2f%%, "
                "speech starts=%d, speech ends=%d, completed segments=%d, "
                "short segments ignored=%d",
                vad_stats.model_load_seconds,
                vad_stats.processed_audio_seconds,
                vad_stats.processed_windows,
                vad_stats.average_inference_milliseconds,
                vad_stats.realtime_percent,
                vad_stats.speech_starts,
                vad_stats.speech_ends,
                vad_stats.completed_segments,
                vad_stats.filtered_short_segments,
            )
        recognition_stats = self.recognition_stats
        if recognition_stats is not None:
            logger.info(
                "Speech recognition summary: queued=%d, active=%d, completed=%d, "
                "failed=%d, processing time=%.3fs",
                recognition_stats.queued_segments,
                recognition_stats.active_segments,
                recognition_stats.completed_segments,
                recognition_stats.failed_segments,
                recognition_stats.processing_seconds,
            )
        translation_stats = self.translation_stats
        if translation_stats is not None:
            logger.info(
                "Translation summary: queued=%d, active=%d, completed=%d, "
                "unsupported=%d, failed=%d, deferred=%d, processing time=%.3fs",
                translation_stats.queued_captions,
                translation_stats.active_captions,
                translation_stats.completed_captions,
                translation_stats.unsupported_captions,
                translation_stats.failed_captions,
                translation_stats.deferred_captions,
                translation_stats.processing_seconds,
            )
        speaker_stats = self.speaker_identification_stats
        if speaker_stats is not None:
            logger.info(
                "Speaker identification summary: model load=%.3fs, queued=%d, "
                "completed=%d, unknown=%d, failed=%d, processing time=%.3fs",
                speaker_stats.model_load_seconds,
                speaker_stats.queued_segments,
                speaker_stats.completed_segments,
                speaker_stats.unknown_segments,
                speaker_stats.failed_segments,
                speaker_stats.processing_seconds,
            )

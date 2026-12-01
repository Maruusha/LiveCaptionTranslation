"""Live microphone monitoring without recording or retaining audio."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
import logging
from threading import Event, Lock
from time import monotonic

import numpy as np
import sounddevice as sd

from app.audio.processing import AudioProcessingError, AudioProcessingWorker
from app.core.performance import (
    PerformanceReport,
    build_performance_report,
    format_mebibytes,
    take_process_snapshot,
)
from app.core.queues import BoundedAudioFrameQueue
from app.core.state import WorkerFailure, WorkerStage
from app.speech.recognition import (
    RecognitionError,
    RecognitionResult,
    RecognitionStats,
    RecognitionWorker,
)
from app.speech.vad import (
    SpeechEvent,
    SpeechSegment,
    VoiceActivityError,
    VoiceActivityStats,
    VoiceActivityWorker,
)
from app.speakers.identification import (
    RememberedSpeakerProfile,
    SessionSpeakerProfile,
    SpeakerIdentification,
    SpeakerIdentificationError,
    SpeakerIdentificationStats,
    SpeakerIdentificationWorker,
)
from app.translation.translator import (
    TranslationError,
    TranslationResult,
    TranslationStats,
    TranslationWorker,
)


logger = logging.getLogger(__name__)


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


class MicrophoneLevelMonitor:
    """Capture microphone audio and coordinate local processing workers."""

    def __init__(
        self,
        device_indices: int | tuple[int, ...],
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
        self.device_indices = (
            (device_indices,) if isinstance(device_indices, int) else device_indices
        )
        if not self.device_indices:
            raise ValueError("At least one microphone backend index is required.")

        self.device_index = self.device_indices[0]
        self.active_device_index: int | None = None
        self._level_callback = level_callback
        self._warning_callback = warning_callback
        self.failure_callback: Callable[
            [MicrophoneLevelMonitor, WorkerFailure], None
        ] | None = None
        self._failure_lock = Lock()
        self._fatal_failure: WorkerFailure | None = None
        self._reported_failures: set[WorkerStage] = set()
        self._speech_segment_callback = speech_segment_callback
        self._caption_callback = caption_callback
        self.original_caption_callback: Callable[[OriginalCaption], None] | None = None
        self.caption_speaker_callback: Callable[[CaptionSpeakerUpdate], None] | None = None
        self._caption_count_lock = Lock()
        self._pending_caption_count = 0
        self._last_level_update = 0.0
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
            failure_callback=self._report_worker_failure,
        )
        self.recognition_worker = (
            RecognitionWorker(
                result_callback=self._handle_recognition_result,
                warning_callback=self._warning_callback,
                language=recognition_language,
                failure_callback=self._report_worker_failure,
            )
            if caption_callback is not None
            else None
        )
        self.translation_worker = (
            TranslationWorker(
                result_callback=self._handle_caption_result,
                warning_callback=self._warning_callback,
                failure_callback=self._report_worker_failure,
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
                failure_callback=self._report_worker_failure,
            )
            if caption_callback is not None and speaker_profiles is not None
            else None
        )
        self._speaker_join_lock = Lock()
        self._pending_recognition_results: dict[
            tuple[int, int], RecognitionResult
        ] = {}
        self._pending_speaker_results: dict[
            tuple[int, int], SpeakerIdentification
        ] = {}
        self._awaiting_speaker: set[tuple[int, int]] = set()
        self.voice_activity_worker = (
            VoiceActivityWorker(
                source_queue=self.processed_audio_buffer,
                event_callback=speech_event_callback,
                warning_callback=self._warning_callback,
                segment_callback=self._handle_speech_segment,
                max_segment_seconds=max_segment_seconds,
                speech_threshold=speech_threshold,
                failure_callback=self._report_worker_failure,
            )
            if speech_event_callback is not None
            else None
        )
        self._stream: sd.InputStream | None = None
        self._audio_enabled = Event()
        self._active_sample_rate: int | None = None
        self._performance_start = None
        self.last_performance_report: PerformanceReport | None = None

    @property
    def is_running(self) -> bool:
        return self._stream is not None

    @property
    def fatal_failure(self) -> WorkerFailure | None:
        with self._failure_lock:
            return self._fatal_failure

    def _report_worker_failure(self, failure: WorkerFailure) -> None:
        with self._failure_lock:
            if failure.stage in self._reported_failures:
                return
            self._reported_failures.add(failure.stage)
            if failure.requires_stop and self._fatal_failure is None:
                self._fatal_failure = failure

        if self.failure_callback is None:
            self._warning_callback(failure.description)
        else:
            self.failure_callback(self, failure)

    def check_worker_health(self, *, capture_active: bool) -> None:
        """Check required workers while the session expects them to be running."""
        if self.fatal_failure is not None:
            return
        if capture_active:
            try:
                stream = self._stream
                active = stream.active if stream is not None else self.is_running
            except Exception as error:
                self._report_worker_failure(WorkerFailure(WorkerStage.CAPTURE, str(error)))
                return
            if not active:
                self._report_worker_failure(
                    WorkerFailure(WorkerStage.CAPTURE, "The device stopped unexpectedly.")
                )
                return
            for stage, worker in (
                (WorkerStage.AUDIO_PROCESSING, self.processing_worker),
                (WorkerStage.VAD, self.voice_activity_worker),
            ):
                if worker is not None and not worker.is_running:
                    self._report_worker_failure(
                        WorkerFailure(stage, "The worker exited unexpectedly.")
                    )
                    return

        if self.recognition_worker is not None and not self.recognition_worker.is_running:
            self._report_worker_failure(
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
    def has_pending_captions(self) -> bool:
        with self._caption_count_lock:
            return self._pending_caption_count > 0

    def start(
        self, *, cancel_event: Event | None = None, defer_audio: bool = False
    ) -> None:
        """Prepare the models and microphone before accepting live audio."""
        if self.is_running:
            return

        cancelled = cancel_event if cancel_event is not None else Event()
        try:
            self._prepare_pipeline(cancelled)
            self._open_input_stream(cancelled)
        except Exception:
            if not defer_audio:
                try:
                    self.stop()
                except MicrophoneCaptureError:
                    logger.exception("Could not release a partially prepared microphone")
            raise
        if not defer_audio:
            self.enable_audio()

    def _open_input_stream(self, cancel_event: Event) -> None:
        last_error: Exception | None = None
        for device_index in self.device_indices:
            check_capture_cancelled(cancel_event)
            stream: sd.InputStream | None = None
            try:
                stream = sd.InputStream(
                    device=device_index,
                    channels=1,
                    dtype="float32",
                    latency="low",
                    callback=self._handle_audio,
                )
                self._active_sample_rate = int(round(float(stream.samplerate)))
                if not cancel_event.is_set():
                    stream.start()
            except Exception as error:
                last_error = error
                self._active_sample_rate = None
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
                continue

            self._stream = stream
            self.active_device_index = device_index
            check_capture_cancelled(cancel_event)
            logger.info(
                "Microphone capture started: backend index=%d, sample rate=%d Hz",
                device_index,
                self._active_sample_rate,
            )
            return

        raise MicrophoneCaptureError(
            "The selected microphone could not be started through any available "
            "Windows audio backend. Check its connection, Windows microphone "
            "privacy settings, and whether another application is using it."
        ) from last_error

    def enable_audio(self) -> None:
        """Begin accepting audio after the owner has committed the session."""
        self._audio_enabled.set()

    def stop(self) -> None:
        """Stop and release the microphone stream."""
        stop_error = self._close_input_stream()
        pipeline_error = self._stop_pipeline()
        stop_error = stop_error or pipeline_error

        self._log_capture_summary()

        if stop_error is not None:
            raise MicrophoneCaptureError(
                "The microphone did not stop cleanly."
            ) from stop_error

    def pause(self) -> None:
        """Pause capture while queued captions continue processing."""
        stop_error = self._close_input_stream()
        pipeline_error = self._pause_pipeline()
        stop_error = stop_error or pipeline_error
        if stop_error is not None:
            raise MicrophoneCaptureError(
                "The microphone did not pause cleanly."
            ) from stop_error
        logger.info("Microphone capture paused; caption workers remain active")

    def _close_input_stream(self) -> Exception | None:
        self._audio_enabled.clear()
        stream = self._stream
        self._stream = None
        self.active_device_index = None
        self._active_sample_rate = None
        if stream is None:
            return None

        stop_error: Exception | None = None
        try:
            stream.stop()
        except Exception as error:
            stop_error = error
        try:
            stream.close()
        except Exception as error:
            stop_error = stop_error or error
        return stop_error

    def cancel_pending_captions(self) -> int:
        """Discard queued recognition and translation jobs."""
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

    def _handle_audio(self, input_data, _frames, _time_info, status) -> None:
        if not self._audio_enabled.is_set():
            return
        if status:
            self._warning_callback(str(status))

        sample_rate = self._active_sample_rate
        if sample_rate is not None:
            try:
                self._accept_audio(input_data, sample_rate)
            except Exception as error:
                self._report_worker_failure(WorkerFailure(WorkerStage.CAPTURE, str(error)))

    def _accept_audio(self, input_data: object, sample_rate: int) -> None:
        """Downmix one capture block and submit it to the shared pipeline."""
        if self.fatal_failure is not None:
            return
        samples = np.asarray(input_data, dtype=np.float32)
        if samples.size == 0:
            return
        mono_samples = (
            np.mean(samples, axis=1, dtype=np.float32)
            if samples.ndim == 2
            else samples.reshape(-1)
        )
        now = monotonic()
        if now - self._last_level_update >= 0.05:
            self._last_level_update = now
            self._level_callback(float(calculate_input_level(mono_samples)))
        with self._failure_lock:
            if self._fatal_failure is None:
                self.audio_buffer.put(mono_samples, sample_rate=sample_rate)

    def _prepare_pipeline(self, cancel_event: Event) -> None:
        check_capture_cancelled(cancel_event)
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

    def _pause_pipeline(self) -> Exception | None:
        """Flush accepted audio but leave caption-model workers running."""
        stop_error: Exception | None = None
        try:
            self.processing_worker.stop(timeout=None)
        except AudioProcessingError as error:
            stop_error = error

        if self.voice_activity_worker is not None:
            try:
                self.voice_activity_worker.stop(timeout=None)
            except VoiceActivityError as error:
                stop_error = stop_error or error
        return stop_error

    def _stop_pipeline(self) -> Exception | None:
        stop_error = self._pause_pipeline()

        if self.recognition_worker is not None:
            try:
                self.recognition_worker.stop(timeout=None)
            except RecognitionError as error:
                stop_error = stop_error or error

        if self.speaker_worker is not None:
            try:
                self.speaker_worker.stop(timeout=None)
            except SpeakerIdentificationError as error:
                stop_error = stop_error or error

        if self.translation_worker is not None:
            try:
                self.translation_worker.stop(timeout=None)
            except TranslationError as error:
                stop_error = stop_error or error
        return stop_error

    def _handle_speech_segment(self, segment: SpeechSegment) -> None:
        if self._speech_segment_callback is not None:
            self._speech_segment_callback(segment)
        if self.recognition_worker is not None:
            with self._caption_count_lock:
                self._pending_caption_count += 1
        if self.speaker_worker is not None:
            self.speaker_worker.submit(segment)
        if self.recognition_worker is not None:
            self.recognition_worker.submit(segment)

    def _handle_caption_result(self, result: TranslationResult) -> None:
        try:
            if self._caption_callback is not None:
                self._caption_callback(result)
        finally:
            with self._caption_count_lock:
                self._pending_caption_count -= 1

    def _handle_recognition_result(self, result: RecognitionResult) -> None:
        if self.translation_worker is None:
            return
        if self.original_caption_callback is not None:
            key = (result.start_sample, result.end_sample)
            result = replace(result, live_chunk_key=f"{key[0]}:{key[1]}")
            with self._speaker_join_lock:
                speaker = self._pending_speaker_results.pop(key, None)
                self.original_caption_callback(OriginalCaption(result, speaker))
                if self.speaker_worker is not None and speaker is None:
                    self._awaiting_speaker.add(key)
            self.translation_worker.submit(result)
            return
        if self.speaker_worker is None:
            self.translation_worker.submit(result)
            return
        key = (result.start_sample, result.end_sample)
        with self._speaker_join_lock:
            self._pending_recognition_results[key] = result
            self._submit_aligned_captions()

    def _handle_speaker_result(self, result: SpeakerIdentification) -> None:
        key = (result.start_sample, result.end_sample)
        with self._speaker_join_lock:
            if key not in self._awaiting_speaker:
                self._pending_speaker_results[key] = result
                if self.original_caption_callback is None:
                    self._submit_aligned_captions()
                return
            self._awaiting_speaker.remove(key)
        if self.caption_speaker_callback is not None:
            self.caption_speaker_callback(CaptionSpeakerUpdate(f"{key[0]}:{key[1]}", result))

    def _submit_aligned_captions(self) -> None:
        """Called with the join lock held; preserve recognition/audio order."""
        while self._pending_recognition_results:
            key = next(iter(self._pending_recognition_results))
            speaker = self._pending_speaker_results.pop(key, None)
            if speaker is None:
                return
            recognition = self._pending_recognition_results.pop(key)
            if self.translation_worker is not None:
                self.translation_worker.submit(recognition, speaker)

    def _log_capture_summary(self, source_name: str = "Microphone") -> None:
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



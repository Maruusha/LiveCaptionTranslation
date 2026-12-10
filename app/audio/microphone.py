"""Microphone capture through sounddevice."""

from __future__ import annotations

from collections.abc import Callable
import logging
from threading import Event
from time import monotonic

import sounddevice as sd

from app.audio.pipeline import (
    CaptionPipeline,
    MicrophoneCaptureError,
    check_capture_cancelled,
)
from app.core.queues import BoundedAudioFrameQueue
from app.core.state import WorkerFailure, WorkerStage
from app.speakers.identification import RememberedSpeakerProfile, SessionSpeakerProfile
from app.speech.vad import SpeechEvent, SpeechSegment
from app.translation.translator import TranslationResult


logger = logging.getLogger(__name__)


class MicrophoneLevelMonitor:
    """Own one microphone stream and feed its audio to a caption pipeline."""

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
        self.pipeline = CaptionPipeline(
            level_callback,
            warning_callback,
            speech_event_callback,
            speech_segment_callback,
            caption_callback,
            recognition_language,
            max_segment_seconds,
            speech_threshold,
            speaker_profiles=speaker_profiles,
            session_speaker_profiles=session_speaker_profiles,
            speaker_match_threshold=speaker_match_threshold,
            audio_buffer=audio_buffer,
        )
        self._warning_callback = warning_callback
        self._stream: sd.InputStream | None = None
        self._audio_enabled = Event()
        self._releasing_device = Event()
        self._active_sample_rate: int | None = None

    @property
    def is_running(self) -> bool:
        return self._stream is not None

    @property
    def is_releasing_device(self) -> bool:
        return self._releasing_device.is_set()

    def is_active(self) -> bool:
        stream = self._stream
        return bool(stream is not None and stream.active)

    def start(
        self, *, cancel_event: Event | None = None, defer_audio: bool = False
    ) -> None:
        """Prepare the models and microphone before accepting live audio."""
        if self.is_running:
            return

        cancelled = cancel_event if cancel_event is not None else Event()
        try:
            self.pipeline.prepare(cancelled)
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
                    except Exception as close_error:
                        self._stream = stream
                        raise MicrophoneCaptureError(
                            "The microphone could not be released after a failed start."
                        ) from close_error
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
        self.pipeline.begin_capture()
        self._audio_enabled.set()

    def stop(self) -> None:
        """Stop and release the microphone stream."""
        stop_error = self._close_input_stream()
        pipeline_error = self.pipeline.stop()
        stop_error = stop_error or pipeline_error

        self.pipeline.log_capture_summary()

        if stop_error is not None:
            raise MicrophoneCaptureError(
                "The microphone did not stop cleanly."
            ) from stop_error

    def pause(self) -> None:
        """Pause capture while queued captions continue processing."""
        stop_error = self._close_input_stream()
        pipeline_error = self.pipeline.pause()
        stop_error = stop_error or pipeline_error
        if stop_error is not None:
            raise MicrophoneCaptureError(
                "The microphone did not pause cleanly."
            ) from stop_error
        logger.info("Microphone capture paused; caption workers remain active")

    def _close_input_stream(self) -> Exception | None:
        self._audio_enabled.clear()
        stream = self._stream
        self._active_sample_rate = None
        if stream is None:
            return None

        stop_error: Exception | None = None
        self._releasing_device.set()
        try:
            try:
                stream.stop()
            except Exception as error:
                stop_error = error
            try:
                stream.close()
            except Exception as error:
                stop_error = stop_error or error
            else:
                self._stream = None
                self.active_device_index = None
        finally:
            self._releasing_device.clear()
        return stop_error

    def _handle_audio(self, input_data, _frames, time_info, status) -> None:
        if not self._audio_enabled.is_set():
            return
        if status:
            self._warning_callback(str(status))

        sample_rate = self._active_sample_rate
        if sample_rate is not None:
            try:
                adc_time = getattr(time_info, "inputBufferAdcTime", 0.0)
                current_time = getattr(time_info, "currentTime", 0.0)
                captured_at = (
                    monotonic() - (current_time - adc_time)
                    if 0.0 < adc_time <= current_time
                    else None
                )
                self.pipeline.accept_audio(
                    input_data,
                    sample_rate,
                    captured_at=captured_at,
                    discontinuity=bool(getattr(status, "input_overflow", False)),
                )
            except Exception as error:
                self.pipeline.report_worker_failure(WorkerFailure(WorkerStage.CAPTURE, str(error)))



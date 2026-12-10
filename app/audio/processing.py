"""Background conversion from native microphone audio to 16 kHz mono."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from math import isclose
from threading import Event, Lock, Thread

import numpy as np
import soxr

from app.core.queues import AudioFrame, AudioPosition, BoundedAudioFrameQueue
from app.core.state import WorkerFailure, WorkerStage


class AudioProcessingError(RuntimeError):
    """Raised when the background audio worker cannot stop safely."""


@dataclass(frozen=True, slots=True)
class AudioProcessingStats:
    input_frames: int
    input_seconds: float
    output_frames: int
    output_seconds: float


class AudioProcessingWorker:
    """Drain native audio and produce temporary 16 kHz mono audio."""

    def __init__(
        self,
        source_queue: BoundedAudioFrameQueue,
        output_queue: BoundedAudioFrameQueue,
        warning_callback: Callable[[str], None],
        output_sample_rate: int = 16_000,
        *,
        failure_callback: Callable[[WorkerFailure], None] | None = None,
    ) -> None:
        if output_sample_rate <= 0:
            raise ValueError("output_sample_rate must be greater than zero.")

        self.source_queue = source_queue
        self.output_queue = output_queue
        self.output_sample_rate = output_sample_rate
        self._failure_callback = failure_callback or (
            lambda failure: warning_callback(failure.description)
        )
        self._stop_event = Event()
        self._thread: Thread | None = None
        self._stats_lock = Lock()
        self._input_frames = 0
        self._input_seconds = 0.0
        self._output_frames = 0
        self._output_seconds = 0.0
        self._error: Exception | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.is_running:
            return

        self._stop_event.clear()
        self._error = None
        thread = Thread(
            target=self._run,
            name="audio-processing-worker",
            daemon=True,
        )
        thread.start()
        self._thread = thread

    def stop(self, timeout: float | None = 3.0) -> None:
        """Drain already accepted input, flush resampling, and stop."""
        thread = self._thread
        if thread is None:
            return

        self._stop_event.set()
        thread.join(timeout=timeout)
        if thread.is_alive():
            raise AudioProcessingError("The audio processing worker did not stop.")
        self._thread = None
        if self._error is not None:
            raise AudioProcessingError("Audio processing failed.") from self._error

    @property
    def stats(self) -> AudioProcessingStats:
        with self._stats_lock:
            return AudioProcessingStats(
                input_frames=self._input_frames,
                input_seconds=self._input_seconds,
                output_frames=self._output_frames,
                output_seconds=self._output_seconds,
            )

    def _run(self) -> None:
        resampler: soxr.ResampleStream | None = None
        previous: AudioFrame | None = None
        output_position = AudioPosition(0.0)
        output_clock = 0.0

        def emit(samples: np.ndarray) -> None:
            nonlocal output_position, output_clock
            self._emit_output(samples, output_clock, output_position)
            seconds = samples.size / self.output_sample_rate
            output_position = output_position.advance(seconds)
            output_clock += seconds

        def flush() -> None:
            if resampler is not None:
                emit(resampler.resample_chunk(np.empty(0, dtype=np.float32), last=True))

        try:
            while True:
                frame = self.source_queue.get(timeout=0.05)
                if frame is None:
                    if self._stop_event.is_set() or self.source_queue.closed:
                        break
                    continue
                if (
                    previous is None
                    or frame.sequence != previous.sequence + 1
                    or frame.sample_rate != previous.sample_rate
                    or frame.position.continuity != previous.position.continuity
                    or not isclose(
                        frame.position.offset_seconds,
                        previous.position.offset_seconds + previous.duration_seconds,
                        rel_tol=0.0,
                        abs_tol=0.5 / self.output_sample_rate,
                    )
                ):
                    flush()
                    resampler = self._create_resampler(frame.sample_rate)
                    output_position = replace(frame.position, continuity=frame.sequence)
                    output_clock = frame.captured_at

                self._record_input(frame)
                emit(frame.samples if resampler is None else resampler.resample_chunk(frame.samples))
                previous = frame

            flush()
            end = self.source_queue.timeline_end
            if end is not None:
                self.output_queue.advance_timeline(end)
        except Exception as error:
            self._error = error
            self._failure_callback(WorkerFailure(WorkerStage.AUDIO_PROCESSING, str(error)))

    def _create_resampler(
        self,
        input_sample_rate: int,
    ) -> soxr.ResampleStream | None:
        if input_sample_rate == self.output_sample_rate:
            return None
        return soxr.ResampleStream(
            input_sample_rate,
            self.output_sample_rate,
            num_channels=1,
            dtype="float32",
            quality="HQ",
        )

    def _record_input(self, frame: AudioFrame) -> None:
        with self._stats_lock:
            self._input_frames += 1
            self._input_seconds += frame.duration_seconds

    def _emit_output(
        self, samples: np.ndarray, captured_at: float, position: AudioPosition
    ) -> None:
        if samples.size == 0:
            return

        output = np.asarray(samples, dtype=np.float32).reshape(-1)
        self.output_queue.put(
            output,
            sample_rate=self.output_sample_rate,
            captured_at=captured_at,
            position=position,
        )
        with self._stats_lock:
            self._output_frames += 1
            self._output_seconds += output.size / self.output_sample_rate


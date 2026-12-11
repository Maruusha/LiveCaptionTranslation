"""Bounded queues shared by real-time processing stages."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime
from math import isfinite
from operator import index
from threading import Condition, Event
from time import monotonic

import numpy as np


@dataclass(frozen=True, slots=True)
class AudioPosition:
    """Monotonic session position with a fixed UTC anchor."""

    offset_seconds: float
    run_start_seconds: float = 0.0
    wall_origin: datetime | None = None
    continuity: int = 0

    def advance(self, seconds: float) -> AudioPosition:
        return replace(self, offset_seconds=self.offset_seconds + seconds)


@dataclass(frozen=True, slots=True)
class AudioFrame:
    """One owned block of mono float audio held only in memory."""

    samples: np.ndarray
    sample_rate: int
    captured_at: float
    sequence: int = 0
    position: AudioPosition = AudioPosition(0.0)

    @property
    def duration_seconds(self) -> float:
        return self.samples.size / self.sample_rate


@dataclass(frozen=True, slots=True)
class AudioQueueStats:
    queued_frames: int
    queued_seconds: float
    dropped_frames: int
    dropped_seconds: float


class BoundedAudioFrameQueue:
    """Thread-safe FIFO queue bounded by both duration and frame count."""

    def __init__(self, max_seconds: float = 5.0, max_frames: int = 2_048) -> None:
        if not isfinite(max_seconds) or max_seconds <= 0:
            raise ValueError("max_seconds must be finite and greater than zero.")
        if index(max_frames) <= 0:
            raise ValueError("max_frames must be greater than zero.")

        self.max_seconds = float(max_seconds)
        self.max_frames = int(max_frames)
        self._frames: deque[AudioFrame] = deque()
        self._queued_seconds = 0.0
        self._dropped_frames = 0
        self._dropped_seconds = 0.0
        self._next_sequence = 0
        self._timeline_end: AudioPosition | None = None
        self._condition = Condition()
        self._closed = False

    def put(
        self,
        samples: np.ndarray,
        sample_rate: int,
        captured_at: float | None = None,
        *,
        position: AudioPosition | None = None,
    ) -> int:
        """Append one frame and return the number of frames dropped."""
        sample_rate = index(sample_rate)
        if sample_rate <= 0:
            raise ValueError("sample_rate must be greater than zero.")

        source = np.asarray(samples)
        if source.ndim != 1 or source.size == 0:
            raise ValueError("Audio frames must contain one mono channel.")
        duration = source.size / sample_rate
        if duration > self.max_seconds:
            self.discard_frame(duration, position=position)
            return 1

        owned_samples = np.array(source, dtype=np.float32, copy=True)
        owned_samples.setflags(write=False)
        dropped_now = 0
        with self._condition:
            if self._closed:
                raise RuntimeError("The audio queue is closed.")
            frame = AudioFrame(
                samples=owned_samples,
                sample_rate=int(sample_rate),
                captured_at=monotonic() if captured_at is None else float(captured_at),
                sequence=self._next_sequence,
                position=position or self._timeline_end or AudioPosition(0.0),
            )
            self._next_sequence += 1
            self._timeline_end = frame.position.advance(frame.duration_seconds)
            self._frames.append(frame)
            self._queued_seconds += frame.duration_seconds

            while (
                len(self._frames) > self.max_frames
                or self._queued_seconds > self.max_seconds
            ):
                dropped = self._frames.popleft()
                self._queued_seconds -= dropped.duration_seconds
                self._dropped_frames += 1
                self._dropped_seconds += dropped.duration_seconds
                dropped_now += 1
            self._condition.notify()

        return dropped_now

    def discard_frame(self, duration: float, *, position: AudioPosition | None = None) -> None:
        """Account for a dropped frame without retaining any sample data."""
        if not isfinite(duration) or duration <= 0:
            raise ValueError("Audio frame duration must be finite and positive.")
        with self._condition:
            if self._closed:
                raise RuntimeError("The audio queue is closed.")
            start = position or self._timeline_end or AudioPosition(0.0)
            self._timeline_end = start.advance(duration)
            self._next_sequence += 1
            self._dropped_frames += 1
            self._dropped_seconds += duration

    def close(self) -> None:
        """End admission and wake consumers, leaving accepted frames available."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def reopen(self) -> None:
        """Allow the next capture to submit frames on the same timeline."""
        with self._condition:
            self._closed = False

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    @property
    def timeline_end(self) -> AudioPosition | None:
        """Return the end of the last submitted frame, including dropped frames."""
        with self._condition:
            return self._timeline_end

    def advance_timeline(self, position: AudioPosition) -> None:
        """Forward a missing tail through a processing stage without adding audio."""
        with self._condition:
            if self._timeline_end is None or position.offset_seconds > self._timeline_end.offset_seconds:
                self._timeline_end = position

    def stop_consumer(self, stop_event: Event) -> None:
        """Wake a worker for shutdown without closing admission for the next run."""
        with self._condition:
            stop_event.set()
            self._condition.notify_all()

    def get(self, timeout: float | None = None, *, stop_event: Event | None = None) -> AudioFrame | None:
        """Return queued frames before reporting timeout, closure or a worker stop."""
        with self._condition:
            self._condition.wait_for(
                lambda: self._frames or self._closed or (stop_event is not None and stop_event.is_set()),
                timeout,
            )
            if not self._frames:
                return None
            return self._pop_frame()

    def get_nowait(self) -> AudioFrame | None:
        """Return the oldest frame, or None when the queue is empty."""
        with self._condition:
            if not self._frames:
                return None
            return self._pop_frame()

    def _pop_frame(self) -> AudioFrame:
        frame = self._frames.popleft()
        self._queued_seconds -= frame.duration_seconds
        return frame

    def clear(self) -> None:
        """Discard queued frames while retaining cumulative drop statistics."""
        with self._condition:
            self._frames.clear()
            self._queued_seconds = 0.0

    @property
    def stats(self) -> AudioQueueStats:
        with self._condition:
            return AudioQueueStats(
                queued_frames=len(self._frames),
                queued_seconds=max(0.0, self._queued_seconds),
                dropped_frames=self._dropped_frames,
                dropped_seconds=self._dropped_seconds,
            )

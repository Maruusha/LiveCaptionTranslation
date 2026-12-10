"""Tests for bounded real-time processing queues."""

import numpy as np
import pytest
from threading import Thread

from app.core.queues import BoundedAudioFrameQueue


def test_audio_queue_drops_oldest_frames_when_duration_is_full() -> None:
    queue = BoundedAudioFrameQueue(max_seconds=0.5, max_frames=10)

    queue.put(np.array([1.0, 1.0], dtype=np.float32), sample_rate=10, captured_at=1.0)
    queue.put(np.array([2.0, 2.0], dtype=np.float32), sample_rate=10, captured_at=2.0)
    dropped = queue.put(
        np.array([3.0, 3.0], dtype=np.float32),
        sample_rate=10,
        captured_at=3.0,
    )

    assert dropped == 1
    assert queue.stats.queued_frames == 2
    assert queue.stats.queued_seconds == pytest.approx(0.4)
    assert queue.stats.dropped_frames == 1
    assert queue.stats.dropped_seconds == pytest.approx(0.2)

    first_remaining = queue.get_nowait()
    assert first_remaining is not None
    assert first_remaining.captured_at == 2.0
    assert first_remaining.samples.tolist() == [2.0, 2.0]


def test_audio_queue_owns_read_only_copy_and_respects_frame_limit() -> None:
    queue = BoundedAudioFrameQueue(max_seconds=10.0, max_frames=1)
    source = np.array([0.25, 0.5], dtype=np.float32)

    queue.put(source, sample_rate=16_000)
    source[:] = 0.0
    queue.put(np.array([0.75], dtype=np.float32), sample_rate=16_000)

    frame = queue.get_nowait()
    assert frame is not None
    assert frame.samples.tolist() == [0.75]
    assert not frame.samples.flags.writeable
    assert queue.stats.dropped_frames == 1


def test_audio_queue_clear_removes_all_queued_audio() -> None:
    queue = BoundedAudioFrameQueue()
    queue.put(np.ones(160, dtype=np.float32), sample_rate=16_000)

    queue.clear()

    assert queue.get_nowait() is None
    assert queue.stats.queued_frames == 0
    assert queue.stats.queued_seconds == 0.0


def test_audio_queue_wakes_a_waiting_consumer() -> None:
    queue = BoundedAudioFrameQueue()
    received = []
    consumer = Thread(target=lambda: received.append(queue.get(timeout=1.0)))

    consumer.start()
    queue.put(np.ones(160, dtype=np.float32), sample_rate=16_000)
    consumer.join(timeout=1.0)

    assert not consumer.is_alive()
    assert received[0] is not None
    assert received[0].samples.size == 160


def test_audio_queue_rejects_oversized_input_without_copying_or_evicting(monkeypatch):
    queue = BoundedAudioFrameQueue(max_seconds=0.5)
    queue.put(np.ones(2, dtype=np.float32), sample_rate=10)
    oversized = np.ones(8, dtype=np.float32)

    def forbid_copy(*_args, **_kwargs):
        pytest.fail("Oversized input must not be copied")

    with monkeypatch.context() as scoped:
        scoped.setattr("app.core.queues.np.array", forbid_copy)
        assert queue.put(oversized, sample_rate=10) == 1
    assert queue.get_nowait().sequence == 0
    queue.put(np.ones(2, dtype=np.float32), sample_rate=10)
    next_frame = queue.get_nowait()
    assert next_frame.sequence == 2
    assert next_frame.position.offset_seconds == pytest.approx(1.0)
    assert queue.stats.dropped_seconds == pytest.approx(0.8)


def test_audio_queue_close_wakes_and_drains_then_reopens_without_resetting_timeline():
    queue = BoundedAudioFrameQueue()
    queue.put(np.ones(2, dtype=np.float32), sample_rate=10)
    queue.close()
    assert queue.get().sequence == 0
    assert queue.get() is None
    with pytest.raises(RuntimeError, match="closed"):
        queue.put(np.ones(2, dtype=np.float32), sample_rate=10)
    queue.reopen()
    received = []
    waiting = Thread(target=lambda: received.append(queue.get()), daemon=True)
    waiting.start()
    queue.close()
    waiting.join(timeout=1.0)
    assert received == [None]
    queue.reopen()
    queue.put(np.ones(2, dtype=np.float32), sample_rate=10)
    assert queue.get().position.offset_seconds == pytest.approx(0.2)


def test_audio_queue_rejects_invalid_limits_rates_and_shape():
    with pytest.raises(ValueError):
        BoundedAudioFrameQueue(max_seconds=float("nan"))
    queue = BoundedAudioFrameQueue()
    for rate in (0, -1):
        with pytest.raises(ValueError):
            queue.put(np.ones(1), sample_rate=rate)
    with pytest.raises(TypeError):
        queue.put(np.ones(1), sample_rate=float("inf"))
    with pytest.raises(ValueError):
        queue.put(np.ones((2, 1)), sample_rate=16_000)
    assert queue.timeline_end is None

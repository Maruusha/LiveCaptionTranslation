"""Tests for background audio-rate conversion."""

from threading import Event

import numpy as np
import pytest

from app.audio.pipeline import CaptionPipeline
from app.audio.processing import AudioProcessingWorker
from app.core.queues import BoundedAudioFrameQueue
from app.speech.vad import VoiceActivityWorker


def drain_samples(queue: BoundedAudioFrameQueue) -> np.ndarray:
    chunks: list[np.ndarray] = []
    while (frame := queue.get_nowait()) is not None:
        assert frame.sample_rate == 16_000
        chunks.append(frame.samples)
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)


def test_worker_resamples_48khz_audio_to_16khz() -> None:
    source = BoundedAudioFrameQueue(max_seconds=2.0)
    output = BoundedAudioFrameQueue(max_seconds=2.0)
    warnings: list[str] = []
    input_audio = np.sin(
        2 * np.pi * 440 * np.arange(48_000, dtype=np.float32) / 48_000
    )

    for chunk in np.array_split(input_audio, 100):
        source.put(chunk, sample_rate=48_000)

    worker = AudioProcessingWorker(source, output, warnings.append)
    worker.start()
    worker.stop()

    converted = drain_samples(output)
    assert converted.size == pytest.approx(16_000, abs=2)
    assert worker.stats.input_seconds == pytest.approx(1.0)
    assert worker.stats.output_seconds == pytest.approx(1.0, abs=0.001)
    assert warnings == []


def test_worker_passes_through_existing_16khz_audio() -> None:
    source = BoundedAudioFrameQueue()
    output = BoundedAudioFrameQueue()
    samples = np.linspace(-1.0, 1.0, 320, dtype=np.float32)
    source.put(samples, sample_rate=16_000, captured_at=12.5)

    worker = AudioProcessingWorker(source, output, lambda _warning: None)
    worker.start()
    worker.stop()

    frame = output.get_nowait()
    assert frame is not None
    assert frame.captured_at == 12.5
    assert np.array_equal(frame.samples, samples)


@pytest.mark.parametrize("stage", ["processing", "vad"])
def test_last_frame_is_drained_when_an_idle_worker_and_queue_stop_together(stage, monkeypatch):
    source = BoundedAudioFrameQueue()
    waiting, published = Event(), Event()
    read = source.get

    def coordinated_read(timeout=None, **kwargs):
        # With a timed read, let the producer run just after the timeout. A
        # blocking reader must instead let the producer run while it waits.
        if timeout is None:
            waiting.set()
        frame = read(timeout, **kwargs)
        waiting.set()
        assert published.wait(3)
        return frame

    monkeypatch.setattr(source, "get", coordinated_read)
    if stage == "processing":
        worker = AudioProcessingWorker(source, BoundedAudioFrameQueue(), pytest.fail)
    else:
        worker = VoiceActivityWorker(
            source, lambda _: None, pytest.fail, detector_factory=lambda: lambda _: None,
        )
    worker.start()
    try:
        assert waiting.wait(3)
        source.put(np.ones(1_024, dtype=np.float32), 16_000)
    finally:
        source.close()
        published.set()
        worker.stop()
    assert source.stats.queued_frames == 0
    if stage == "processing":
        assert worker.stats.input_frames == 1
    else:
        assert worker.stats.processed_windows == 2


def test_native_queue_drop_keeps_its_position_after_resampling() -> None:
    source = BoundedAudioFrameQueue(max_frames=1)
    output = BoundedAudioFrameQueue()
    native_chunk = np.ones(4_800, dtype=np.float32)
    source.put(native_chunk, sample_rate=48_000)
    assert source.put(native_chunk, sample_rate=48_000) == 1

    processor = AudioProcessingWorker(source, output, lambda _warning: None)
    processor.start()
    processor.stop()

    segments = []
    gaps = []
    vad = VoiceActivityWorker(
        output, lambda _event: None, lambda _warning: None,
        segment_callback=segments.append,
        detector_factory=lambda: lambda _samples: {"start": 0},
        min_segment_seconds=0.0, gap_callback=gaps.append,
    )
    vad.start()
    vad.stop()
    assert [(gap.start_sample, gap.end_sample) for gap in gaps] == [(0, 1_600)]
    assert [(segment.start_sample, segment.end_sample) for segment in segments] == [
        (1_600, 3_200)
    ]


def test_capture_validates_samples_and_keeps_downmix_and_timeline(monkeypatch):
    levels, warnings = [], []
    pipeline = CaptionPipeline(levels.append, warnings.append)
    monkeypatch.setattr("app.audio.pipeline.monotonic", lambda: 10.0)
    pipeline.accept_audio(np.ones((2, 2, 2)), 10)
    pipeline.accept_audio(np.empty((0, 2)), 10)
    pipeline.accept_audio(np.array([[np.nan, 0.0], [np.inf, 0.0]]), 10)
    assert not levels
    assert len(warnings) == 1
    assert pipeline.audio_buffer.stats.dropped_frames == 1

    source = np.array([[2.0, -2.0, 0.0], [2.0, 1.0, 0.0]], dtype=np.float32)
    pipeline.accept_audio(source, 10)
    frame = pipeline.audio_buffer.get_nowait()
    assert frame.sequence == 1
    assert frame.position.offset_seconds == pytest.approx(0.2)
    assert frame.samples.tolist() == pytest.approx([0.0, 2 / 3])
    assert source[0, 0] == 2.0
    assert len(levels) == 1

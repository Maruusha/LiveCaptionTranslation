"""Stream local audio as mono float samples for offline diagnostics."""

from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import av
import numpy as np

from app.speech.vad import VAD_SAMPLE_RATE


def audio_blocks(path: Path, *, seconds: float | None = None) -> Iterator[np.ndarray]:
    remaining = None if seconds is None else int(seconds * VAD_SAMPLE_RATE)
    with av.open(str(path), mode="r") as source:
        if not source.streams.audio:
            raise ValueError("The input has no audio stream.")
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=VAD_SAMPLE_RATE)

        def resampled_frames():
            for frame in source.decode(audio=0):
                yield from resampler.resample(frame)
            yield from resampler.resample(None)

        block_size = VAD_SAMPLE_RATE // 10
        for frame in resampled_frames():
            samples = frame.to_ndarray().reshape(-1)
            for start in range(0, samples.size, block_size):
                if remaining is not None and remaining <= 0:
                    return
                block = samples[start:start + block_size]
                if remaining is not None:
                    block = block[:remaining]
                    remaining -= block.size
                yield block


def read_clip(path: Path, *, limit_seconds: float) -> np.ndarray:
    """Materialize short diagnostic clips and reject long inputs explicitly."""
    try:
        with closing(audio_blocks(path, seconds=limit_seconds + 1)) as source:
            blocks = list(source)
    except (OSError, av.error.FFmpegError) as error:
        raise ValueError(f"Could not decode {path.name}.") from error
    if not blocks:
        raise ValueError("The input contains no decoded audio.")
    if sum(block.size for block in blocks) > int(limit_seconds * VAD_SAMPLE_RATE):
        raise ValueError(f"This diagnostic accepts clips up to {limit_seconds:g} seconds.")
    return np.concatenate(blocks)

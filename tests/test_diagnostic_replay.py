import wave

import numpy as np
import pytest

from app.diagnostics.audio_input import audio_blocks, read_clip
from app.diagnostics.replay import main, word_errors, words


def test_audio_reader_limits_a_stereo_pcm_fixture(tmp_path) -> None:
    path = tmp_path / "fixture.wav"
    with wave.open(str(path), "wb") as destination:
        destination.setnchannels(2)
        destination.setsampwidth(2)
        destination.setframerate(16_000)
        samples = np.full((16_000, 2), 1_000, dtype="<i2")
        destination.writeframes(samples.tobytes())
    blocks = list(audio_blocks(path, seconds=0.25))
    assert sum(block.size for block in blocks) == 4_000
    assert all(block.ndim == 1 and block.dtype == np.float32 for block in blocks)
    with pytest.raises(ValueError, match="accepts clips"):
        read_clip(path, limit_seconds=0.25)


def test_word_error_counts_preserve_accents_and_ignore_case_and_punctuation() -> None:
    assert word_errors(words("L’été arrive bientôt."), words("L'été arrive très bientôt")) == {
        "reference_words": 3, "substitutions": 0, "deletions": 0, "insertions": 1,
        "word_error_rate": 1 / 3,
    }
    unequal = word_errors(words("the red bus stopped"), words("the blue bus"))
    assert unequal["substitutions"] == unequal["deletions"] == 1
    assert unequal["word_error_rate"] == 0.5


def test_replay_never_overwrites_its_audio(tmp_path) -> None:
    path = tmp_path / "fixture.wav"
    path.write_bytes(b"original audio")
    with pytest.raises(SystemExit) as error:
        main([str(path), "--output", str(path)])
    assert error.value.code == 2
    assert path.read_bytes() == b"original audio"

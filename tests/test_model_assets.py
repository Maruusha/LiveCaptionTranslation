from dataclasses import replace
import sys
from types import SimpleNamespace

import pytest

from app.core.model_assets import ModelAssets, WHISPER
from app.diagnostics import preflight
from app.speech import recognition


def test_whisper_requires_a_local_tokenizer_before_loading_model(tmp_path, monkeypatch):
    assets = replace(WHISPER, directory=tmp_path)
    monkeypatch.setattr(recognition, "WHISPER", assets)
    for name in ("config.json", "model.bin", "vocabulary.txt"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    loads = []
    monkeypatch.setitem(
        sys.modules, "faster_whisper",
        SimpleNamespace(WhisperModel=lambda *args, **kwargs: loads.append((args, kwargs))),
    )

    with pytest.raises(recognition.RecognitionError, match="tokenizer.json"):
        recognition.create_faster_whisper_model()
    (tmp_path / "tokenizer.json").write_text("[]", encoding="utf-8")
    with pytest.raises(recognition.RecognitionError, match="Invalid tokenizer.json"):
        recognition.create_faster_whisper_model()
    assert loads == []

    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    recognition.create_faster_whisper_model()
    assert loads == [((str(tmp_path),), {
        "device": "cpu", "compute_type": "int8", "cpu_threads": 4,
        "num_workers": 1, "local_files_only": True,
    })]


def test_preflight_separates_optional_checksum_failures_and_required_files(
    tmp_path, monkeypatch, capsys,
):
    required = ModelAssets("Test speech", tmp_path, ("whisper.bin",))
    optional = ModelAssets(
        "Test speaker", tmp_path, ("speaker.onnx",),
        checksums=(("speaker.onnx", "0" * 64),),
    )
    (tmp_path / "speaker.onnx").write_bytes(b"fixture")
    monkeypatch.setattr(preflight, "WHISPER", required)
    monkeypatch.setattr(preflight, "TRANSLATION_MODELS", {})
    monkeypatch.setattr(preflight, "silero_assets", lambda: ModelAssets("VAD", tmp_path, ()))
    monkeypatch.setattr(preflight, "SPEAKER_EMBEDDING", optional)
    monkeypatch.setattr(preflight, "SPEAKER_SEGMENTATION", ModelAssets("Offline", tmp_path, ()))

    assert preflight.main(["--verify-checksums"]) == 1
    output = capsys.readouterr().out
    assert "Required - Test speech" in output
    assert "Optional - Test speaker" in output
    assert "SHA-256 mismatch for speaker.onnx" in output

    (tmp_path / "whisper.bin").write_bytes(b"fixture")
    assert preflight.main(["--verify-checksums"]) == 0
    assert preflight.main([]) == 0
    assert "OK - Test speaker" in capsys.readouterr().out

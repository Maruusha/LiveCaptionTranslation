"""Local model locations and lightweight checks shared by loaders and preflight."""

from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path

from app.core.paths import models_directory


MODEL_ROOT = models_directory()


@dataclass(frozen=True, slots=True)
class ModelAssets:
    name: str
    directory: Path
    files: tuple[str, ...]
    vocabulary_options: tuple[tuple[str, ...], ...] = ()
    json_objects: tuple[str, ...] = ()
    checksums: tuple[tuple[str, str], ...] = ()

    def problems(self, *, verify_checksums: bool = False) -> list[str]:
        problems = []
        present = set()
        names = set(self.files).union(*self.vocabulary_options)
        for name in sorted(names):
            path = self.directory / name
            try:
                if path.is_file() and path.stat().st_size:
                    present.add(name)
            except OSError as error:
                problems.append(f"Could not inspect {name}: {error}")
        for name in self.files:
            if name not in present:
                problems.append(f"Missing or empty {name}")
        if self.vocabulary_options and not any(
            present.issuperset(option) for option in self.vocabulary_options
        ):
            expected = " or ".join(" and ".join(option) for option in self.vocabulary_options)
            problems.append(f"Missing vocabulary files ({expected})")
        for name in self.json_objects:
            if name not in present:
                continue
            try:
                contents = json.loads((self.directory / name).read_text(encoding="utf-8"))
                if not isinstance(contents, dict):
                    raise ValueError("expected a JSON object")
            except (OSError, ValueError, RecursionError) as error:
                problems.append(f"Invalid {name}: {error}")
        if verify_checksums:
            for name, expected in self.checksums:
                if name not in present:
                    continue
                try:
                    with (self.directory / name).open("rb") as model:
                        if file_digest(model, "sha256").hexdigest() != expected:
                            problems.append(f"SHA-256 mismatch for {name}")
                except OSError as error:
                    problems.append(f"Could not read {name}: {error}")
        return problems

    def require(self) -> None:
        problems = self.problems()
        if problems:
            raise ValueError(f"{self.name} in {self.directory}: " + "; ".join(problems))


WHISPER = ModelAssets(
    "Whisper small", MODEL_ROOT / "speech" / "faster-whisper-small",
    ("config.json", "model.bin", "tokenizer.json"),
    (("vocabulary.txt",), ("vocabulary.json",)), ("config.json", "tokenizer.json"),
)

TRANSLATION_MODELS = {
    (source, target): ModelAssets(
        f"OPUS-MT {source.upper()} to {target.upper()}",
        MODEL_ROOT / "translation" / f"opus-mt-{source}-{target}-ct2-int8",
        ("config.json", "model.bin", "source.spm", "target.spm"),
        (
            ("shared_vocabulary.json",),
            ("shared_vocabulary.txt",),
            ("source_vocabulary.json", "target_vocabulary.json"),
            ("source_vocabulary.txt", "target_vocabulary.txt"),
        ),
        ("config.json",),
    )
    for source, target in (("en", "fr"), ("fr", "en"))
}

SPEAKER_EMBEDDING = ModelAssets(
    "TitaNet small", MODEL_ROOT / "speakers", ("nemo_en_titanet_small.onnx",),
    checksums=((
        "nemo_en_titanet_small.onnx",
        "ad4a1802485d8b34c722d2a9d04249662f2ece5d28a7a039063ca22f515a789e",
    ),),
)

SPEAKER_SEGMENTATION = ModelAssets(
    "Pyannote segmentation", MODEL_ROOT / "speakers" / "sherpa-onnx-pyannote-segmentation-3-0",
    ("model.int8.onnx",),
    checksums=((
        "model.int8.onnx",
        "d582f4b4c6b48205de7e0643c57df0df5615a3c176189be3fc461e9d18827b5d",
    ),),
)

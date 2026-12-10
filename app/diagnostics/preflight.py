"""Check local model assets without opening devices, settings or history."""

import argparse
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

from app.core.model_assets import (
    ModelAssets, SPEAKER_EMBEDDING, SPEAKER_SEGMENTATION, TRANSLATION_MODELS, WHISPER,
)


def silero_assets() -> ModelAssets:
    directory = Path(distribution("silero-vad").locate_file("silero_vad/data"))
    return ModelAssets("Silero VAD", directory, ("silero_vad.onnx",))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-checksums", action="store_true", help="Verify recorded speaker model hashes.")
    args = parser.parse_args(argv)
    required = [WHISPER, *TRANSLATION_MODELS.values()]
    failed = False
    try:
        required.insert(1, silero_assets())
    except PackageNotFoundError:
        print("Required - Silero VAD: install silero-vad from requirements.txt")
        failed = True
    for assets in (*required, SPEAKER_EMBEDDING, SPEAKER_SEGMENTATION):
        problems = assets.problems(verify_checksums=args.verify_checksums)
        if problems:
            is_required = assets in required
            failed = failed or is_required
            category = "Required" if is_required else "Optional"
            print(f"{category} - {assets.name} ({assets.directory})")
            for problem in problems:
                print(f"  {problem}")
        else:
            print(f"OK - {assets.name} ({assets.directory})")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())

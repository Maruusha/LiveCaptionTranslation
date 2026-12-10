"""Replay a local audio file through the real caption pipeline and report metrics."""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import closing
from dataclasses import asdict
from hashlib import file_digest
import json
from math import isfinite
import os
from pathlib import Path
import re
from threading import Event, Lock
from time import monotonic, sleep
import unicodedata

import av

from app import APP_VERSION
from app.audio.pipeline import CaptionPipeline, OriginalCaption
from app.core.performance import MAX_LATENCY_SAMPLES, summarize_timings
from app.diagnostics.audio_input import audio_blocks
from app.speech.recognition import DEFAULT_WHISPER_THREADS, WHISPER_THREAD_OPTIONS
from app.speech.vad import VAD_SAMPLE_RATE
from app.translation.translator import TranslationResult


MAX_REFERENCE_WORDS = 2_000
MAX_REFERENCE_BYTES = 64 * 1024
WORD_PATTERN = re.compile(r"[^\W_]+(?:'[^\W_]+)*", re.UNICODE)


def words(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return WORD_PATTERN.findall(normalized)


def word_errors(reference: list[str], predicted: list[str]) -> dict[str, int | float]:
    if not reference or max(len(reference), len(predicted)) > MAX_REFERENCE_WORDS:
        raise ValueError(f"Accuracy scoring requires a reference and at most {MAX_REFERENCE_WORDS} words per transcript.")
    previous = [(index, 0, 0, index) for index in range(len(predicted) + 1)]
    for row, expected in enumerate(reference, 1):
        current = [(row, 0, row, 0)]
        for column, actual in enumerate(predicted, 1):
            if expected == actual:
                current.append(previous[column - 1])
                continue
            substitute, delete, insert = previous[column - 1], previous[column], current[-1]
            # Keep substitution, then deletion, as the tie-break order.
            if substitute[0] <= delete[0] and substitute[0] <= insert[0]:
                dist, subs, deletions, insertions = substitute
                current.append((dist + 1, subs + 1, deletions, insertions))
            elif delete[0] <= insert[0]:
                dist, subs, deletions, insertions = delete
                current.append((dist + 1, subs, deletions + 1, insertions))
            else:
                dist, subs, deletions, insertions = insert
                current.append((dist + 1, subs, deletions, insertions + 1))
        previous = current
    distance, subs, deletions, insertions = previous[-1]
    return {
        "reference_words": len(reference), "substitutions": subs, "deletions": deletions,
        "insertions": insertions, "word_error_rate": distance / len(reference),
    }


def replay_clip(
    audio: Path, *, seconds: float | None = None, language: str | None = None,
    chunk_seconds: float = 10.0, vad_threshold: float = 0.5,
    threads: int = DEFAULT_WHISPER_THREADS, reference: list[str] | None = None,
) -> dict:
    """Pace decoded audio like live capture and measure result delivery, without a UI or history database."""
    lock = Lock()
    original_times: dict[str, float] = {}
    caption_delays: deque[float] = deque(maxlen=MAX_LATENCY_SAMPLES)
    translation_delays: deque[float] = deque(maxlen=MAX_LATENCY_SAMPLES)
    transcript: list[tuple[int, list[str]]] = []
    transcript_words = 0

    def original(caption: OriginalCaption) -> None:
        nonlocal transcript_words
        result = caption.recognition
        key, end = result.live_chunk_key, result.speech_ended_monotonic
        if key is None or end is None or result.skipped or result.error or not result.text:
            return
        now = monotonic()
        with lock:
            original_times[key] = now
            if len(original_times) > MAX_LATENCY_SAMPLES:
                del original_times[next(iter(original_times))]
            caption_delays.append(max(0.0, now - end))
            if reference is not None and transcript_words <= MAX_REFERENCE_WORDS:
                text = words(result.text)
                transcript_words += len(text)
                if transcript_words <= MAX_REFERENCE_WORDS:
                    transcript.append((result.start_sample, text))

    def translated(result: TranslationResult) -> None:
        if result.translated_text is None:
            return
        now = monotonic()
        with lock:
            time = original_times.pop(result.recognition.live_chunk_key, None)
            if time is not None:
                translation_delays.append(now - time)

    pipeline = CaptionPipeline(
        level_callback=lambda _level: None, warning_callback=lambda _warning: None,
        speech_event_callback=lambda _event: None, caption_callback=translated,
        recognition_language=language, max_segment_seconds=chunk_seconds, speech_threshold=vad_threshold,
    )
    pipeline.original_caption_callback = original
    pipeline.recognition_worker.set_cpu_threads(threads)
    peak_queue = 0
    oldest_waiting = 0.0
    sent = 0
    started = monotonic()
    try:
        pipeline.prepare(Event())
        origin = monotonic()
        pipeline.begin_capture()
        with closing(audio_blocks(audio, seconds=seconds)) as blocks:
            for block in blocks:
                captured_at = origin + sent / VAD_SAMPLE_RATE
                sent += block.size
                sleep(max(0.0, origin + sent / VAD_SAMPLE_RATE - monotonic()))
                pipeline.accept_audio(block, VAD_SAMPLE_RATE, captured_at=captured_at)
                stats = pipeline.recognition_stats
                peak_queue = max(peak_queue, stats.queued_segments)
                oldest_waiting = max(oldest_waiting, stats.oldest_waiting_seconds)
                if pipeline.fatal_failure is not None:
                    raise RuntimeError(pipeline.fatal_failure.summary)
    except KeyboardInterrupt:
        pipeline.cancel_pending_captions()
        raise
    finally:
        finishing = monotonic()
        stop_error = pipeline.stop()
    finished = monotonic()
    if stop_error is not None or pipeline.fatal_failure is not None:
        raise RuntimeError("The local caption workers did not finish cleanly.") from stop_error
    if not sent:
        raise ValueError("The input contains no decoded audio.")

    report = pipeline.performance_report
    recognition = pipeline.recognition_stats
    translation = pipeline.translation_stats
    capture_drop, processed_drop = pipeline.audio_drop_seconds
    resources = asdict(report)
    cpu_percent = resources.pop("average_cpu_percent")
    resources["logical_cpu_count"] = os.cpu_count() or 1
    resources["average_core_equivalent_cpu_percent"] = cpu_percent
    resources["average_app_cpu_percent"] = cpu_percent / resources["logical_cpu_count"]
    result = {
        "audio_seconds": sent / VAD_SAMPLE_RATE,
        "elapsed_seconds": finished - started,
        "drain_seconds": finished - finishing,
        "speech_end_to_original_delivery": summarize_timings(caption_delays),
        "original_to_translation_delivery": summarize_timings(translation_delays),
        "peak_sampled_recognition_queue": peak_queue,
        "oldest_sampled_waiting_seconds": oldest_waiting,
        "capture_audio_dropped_seconds": capture_drop,
        "processed_audio_dropped_seconds": processed_drop,
        "app_resources": resources,
        "recognition": asdict(recognition),
        "translation": asdict(translation),
    }
    if reference is not None:
        if transcript_words > MAX_REFERENCE_WORDS:
            raise ValueError("The recognized transcript exceeds the accuracy scoring limit. Use a shorter clip.")
        predicted = [word for _, caption in sorted(transcript) for word in caption]
        result["accuracy"] = word_errors(reference, predicted)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--seconds", type=float, help="Replay only the first N seconds")
    parser.add_argument("--language", choices=("auto", "en", "fr"), default="auto")
    parser.add_argument("--chunk-seconds", type=float, default=10.0)
    parser.add_argument("--vad-threshold", type=float, default=0.5)
    parser.add_argument("--threads", type=int, choices=WHISPER_THREAD_OPTIONS, default=DEFAULT_WHISPER_THREADS)
    parser.add_argument("--reference", type=Path, help="Verified UTF-8 transcript of the selected audio")
    parser.add_argument("--source-label", help="Source of the audio fixture")
    parser.add_argument("--license", help="License of the audio fixture")
    parser.add_argument("--output", type=Path, help="Write JSON to a new file")
    args = parser.parse_args(argv)
    if args.seconds is not None and (not isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds must be positive and finite")
    if not 5 <= args.chunk_seconds <= 60 or not 0 < args.vad_threshold < 1:
        parser.error("--chunk-seconds must be 5 to 60 and --vad-threshold must be between 0 and 1")
    if args.output is not None and args.output.exists():
        parser.error("the output already exists; choose a new file")
    try:
        with args.audio.open("rb") as source:
            sha256 = file_digest(source, "sha256").hexdigest()
        reference = None
        if args.reference is not None:
            with args.reference.open("rb") as source:
                reference_bytes = source.read(MAX_REFERENCE_BYTES + 1)
            if len(reference_bytes) > MAX_REFERENCE_BYTES:
                raise ValueError("The reference is too large. Use a shorter transcript.")
            reference = words(reference_bytes.decode("utf-8-sig"))
            if not 0 < len(reference) <= MAX_REFERENCE_WORDS:
                raise ValueError(f"The reference must contain 1 to {MAX_REFERENCE_WORDS} words.")
        metrics = replay_clip(
            args.audio, seconds=args.seconds, language=None if args.language == "auto" else args.language,
            chunk_seconds=args.chunk_seconds, vad_threshold=args.vad_threshold, threads=args.threads, reference=reference,
        )
        report = json.dumps({
            "app_version": APP_VERSION,
            "fixture": {"name": args.audio.name, "sha256": sha256, "source": args.source_label, "license": args.license},
            "settings": {"language": args.language, "limit_seconds": args.seconds, "chunk_seconds": args.chunk_seconds,
                         "vad_threshold": args.vad_threshold, "whisper_threads": args.threads},
            "metrics": metrics,
        }, indent=2)
        if args.output is None:
            print(report)
        else:
            with args.output.open("x", encoding="utf-8") as destination:
                destination.write(report + "\n")
    except (OSError, ValueError, RuntimeError, av.error.FFmpegError) as error:
        parser.exit(1, f"Replay failed. {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Replay cancelled.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

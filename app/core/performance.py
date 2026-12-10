"""Small process-performance measurements for stage checks."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
import ctypes
from ctypes import wintypes
from dataclasses import dataclass, field
from functools import cache
from math import ceil
import os
import sys
from threading import Lock
from time import monotonic, process_time
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from app.speech.recognition import RecognitionStats
    from app.translation.translator import TranslationStats


MAX_CHART_SAMPLES = 900
CHART_HISTORY_SECONDS = 15 * 60
MAX_LATENCY_SAMPLES = 512


class TimingSummary(TypedDict):
    samples: int
    median_seconds: float
    p95_seconds: float


def summarize_timings(values: Iterable[float]) -> TimingSummary | None:
    ordered = sorted(values)
    if not ordered:
        return None
    count = len(ordered)
    middle = count // 2
    median = ordered[middle] if count % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    return TimingSummary(samples=count, median_seconds=median, p95_seconds=ordered[ceil(0.95 * count) - 1])


@dataclass(frozen=True, slots=True)
class ProcessSnapshot:
    """One point-in-time view of this application's resource use."""

    measured_at: float
    cpu_seconds: float
    memory_bytes: int | None
    peak_memory_bytes: int | None


@dataclass(frozen=True, slots=True)
class PerformanceReport:
    """Resource changes measured between two snapshots."""

    elapsed_seconds: float
    average_cpu_percent: float
    memory_start_bytes: int | None
    memory_end_bytes: int | None
    peak_memory_bytes: int | None

    @property
    def memory_change_bytes(self) -> int | None:
        if self.memory_start_bytes is None or self.memory_end_bytes is None:
            return None
        return self.memory_end_bytes - self.memory_start_bytes


@dataclass(frozen=True, slots=True)
class PerformanceSample:
    elapsed_seconds: float
    app_cpu_percent: float
    ram_bytes: int | None
    captions_waiting: int
    translations_waiting: int


@dataclass(frozen=True, slots=True)
class PerformanceSummary:
    elapsed_seconds: float
    average_app_cpu_percent: float
    peak_sampled_ram_bytes: int | None
    peak_captions_waiting: int
    peak_translations_waiting: int
    captions_completed: int
    captions_failed_or_skipped: int
    older_captions_waiting: int
    translations_completed: int
    translations_failed: int
    translations_unsupported: int
    translations_deferred: int
    recognition_seconds: float
    translation_seconds: float
    capture_audio_dropped_seconds: float | None
    processed_audio_dropped_seconds: float | None
    phase_seconds: dict[str, float] = field(default_factory=dict)
    timings: dict[str, TimingSummary] = field(default_factory=dict)
    recognition_model_load_seconds: float | None = None
    oldest_waiting_peak_seconds: float | None = None
    recognition_overload_skips: int | None = None
    recognition_cancelled: int | None = None
    recognition_engine_errors: int | None = None
    speaker_work_shed: int | None = None
    translation_work_deferred: int | None = None
    translations_cancelled: int | None = None
    unknown_speakers: int | None = None


@dataclass(slots=True)
class _CaptionTiming:
    speech_ended_at: float
    saved_at: float
    original_applied_at: float | None = None
    translated: bool = False


class CaptureMetrics:
    """Keep chart samples and whole-recording totals on the session caller's thread."""

    def __init__(self, *, clock=monotonic) -> None:
        self.samples: deque[PerformanceSample] = deque(maxlen=MAX_CHART_SAMPLES)
        self.summary: PerformanceSummary | None = None
        self.active_captions = self.active_translations = 0
        self._logical_cpus = os.cpu_count() or 1
        self._last_cpu_time_percent_seconds = 0.0
        self._clock = clock
        self._phase: str | None = None
        self._phase_started: float = 0.0
        self._phases: dict[str, float] = {}
        self._timing_lock = Lock()
        self._caption_times: dict[int, _CaptionTiming] = {}
        self._timings: dict[str, deque[float]] = {}
        self._timings_changed = False

    def set_phase(self, phase: str | None) -> None:
        if self._phase == phase:
            return
        now = self._clock()
        self._phases = self._phase_totals(now)
        self._phase, self._phase_started = phase, now

    def _phase_totals(self, now: float) -> dict[str, float]:
        phases = self._phases.copy()
        if self._phase is not None:
            phases[self._phase] = phases.get(self._phase, 0.0) + max(0.0, now - self._phase_started)
        return phases

    def register_caption(
        self, message_id: int, speech_ended_at: float, *,
        whisper_started_at: float | None = None, save_seconds: float | None = None,
    ) -> None:
        with self._timing_lock:
            if message_id in self._caption_times:
                return
            if len(self._caption_times) >= MAX_LATENCY_SAMPLES:
                del self._caption_times[next(iter(self._caption_times))]
            self._caption_times[message_id] = _CaptionTiming(speech_ended_at, self._clock())
            if whisper_started_at is not None:
                self._add_timing("before_whisper", whisper_started_at - speech_ended_at)
            if save_seconds is not None:
                self._add_timing("original_save", save_seconds)

    def mark_chat_update(self, message_id: int, *, translated: bool) -> None:
        now = self._clock()
        with self._timing_lock:
            timing = self._caption_times.get(message_id)
            if timing is None:
                return
            if timing.original_applied_at is None:
                timing.original_applied_at = now
                self._add_timing("speech_to_chat", now - timing.speech_ended_at)
                self._add_timing("save_to_chat", now - timing.saved_at)
            if translated and not timing.translated:
                timing.translated = True
                self._add_timing("chat_to_translation", now - timing.original_applied_at)

    def _add_timing(self, name: str, duration: float) -> None:
        samples = self._timings.get(name)
        if samples is None:
            samples = self._timings[name] = deque(maxlen=MAX_LATENCY_SAMPLES)
        samples.append(max(0.0, duration))
        self._timings_changed = True

    def record(
        self,
        report: PerformanceReport,
        recognition: RecognitionStats | None,
        translation: TranslationStats | None,
        audio_dropped_seconds: tuple[float | None, float | None],
        speaker_work_shed: int | None = None,
        unknown_speakers: int | None = None,
    ) -> None:
        previous = self.samples[-1] if self.samples else None
        elapsed = report.elapsed_seconds
        if previous is not None and elapsed < previous.elapsed_seconds:
            return
        running_average = report.average_cpu_percent / self._logical_cpus
        cpu_time_percent_seconds = running_average * elapsed
        interval = elapsed - previous.elapsed_seconds if previous is not None else elapsed
        if interval > 0:
            app_cpu = max(0.0, (cpu_time_percent_seconds - self._last_cpu_time_percent_seconds) / interval)
        else:
            app_cpu = previous.app_cpu_percent if previous is not None else running_average
        self._last_cpu_time_percent_seconds = cpu_time_percent_seconds
        sample = PerformanceSample(
            elapsed, app_cpu, report.memory_end_bytes,
            recognition.queued_segments if recognition is not None else 0,
            translation.queued_captions if translation is not None else 0,
        )
        if previous is not None and interval == 0:
            self.samples[-1] = sample
        else:
            self.samples.append(sample)
        while self.samples[0].elapsed_seconds < elapsed - CHART_HISTORY_SECONDS:
            self.samples.popleft()

        old = self.summary
        ram = report.memory_end_bytes
        if old is not None and old.peak_sampled_ram_bytes is not None:
            ram = max(old.peak_sampled_ram_bytes, ram or 0)
        self.active_captions = recognition.active_segments if recognition is not None else 0
        self.active_translations = translation.active_captions if translation is not None else 0
        age = getattr(recognition, "oldest_waiting_seconds", None)
        if old is not None and old.oldest_waiting_peak_seconds is not None:
            age = max(age or 0.0, old.oldest_waiting_peak_seconds)
        with self._timing_lock:
            if self._timings_changed:
                # All timing queues contain at least one observation.
                timings = {name: summary for name, values in self._timings.items()
                           if (summary := summarize_timings(values)) is not None}
                self._timings_changed = False
            else:
                timings = old.timings if old else {}
        self.summary = PerformanceSummary(
            elapsed_seconds=elapsed,
            average_app_cpu_percent=running_average,
            peak_sampled_ram_bytes=ram,
            peak_captions_waiting=max(sample.captions_waiting, old.peak_captions_waiting if old else 0),
            peak_translations_waiting=max(sample.translations_waiting, old.peak_translations_waiting if old else 0),
            captions_completed=recognition.completed_segments if recognition is not None else 0,
            captions_failed_or_skipped=recognition.failed_segments if recognition is not None else 0,
            older_captions_waiting=getattr(recognition, "deferred_segments", 0),
            translations_completed=translation.completed_captions if translation is not None else 0,
            translations_failed=translation.failed_captions if translation is not None else 0,
            translations_unsupported=translation.unsupported_captions if translation is not None else 0,
            translations_deferred=translation.deferred_captions if translation is not None else 0,
            recognition_seconds=recognition.processing_seconds if recognition is not None else 0.0,
            translation_seconds=translation.processing_seconds if translation is not None else 0.0,
            capture_audio_dropped_seconds=audio_dropped_seconds[0],
            processed_audio_dropped_seconds=audio_dropped_seconds[1],
            phase_seconds=self._phase_totals(self._clock()),
            timings=timings,
            recognition_model_load_seconds=getattr(recognition, "model_load_seconds", None),
            oldest_waiting_peak_seconds=age,
            recognition_overload_skips=getattr(recognition, "overload_skips", None),
            recognition_cancelled=getattr(recognition, "cancelled_segments", None),
            recognition_engine_errors=getattr(recognition, "engine_errors", None),
            speaker_work_shed=speaker_work_shed,
            translation_work_deferred=getattr(translation, "priority_deferred_captions", None),
            translations_cancelled=getattr(translation, "cancelled_captions", None),
            unknown_speakers=unknown_speakers,
        )


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


@cache
def _windows_memory_api():
    """Configure the Windows process-memory calls once per application run."""
    if sys.platform != "win32":
        return None

    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        get_process_memory_info = kernel32.K32GetProcessMemoryInfo
        get_process_memory_info.argtypes = (
            wintypes.HANDLE,
            ctypes.POINTER(_ProcessMemoryCounters),
            wintypes.DWORD,
        )
        get_process_memory_info.restype = wintypes.BOOL
    except (AttributeError, OSError):
        return None
    return kernel32.GetCurrentProcess, get_process_memory_info


def _windows_memory_usage() -> tuple[int | None, int | None]:
    memory_api = _windows_memory_api()
    if memory_api is None:
        return None, None
    get_current_process, get_process_memory_info = memory_api

    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    succeeded = get_process_memory_info(
        get_current_process(),
        ctypes.byref(counters),
        counters.cb,
    )
    if not succeeded:
        return None, None
    return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)


def take_process_snapshot() -> ProcessSnapshot:
    """Measure wall time, process CPU time, and Windows working-set memory."""
    memory_bytes, peak_memory_bytes = _windows_memory_usage()
    return ProcessSnapshot(
        measured_at=monotonic(),
        cpu_seconds=process_time(),
        memory_bytes=memory_bytes,
        peak_memory_bytes=peak_memory_bytes,
    )


def build_performance_report(
    start: ProcessSnapshot,
    end: ProcessSnapshot,
) -> PerformanceReport:
    """Summarize application resource use between two snapshots."""
    elapsed_seconds = max(0.0, end.measured_at - start.measured_at)
    cpu_seconds = max(0.0, end.cpu_seconds - start.cpu_seconds)
    average_cpu_percent = (
        cpu_seconds / elapsed_seconds * 100.0 if elapsed_seconds > 0.0 else 0.0
    )
    return PerformanceReport(
        elapsed_seconds=elapsed_seconds,
        average_cpu_percent=average_cpu_percent,
        memory_start_bytes=start.memory_bytes,
        memory_end_bytes=end.memory_bytes,
        peak_memory_bytes=end.peak_memory_bytes,
    )


def format_mebibytes(byte_count: int | None) -> str:
    """Format a byte count for a compact diagnostic log entry."""
    if byte_count is None:
        return "unavailable"
    return f"{byte_count / (1024 * 1024):.1f} MiB"

"""Small process-performance measurements for stage checks."""

from __future__ import annotations

from collections import deque
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from functools import cache
import os
import sys
from time import monotonic, process_time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.speech.recognition import RecognitionStats
    from app.translation.translator import TranslationStats


MAX_CHART_SAMPLES = 900
CHART_HISTORY_SECONDS = 15 * 60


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


class CaptureMetrics:
    """Keep chart samples and whole-recording totals on the session caller's thread."""

    def __init__(self) -> None:
        self.samples: deque[PerformanceSample] = deque(maxlen=MAX_CHART_SAMPLES)
        self.summary: PerformanceSummary | None = None
        self.active_captions = self.active_translations = 0
        self._logical_cpus = os.cpu_count() or 1
        self._last_cpu_time_percent_seconds = 0.0

    def record(
        self,
        report: PerformanceReport,
        recognition: RecognitionStats | None,
        translation: TranslationStats | None,
        audio_dropped_seconds: tuple[float | None, float | None],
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

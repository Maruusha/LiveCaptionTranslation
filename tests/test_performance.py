import sys

import pytest

from app.core.performance import (
    MAX_CHART_SAMPLES,
    CaptureMetrics,
    PerformanceReport,
    ProcessSnapshot,
    build_performance_report,
    format_mebibytes,
    take_process_snapshot,
)


def test_performance_report_calculates_resource_changes() -> None:
    start = ProcessSnapshot(
        measured_at=10.0,
        cpu_seconds=2.0,
        memory_bytes=100 * 1024 * 1024,
        peak_memory_bytes=110 * 1024 * 1024,
    )
    end = ProcessSnapshot(
        measured_at=20.0,
        cpu_seconds=2.5,
        memory_bytes=104 * 1024 * 1024,
        peak_memory_bytes=120 * 1024 * 1024,
    )

    report = build_performance_report(start, end)

    assert report.elapsed_seconds == 10.0
    assert report.average_cpu_percent == 5.0
    assert report.memory_change_bytes == 4 * 1024 * 1024
    assert format_mebibytes(report.memory_start_bytes) == "100.0 MiB"
    assert format_mebibytes(report.memory_change_bytes) == "4.0 MiB"


def test_unknown_memory_has_clear_log_value() -> None:
    assert format_mebibytes(None) == "unavailable"


def test_capture_metrics_use_interval_cpu_and_keep_peaks_after_samples_expire(monkeypatch) -> None:
    monkeypatch.setattr("app.core.performance.os.cpu_count", lambda: 4)
    metrics = CaptureMetrics()
    metrics.record(PerformanceReport(1, 200, 1, 100, 800), None, None, (0.0, 0.0))
    metrics.record(PerformanceReport(2, 150, 1, 25, 800), None, None, (0.2, 0.1))
    assert [sample.app_cpu_percent for sample in metrics.samples] == [50, 25]
    assert metrics.summary.average_app_cpu_percent == 37.5

    for elapsed in range(3, MAX_CHART_SAMPLES + 3):
        metrics.record(PerformanceReport(elapsed, 150, 1, 25, 800), None, None, (0.2, 0.1))

    assert len(metrics.samples) == MAX_CHART_SAMPLES
    assert metrics.samples[0].elapsed_seconds == 3
    assert metrics.summary.peak_sampled_ram_bytes == 100
    assert metrics.summary.capture_audio_dropped_seconds == 0.2
    metrics.record(PerformanceReport(2_000, 150, 1, None, None), None, None, (0.2, 0.1))
    assert len(metrics.samples) == 1
    assert metrics.samples[-1].ram_bytes is None


def test_capture_metrics_separate_phase_time_save_time_and_chat_updates() -> None:
    now = [1.0]
    metrics = CaptureMetrics(clock=lambda: now[0])
    metrics.set_phase("preparing")
    now[0] = 3.0
    metrics.set_phase("listening")
    now[0] = 6.0
    metrics.register_caption(20, 4.0, whisper_started_at=5.0, save_seconds=0.25)
    now[0] = 7.0
    metrics.mark_chat_update(20, translated=False)
    metrics.set_phase("paused")
    now[0] = 8.0
    metrics.mark_chat_update(20, translated=True)
    metrics.mark_chat_update(20, translated=True)
    metrics.mark_chat_update(99, translated=True)
    now[0] = 10.0
    metrics.set_phase("draining")
    now[0] = 12.0
    metrics.set_phase(None)
    metrics.record(PerformanceReport(11, 40, None, None, None), None, None, (None, None))
    assert metrics.summary.phase_seconds == {"preparing": 2.0, "listening": 4.0, "paused": 3.0, "draining": 2.0}
    assert metrics.summary.timings == {
        "before_whisper": {"samples": 1, "median_seconds": 1.0, "p95_seconds": 1.0},
        "original_save": {"samples": 1, "median_seconds": 0.25, "p95_seconds": 0.25},
        "speech_to_chat": {"samples": 1, "median_seconds": 3.0, "p95_seconds": 3.0},
        "save_to_chat": {"samples": 1, "median_seconds": 1.0, "p95_seconds": 1.0},
        "chat_to_translation": {"samples": 1, "median_seconds": 1.0, "p95_seconds": 1.0},
    }

    previous = metrics.summary
    metrics.register_caption(21, 2.0, save_seconds=0.75)
    metrics.record(PerformanceReport(12, 40, None, None, None), None, None, (None, None))
    assert previous.timings["original_save"]["samples"] == 1
    assert metrics.summary.timings["original_save"] == {
        "samples": 2, "median_seconds": 0.5, "p95_seconds": 0.75,
    }


@pytest.mark.skipif(sys.platform != "win32", reason="Windows process counters")
def test_windows_snapshot_reads_process_memory() -> None:
    snapshot = take_process_snapshot()

    assert snapshot.memory_bytes is not None
    assert snapshot.memory_bytes > 0
    assert snapshot.peak_memory_bytes is not None
    assert snapshot.peak_memory_bytes >= snapshot.memory_bytes

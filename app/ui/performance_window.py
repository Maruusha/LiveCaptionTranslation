"""Modeless charts and summaries for caption processing."""

from collections.abc import Callable, Sequence

from PySide6.QtCharts import QChart, QChartView, QLineSeries, QValueAxis
from PySide6.QtCore import QMargins, QPointF, Qt, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QComboBox, QLabel, QScrollArea, QVBoxLayout, QWidget

from app.core.performance import CaptureMetrics, PerformanceSample, PerformanceSummary, format_mebibytes


class _PerformanceChart(QChartView):
    def __init__(
        self, title: str, lines: dict[str, Callable[[PerformanceSample], float | None]],
        minimum_range: int,
    ) -> None:
        chart = QChart()
        chart.setTitle(title)
        chart.setMargins(QMargins(8, 8, 8, 8))
        chart.legend().setVisible(len(lines) > 1)
        super().__init__(chart)
        self.setMinimumHeight(190)
        self._minimum_range = minimum_range
        self._time = QValueAxis()
        self._time.setTitleText("Recording time (s)")
        self._time.setLabelFormat("%.0f")
        chart.addAxis(self._time, Qt.AlignmentFlag.AlignBottom)
        self._value = QValueAxis()
        self._value.setLabelFormat("%.0f")
        chart.addAxis(self._value, Qt.AlignmentFlag.AlignLeft)
        self._lines = []
        for label, value in lines.items():
            series = QLineSeries()
            series.setName(label)
            chart.addSeries(series)
            series.attachAxis(self._time)
            series.attachAxis(self._value)
            self._lines.append((series, value))
        self.set_samples(())

    def set_samples(self, samples: Sequence[PerformanceSample]) -> None:
        left = samples[0].elapsed_seconds if samples else 0.0
        right = samples[-1].elapsed_seconds if samples else 0.0
        self._time.setRange(left, max(left + 1.0, right))
        peak = 0.0
        for series, value in self._lines:
            points = [
                QPointF(sample.elapsed_seconds, y)
                for sample in samples if (y := value(sample)) is not None
            ]
            series.replace(points)
            series.setPointsVisible(len(points) == 1)
            peak = max(peak, max((point.y() for point in points), default=0.0))
        upper = max(self._minimum_range, peak)
        self._value.setRange(0, upper)
        self._value.setTickCount(min(5, max(2, int(upper) + 1)))


class PerformanceWindow(QWidget):
    closed = Signal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Performance")
        self.resize(690, 790)
        self.source = QComboBox()
        self.source.addItem("Current or latest recording", False)
        self.source.addItem("Selected saved conversation", True)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._charts = (
            _PerformanceChart("App CPU (% of total CPU capacity)", {
                "CPU": lambda sample: sample.app_cpu_percent,
            }, 100),
            _PerformanceChart("App RAM (MiB)", {
                "RAM": lambda sample: sample.ram_bytes / (1024 * 1024) if sample.ram_bytes is not None else None,
            }, 1),
            _PerformanceChart("Work waiting in queues", {
                "Captions": lambda sample: sample.captions_waiting,
                "Translations": lambda sample: sample.translations_waiting,
            }, 4),
        )
        self._chart_panel = QWidget()
        chart_layout = QVBoxLayout(self._chart_panel)
        chart_layout.setContentsMargins(0, 0, 0, 0)
        for chart in self._charts:
            chart_layout.addWidget(chart)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.addWidget(self.summary)
        content_layout.addWidget(self._chart_panel)
        content_layout.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        layout = QVBoxLayout(self)
        layout.addWidget(self.source)
        layout.addWidget(scroll)

    @property
    def viewing_saved(self) -> bool:
        return bool(self.source.currentData())

    def set_live(self, metrics: CaptureMetrics | None, state: str) -> None:
        self._chart_panel.show()
        samples = tuple(metrics.samples) if metrics is not None else ()
        for chart in self._charts:
            chart.set_samples(samples)
        if metrics is None or metrics.summary is None:
            self.summary.setText("No capture measured yet.")
            return
        self.summary.setText(
            f"{state}  ·  Captions processing: {metrics.active_captions}  ·  "
            f"Translations processing: {metrics.active_translations}\n"
            f"{self._format_summary(metrics.summary)}"
        )

    def set_saved(self, message: str, summary: PerformanceSummary | None = None) -> None:
        self._chart_panel.hide()
        self.summary.setText(f"{message}\n{self._format_summary(summary)}" if summary is not None else message)

    @staticmethod
    def _format_summary(summary: PerformanceSummary) -> str:
        duration = int(summary.elapsed_seconds)
        hours, remainder = divmod(duration, 3600)
        minutes, seconds = divmod(remainder, 60)
        capture_drop = summary.capture_audio_dropped_seconds
        processed_drop = summary.processed_audio_dropped_seconds
        translation_failures = summary.translations_failed - (summary.translations_cancelled or 0)
        translation_outcome = (
            f"{translation_failures} failed, {summary.translations_cancelled} cancelled"
            if summary.translations_cancelled is not None else f"{translation_failures} failed or skipped"
        )
        lines = [
            f"Elapsed {hours:02d}:{minutes:02d}:{seconds:02d}  ·  "
            f"Average app CPU {summary.average_app_cpu_percent:.1f}%  ·  "
            f"Peak sampled RAM {format_mebibytes(summary.peak_sampled_ram_bytes)}",
            f"Peak sampled queues: {summary.peak_captions_waiting} captions, "
            f"{summary.peak_translations_waiting} translations",
            f"Captions: {summary.captions_completed} completed, {summary.captions_failed_or_skipped} failed or skipped, "
            f"{summary.older_captions_waiting} older chunks waiting",
            f"Translations: {summary.translations_completed} completed, {translation_outcome}, "
            f"{summary.translations_unsupported} unsupported, {summary.translations_deferred} deferred",
            f"Model processing time: Whisper {summary.recognition_seconds:.2f} s, "
            f"translation {summary.translation_seconds:.2f} s",
            "Dropped audio: capture " + (f"{capture_drop:.3f} s" if capture_drop is not None else "unavailable")
            + ", audio processing " + (f"{processed_drop:.3f} s" if processed_drop is not None else "unavailable"),
        ]
        if summary.phase_seconds:
            phase_names = {
                "preparing": "Preparing", "listening": "Listening", "paused": "Paused", "draining": "Finishing",
            }
            lines.append("Session time · " + "  |  ".join(
                f"{label} {summary.phase_seconds[name]:.1f} s"
                for name, label in phase_names.items() if name in summary.phase_seconds
            ))
        timing_names = {
            "speech_to_chat": "Speech end to chat update",
            "chat_to_translation": "Original to translation update",
            "before_whisper": "Speech end to Whisper start · VAD and queue",
            "original_save": "Save and reload original",
            "save_to_chat": "Saved original to chat update",
        }
        for name, label in timing_names.items():
            if timing := summary.timings.get(name):
                lines.append(
                    f"{label} · median {timing['median_seconds']:.2f} s  |  "
                    f"p95 {timing['p95_seconds']:.2f} s  |  {timing['samples']} samples"
                )
        if summary.recognition_model_load_seconds is not None:
            lines.append(f"Whisper load {summary.recognition_model_load_seconds:.2f} s")
        if summary.oldest_waiting_peak_seconds is not None:
            lines.append(f"Peak sampled age of waiting audio {summary.oldest_waiting_peak_seconds:.2f} s")
        if summary.recognition_overload_skips is not None:
            lines.append(
                f"Caption outcomes · {summary.recognition_overload_skips} overload skips  |  "
                f"{summary.recognition_cancelled} cancelled  |  {summary.recognition_engine_errors} engine errors"
            )
        if summary.speaker_work_shed or summary.translation_work_deferred:
            lines.append(
                f"Caption priority · {summary.speaker_work_shed or 0} speaker checks skipped  |  "
                f"{summary.translation_work_deferred or 0} translations saved for later"
            )
        if summary.unknown_speakers is not None:
            lines.append(f"Unknown speaker results {summary.unknown_speakers}")
        return "\n".join(lines)

    def closeEvent(self, event: QCloseEvent) -> None:
        super().closeEvent(event)
        self.closed.emit()

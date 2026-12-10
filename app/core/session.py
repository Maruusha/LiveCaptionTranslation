"""Coordinate caption sessions and their history on the caller's thread."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from functools import partial
import logging
import sqlite3
from threading import Event, Lock, Thread
from time import monotonic
from uuid import uuid4

import numpy as np

from app.audio.devices import AudioDevice
from app.audio.loopback import OutputAudioDevice
from app.audio.pipeline import (
    CaptionPipeline,
    CaptionSpeakerUpdate,
    CaptureSource,
    CaptureStartCancelled,
    MicrophoneCaptureError,
    OriginalCaption,
)
from app.core.performance import CaptureMetrics, PerformanceReport
from app.core.state import (
    CaptureControls,
    RuntimeState,
    RuntimeStateMachine,
    WorkerFailure,
    WorkerStage,
    notify_worker,
)
from app.history.database import (
    CaptionSpeaker, HistoryDatabase, HistoryEvent, PersonVoiceSignature, local_timestamp,
)
from app.speakers.diarization import person_label
from app.speakers.identification import (
    SPEAKER_MODEL_NAME,
    SPEAKER_MODEL_VERSION,
    SpeakerIdentification,
)
from app.speech.recognition import RecognitionStats
from app.speech.vad import AudioGap, VAD_SAMPLE_RATE
from app.translation.translator import LocalTranslator, TranslationResult, TranslationStats, translation_target


logger = logging.getLogger(__name__)
DEVICE_WAIT_NOTICE_SECONDS = 5.0
WORKER_WAIT_NOTICE_SECONDS = 30.0
MAX_CAPTION_VIEW_EVENTS = 64
MAX_PENDING_HISTORY_WRITES = 64
CAPTION_VIEW_BATCH = 32
CaptionResult = TranslationResult | OriginalCaption | CaptionSpeakerUpdate | AudioGap
CAPTION_UPDATE_KINDS = {"Translation", "Speaker"}


def _capture_time(origin: datetime | None, offset_seconds: float) -> str | None:
    if origin is None:
        return None
    return (origin + timedelta(seconds=offset_seconds)).isoformat(timespec="microseconds")


@dataclass(frozen=True, slots=True)
class ActiveCapture:
    device: AudioDevice | OutputAudioDevice
    monitor: CaptureSource
    performance: CaptureMetrics = field(default_factory=CaptureMetrics, compare=False)
    generation: object = field(default_factory=object, compare=False, kw_only=True)

    @property
    def pipeline(self) -> CaptionPipeline:
        # Injected monitors can provide the processing API directly.
        return getattr(self.monitor, "pipeline", self.monitor)

    @property
    def source(self) -> str:
        return "computer_audio" if isinstance(self.device, OutputAudioDevice) else "microphone"

    @property
    def label(self) -> str:
        return "Computer audio" if isinstance(self.device, OutputAudioDevice) else "Microphone"

    def record_performance(
        self,
        report: PerformanceReport | None,
        recognition: RecognitionStats | None,
        translation: TranslationStats | None,
    ) -> None:
        if report is not None:
            dropped = getattr(self.pipeline, "audio_drop_seconds", (None, None))
            speakers = getattr(self.pipeline, "speaker_identification_stats", None)
            self.performance.record(
                report, recognition, translation, dropped,
                getattr(self.pipeline, "speaker_work_shed", None),
                getattr(speakers, "unknown_segments", None),
            )


@dataclass(slots=True)
class StopRequest:
    close_window: bool = False
    after_stop: Callable[[], None] | None = None
    error: MicrophoneCaptureError | None = None

    def merge(self, request: StopRequest) -> None:
        self.close_window = self.close_window or request.close_window
        self.after_stop = request.after_stop or self.after_stop
        self.error = self.error or request.error


@dataclass(slots=True)
class CaptureStart:
    preferred_language: str | None
    cancelled: Event = field(default_factory=Event)
    error: MicrophoneCaptureError | None = None
    optional_failures: list[WorkerFailure] = field(default_factory=list)
    stop_request: StopRequest = field(default_factory=StopRequest)
    cancelled_at: float | None = None
    wait_notice_shown: bool = False


@dataclass(slots=True)
class CaptureStop:
    origin: RuntimeState
    request: StopRequest
    thread: Thread = field(init=False)
    error: MicrophoneCaptureError | None = None
    started_at: float = field(default_factory=monotonic)
    wait_notice_shown: bool = False


@dataclass(slots=True)
class SavedTranslationRun:
    session_id: int
    cancelled: Event = field(default_factory=Event)
    thread: Thread = field(init=False)


SavedTranslationUpdate = Callable[[int, int, str | None, str, bool], None]
SavedTranslationFinished = Callable[[SavedTranslationRun, int, int, bool], None]


@dataclass(frozen=True, slots=True)
class CapturePreparing:
    capture: ActiveCapture


@dataclass(frozen=True, slots=True)
class CaptureStarted:
    capture: ActiveCapture
    resumed: bool


@dataclass(frozen=True, slots=True)
class CaptureStopping:
    capture: ActiveCapture
    operation: CaptureStop
    pausing: bool


@dataclass(frozen=True, slots=True)
class CaptureEnded:
    capture: ActiveCapture
    operation: CaptureStop
    paused: bool
    session_id: int | None
    error: MicrophoneCaptureError | None
    worker_failure: WorkerFailure | None
    retry_required: bool = False


@dataclass(frozen=True, slots=True)
class SessionNotice:
    status: str | None = None
    device: str | None = None
    controls_changed: bool = False


@dataclass(frozen=True, slots=True)
class CaptionAdded:
    original_text: str
    source_language: str | None
    translated_text: str | None
    target_language: str | None
    speaker: str
    created_at: str
    capture_started_at: str | None
    warning: bool
    message_id: int | None
    translation_state: str
    session_person_id: int | None
    save_key: str | None = None


@dataclass(frozen=True, slots=True)
class CaptionTranslated:
    session_id: int
    message_id: int
    text: str | None
    state: str
    warning: bool


@dataclass(frozen=True, slots=True)
class CaptionSpeakerChanged:
    session_id: int
    message_id: int
    label: str
    session_person_id: int | None


@dataclass(slots=True)
class ChangedMessageIds:
    first: int | None = None
    last: int | None = None
    exact: set[int] | None = field(default_factory=set)

    def add(self, message_id: int) -> None:
        self.first = message_id if self.first is None else min(self.first, message_id)
        self.last = message_id if self.last is None else max(self.last, message_id)
        if self.exact is not None:
            self.exact.add(message_id)
            if len(self.exact) > MAX_CAPTION_VIEW_EVENTS * 2:
                self.exact = None

    def merge(self, other: ChangedMessageIds) -> None:
        if other.exact is not None:
            for message_id in other.exact:
                self.add(message_id)
        elif other.first is not None and other.last is not None:
            self.exact = None
            self.add(other.first)
            self.add(other.last)

    def contains(self, message_id: int) -> bool:
        if self.exact is not None:
            return message_id in self.exact
        return self.first is not None and self.last is not None and self.first <= message_id <= self.last

    def discard_exact(self, ids: set[int]) -> None:
        if self.exact is not None:
            self.exact.difference_update(ids)
            self.first = min(self.exact, default=None)
            self.last = max(self.exact, default=None)


@dataclass(slots=True)
class CaptionHistoryRefresh:
    session_id: int
    changes: ChangedMessageIds = field(default_factory=ChangedMessageIds)
    added: ChangedMessageIds = field(default_factory=ChangedMessageIds)
    has_audio_gaps: bool = False

    def include(self, event: CaptionViewEvent) -> None:
        if isinstance(event, HistoryEvent):
            self.has_audio_gaps = True
            return
        message_id = event.message_id
        if message_id is not None:
            self.changes.add(message_id)
            if isinstance(event, CaptionAdded):
                self.added.add(message_id)


CaptionViewEvent = CaptionAdded | CaptionTranslated | CaptionSpeakerChanged | HistoryEvent


@dataclass(frozen=True, slots=True)
class PendingHistoryWrite:
    save: Callable[[], CaptionViewEvent | None]
    caption: CaptionAdded | None


SessionEvent = (
    CapturePreparing | CaptureStarted | CaptureStopping | CaptureEnded
    | SessionNotice | CaptionViewEvent | CaptionHistoryRefresh
)


class SessionService:
    """Own capture state, worker lifetime, and writes for the active conversation.

    Commands and event delivery use one caller thread. Worker callbacks commit
    results under the write lock and request a handoff for display.
    """

    def __init__(
        self,
        history: HistoryDatabase,
        on_event: Callable[[SessionEvent], None],
        notify_start_finished: Callable[[CaptureStart], None],
        notify_worker_failure: Callable[[CaptureSource, WorkerFailure], None],
        notify_captions_ready: Callable[[], None],
    ) -> None:
        self._history = history
        self._on_event = on_event
        self._notify_start_finished = notify_start_finished
        self._notify_worker_failure = notify_worker_failure
        self._notify_captions_ready = notify_captions_ready
        self._runtime = RuntimeStateMachine()
        self.capture: ActiveCapture | None = None
        self.start_operation: CaptureStart | None = None
        self.stop_operation: CaptureStop | None = None
        self._cleanup_request: StopRequest | None = None
        self.history_session_id: int | None = None
        self.saved_translation: SavedTranslationRun | None = None
        self.history_retry: Thread | None = None
        self._caption_write_lock = Lock()
        self._caption_view_lock = Lock()
        self._pending_history: dict[tuple[int, str, str], PendingHistoryWrite] = {}
        self._lost_history_writes = 0
        self._caption_view_events: deque[CaptionViewEvent] = deque()
        self._caption_refresh: CaptionHistoryRefresh | None = None
        self._caption_notice: str | None = None
        self._caption_save_failed = False
        self._caption_unsaved_omitted = 0
        self._caption_wake_pending = False

    @property
    def state(self) -> RuntimeState:
        return self._runtime.state

    def controls(self, *, device_available: bool) -> CaptureControls:
        return CaptureControls(
            state=self.state,
            owns_capture=self.capture is not None,
            device_available=(
                device_available and self.saved_translation is None and self.history_retry is None
            ),
            cancelling=(
                self.start_operation is not None and self.start_operation.cancelled.is_set()
            ),
            captions_pending=self.state is RuntimeState.PAUSED and self.caption_work_pending(),
        )

    def start(self, capture: ActiveCapture, preferred_language: str | None) -> None:
        if not self.controls(device_available=True).can_start:
            return
        if self.state is RuntimeState.ERROR:
            self._runtime.transition(RuntimeState.IDLE)
        self.capture = capture
        monitor = capture.monitor
        if isinstance(monitor, CaptureSource):
            pipeline = monitor.pipeline
            pipeline.failure_callback = lambda failure: self._notify_worker_failure(monitor, failure)
            deliver_caption = partial(self.queue_caption, generation=capture.generation)
            pipeline.caption_callback = deliver_caption
            pipeline.original_caption_callback = deliver_caption
            pipeline.caption_speaker_callback = deliver_caption
            pipeline.audio_gap_callback = deliver_caption
        self._runtime.transition(RuntimeState.STARTING)
        self._begin_preparation(capture, preferred_language)

    def toggle_pause(self) -> None:
        if self.state is RuntimeState.LIVE:
            self.request_stop(pause=True)
        elif self.state is RuntimeState.PAUSED:
            capture = self.capture
            assert capture is not None
            self._runtime.transition(RuntimeState.RESUMING)
            self._begin_preparation(capture, None)

    def _begin_preparation(
        self, capture: ActiveCapture, preferred_language: str | None
    ) -> None:
        attempt = CaptureStart(preferred_language)
        if self.state is RuntimeState.STARTING:
            capture.performance.set_phase("preparing")
        self.start_operation = attempt
        self._on_event(CapturePreparing(capture))
        thread = Thread(
            target=self._prepare_capture,
            args=(capture.monitor, attempt),
            name="capture-start-worker",
            daemon=True,
        )
        try:
            thread.start()
        except RuntimeError as error:
            attempt.error = MicrophoneCaptureError(str(error))
            self.finish_preparation(attempt)

    def _prepare_capture(
        self, monitor: CaptureSource, attempt: CaptureStart
    ) -> None:
        try:
            if isinstance(monitor, CaptureSource):
                monitor.start(cancel_event=attempt.cancelled, defer_audio=True)
            else:
                monitor.start()
        except MicrophoneCaptureError as error:
            attempt.error = error
        except Exception as error:
            logger.exception("Audio preparation failed")
            attempt.error = MicrophoneCaptureError(f"Audio preparation failed. {error}")
        finally:
            self._notify_start_finished(attempt)

    def finish_preparation(self, attempt: CaptureStart) -> None:
        if self.start_operation is not attempt:
            return
        self.start_operation = None
        capture = self.capture
        assert capture is not None
        monitor = capture.monitor
        resuming = self.state is RuntimeState.RESUMING
        request = attempt.stop_request
        error = request.error or attempt.error
        if isinstance(error, CaptureStartCancelled):
            error = None
        failure = self._fatal_failure(monitor)
        if failure is not None:
            error = MicrophoneCaptureError(failure.description)

        if error is None and not attempt.cancelled.is_set():
            try:
                if resuming:
                    assert self.history_session_id is not None
                    self._history.resume_session(
                        self.history_session_id, occurred_at=self._capture_wall_time(monitor)
                    )
                else:
                    self.history_session_id = self._create_history_session(
                        capture, attempt.preferred_language
                    )
            except (sqlite3.Error, ValueError):
                logger.exception("Conversation history could not be opened for capture")
                error = MicrophoneCaptureError("Local conversation history could not be started.")

        if error is not None or attempt.cancelled.is_set():
            request.error = error
            self.request_stop(request)
            self._on_event(SessionNotice(
                device=str(error) if error else "Releasing prepared audio resources…"
            ))
            return

        self._runtime.transition(RuntimeState.LIVE)
        capture.performance.set_phase("listening")
        logger.info("Capture ready: session=%s, resumed=%s", self.history_session_id, resuming)
        self._on_event(CaptureStarted(capture, resumed=resuming))
        if isinstance(monitor, CaptureSource):
            monitor.enable_audio()
        for failure in attempt.optional_failures:
            self.handle_worker_failure(monitor, failure)
        if resuming:
            logger.info("Caption session resumed")

    def _create_history_session(
        self, capture: ActiveCapture, preferred_language: str | None
    ) -> int:
        title_time = datetime.now().astimezone().strftime("%d %b %Y %H:%M")
        return self._history.create_session(
            title=f"{capture.label} · {title_time}",
            audio_source=capture.source,
            language_mode=preferred_language or "automatic",
            preferred_source_language=preferred_language,
            target_language=translation_target(preferred_language),
        )

    def request_stop(self, request: StopRequest | None = None, *, pause: bool = False) -> None:
        request = request or StopRequest()
        if self.start_operation is not None:
            self.start_operation.stop_request.merge(request)
            if self.start_operation.cancelled_at is None:
                self.start_operation.cancelled_at = monotonic()
                self.start_operation.cancelled.set()
                self._on_event(SessionNotice(
                    status="Cancelling audio preparation…", controls_changed=True
                ))
            return
        if self.stop_operation is not None:
            self.stop_operation.request.merge(request)
            return
        capture = self.capture
        target = RuntimeState.PAUSING if pause else RuntimeState.STOPPING
        if capture is None or not self._runtime.can_transition(target):
            return

        if self._cleanup_request is not None:
            self._cleanup_request.merge(request)
            request = self._cleanup_request
            self._cleanup_request = None
        stop = CaptureStop(self.state, request)
        capture.performance.set_phase("paused" if pause else "draining")
        self._runtime.transition(target)
        stop.thread = Thread(
            target=self._stop_monitor,
            args=(capture.monitor, stop, pause),
            name="microphone-stop-worker",
            daemon=True,
        )
        self.stop_operation = stop
        try:
            stop.thread.start()
        except RuntimeError as error:
            stop.error = MicrophoneCaptureError(f"Could not start audio cleanup. {error}")
            logger.exception("Could not start the audio cleanup worker")
        self._on_event(CaptureStopping(capture, stop, pause))

    @staticmethod
    def _stop_monitor(
        monitor: CaptureSource, stop: CaptureStop, pause: bool
    ) -> None:
        try:
            if pause:
                monitor.pause()
            else:
                monitor.stop()
        except MicrophoneCaptureError as error:
            stop.error = error
            logger.exception("Audio capture did not %s cleanly", "pause" if pause else "stop")
        except Exception as error:
            stop.error = MicrophoneCaptureError(f"Audio cleanup failed. {error}")
            logger.exception("Unexpected error during audio cleanup")

    @property
    def is_waiting_for_stop(self) -> bool:
        return self.stop_operation is not None or (
            self.start_operation is not None and self.start_operation.cancelled_at is not None
        )

    def poll_stop(self) -> None:
        stop = self.stop_operation
        if stop is None:
            start = self.start_operation
            if (
                start is not None
                and start.cancelled_at is not None
                and not start.wait_notice_shown
                and monotonic() - start.cancelled_at >= DEVICE_WAIT_NOTICE_SECONDS
            ):
                start.wait_notice_shown = True
                message = "Still waiting for audio preparation to return before cleanup."
                logger.warning(message)
                self._on_event(SessionNotice(status=message, device=message))
            return
        capture = self.capture
        assert capture is not None
        if stop.thread.is_alive():
            self._report_stop_wait(capture, stop)
            return
        if stop.thread.ident is not None:
            stop.thread.join(timeout=0)
        pausing = self.state is RuntimeState.PAUSING
        request = stop.request
        error = request.error or stop.error
        failure = self._fatal_failure(capture.monitor)
        if failure is not None:
            error = MicrophoneCaptureError(failure.description)

        # Stop joins every worker. Pause only joins capture and VAD.
        self.drain_captions(batch_size=None)
        self.stop_operation = None
        logger.info("Audio %s finished after %.3fs",
                    "pause" if pausing else "stop", monotonic() - stop.started_at)
        session_id = self.history_session_id
        if pausing:
            if error is None and session_id is not None:
                try:
                    self._history.pause_session(
                        session_id, occurred_at=self._capture_wall_time(capture.monitor)
                    )
                except (sqlite3.Error, ValueError):
                    logger.exception("Caption history session could not be paused")
                    error = MicrophoneCaptureError("The session history could not be paused safely.")
            if error is not None:
                # The caption workers still own work after a failed Pause.
                self._runtime.transition(RuntimeState.ERROR)
                request.error = error
                self.request_stop(request)
                return
            self._runtime.transition(RuntimeState.PAUSED)
            self._on_event(CaptureEnded(capture, stop, True, session_id, None, None))
            logger.info("Caption session paused; queued captions continue processing")
            if request.close_window or request.after_stop is not None:
                self.request_stop(request)
            return

        if isinstance(capture.monitor, CaptureSource) and (
            capture.monitor.is_running or capture.pipeline.has_running_workers
        ):
            error = error or MicrophoneCaptureError("Audio resources are still in use.")
            request.error = error
            self._cleanup_request = request
            self._runtime.transition(RuntimeState.ERROR)
            self._on_event(CaptureEnded(
                capture, stop, False, session_id, error, failure, retry_required=True
            ))
            return

        with self._caption_write_lock:
            capture.performance.set_phase(None)
            if session_id is not None:
                status = "incomplete" if error is not None else "completed"
                ended_at = local_timestamp()
                pipeline = capture.pipeline
                capture.record_performance(
                    getattr(pipeline, "performance_report", None),
                    getattr(pipeline, "recognition_stats", None),
                    getattr(pipeline, "translation_stats", None),
                )
                performance = capture.performance.summary
                self._write_history(
                    session_id, "Session finish", "",
                    lambda: self._history.finish_session(
                        session_id, status=status, ended_at=ended_at, performance=performance,
                    ),
                )
            self.history_session_id = None
            self.capture = None
        if session_id is not None:
            self.drain_captions()
        self._runtime.transition(RuntimeState.ERROR if error is not None else RuntimeState.IDLE)
        if failure is not None:
            logger.error("Session ended after a worker failure. %s", failure.description)
        self._on_event(CaptureEnded(capture, stop, False, session_id, error, failure))

    def _report_stop_wait(self, capture: ActiveCapture, stop: CaptureStop) -> None:
        if stop.wait_notice_shown:
            return
        releasing_device = getattr(capture.monitor, "is_releasing_device", False)
        threshold = DEVICE_WAIT_NOTICE_SECONDS if releasing_device else WORKER_WAIT_NOTICE_SECONDS
        if monotonic() - stop.started_at >= threshold:
            stop.wait_notice_shown = True
            message = (
                "Still waiting for Windows to release the audio device."
                if releasing_device else "Still waiting for caption workers to finish."
            )
            logger.warning(message)
            self._on_event(SessionNotice(status=message, device=message))

    def skip_remaining(self) -> bool:
        capture = self.capture
        if capture is None or self.state is not RuntimeState.STOPPING:
            return False
        cancel = getattr(capture.pipeline, "cancel_pending_captions", None)
        count = int(cancel()) if callable(cancel) else 0
        logger.info("User skipped %d queued caption(s) during shutdown", count)
        return True

    def defer_translation(self) -> bool:
        capture = self.capture
        if capture is None or self.state is not RuntimeState.STOPPING:
            return False
        defer = getattr(capture.pipeline, "defer_pending_translations", None)
        if not callable(defer):
            return False
        defer()
        logger.info("User deferred pending translations during shutdown")
        return True

    @staticmethod
    def _fatal_failure(monitor: CaptureSource) -> WorkerFailure | None:
        return monitor.pipeline.fatal_failure if isinstance(monitor, CaptureSource) else None

    @staticmethod
    def _capture_wall_time(monitor: CaptureSource) -> str | None:
        return monitor.pipeline.capture_wall_time() if isinstance(monitor, CaptureSource) else None

    def handle_worker_failure(
        self, monitor: CaptureSource, failure: WorkerFailure
    ) -> None:
        if (
            self.capture is None
            or monitor is not self.capture.monitor
            or self._cleanup_request is not None
        ):
            return
        if self.start_operation is not None:
            if not failure.requires_stop:
                self.start_operation.optional_failures.append(failure)
            return

        fatal_failure = self._fatal_failure(monitor)
        if failure.requires_stop:
            if self.stop_operation is None:
                self.request_stop()
            first_failure = fatal_failure or failure
            self._on_event(SessionNotice(
                status=f"{first_failure.summary}. Finishing accepted captions…",
                device=first_failure.description,
            ))
        else:
            logger.warning("%s", failure.description)
            if failure.stage is WorkerStage.RESULT_DELIVERY:
                self._on_event(SessionNotice(status=failure.description))
                return
            if self.stop_operation is None and fatal_failure is None:
                fallback = (
                    "Original captions are still available."
                    if failure.stage is WorkerStage.TRANSLATION
                    else "Affected captions show Unknown speakers."
                )
                self._on_event(SessionNotice(device=f"{failure.summary}. {fallback}"))

    def check_worker_health(self) -> None:
        capture = self.capture
        if (
            capture is not None
            and isinstance(capture.monitor, CaptureSource)
            and self.state in {RuntimeState.LIVE, RuntimeState.PAUSED}
        ):
            capture.pipeline.check_worker_health(
                capture_active=self.state is RuntimeState.LIVE,
                source_is_active=capture.monitor.is_active,
            )

    def caption_work_pending(self) -> bool:
        """Report queued or active recognition, speaker and translation work."""
        pipeline = self.capture.pipeline if self.capture is not None else None
        if getattr(pipeline, "has_pending_captions", False):
            return True
        for attribute, queued, active in (
            ("recognition_stats", "queued_segments", "active_segments"),
            ("speaker_identification_stats", "queued_segments", "active_segments"),
            ("translation_stats", "queued_captions", "active_captions"),
        ):
            stats = getattr(pipeline, attribute, None)
            if getattr(stats, queued, 0) or getattr(stats, active, 0):
                return True
        return False

    def queue_caption(self, result: CaptionResult, *, generation: object | None = None) -> None:
        """Commit a worker result before handing a display update to the caller."""
        accepted = False
        try:
            with self._caption_write_lock:
                capture = self.capture
                if generation is not None and (
                    capture is None or generation is not capture.generation or self.history_session_id is None
                ):
                    return
                accepted = True
                self._save_caption_result(result)
        finally:
            if accepted:
                self._wake_caption_view()

    def pending_history_counts(self) -> tuple[int, int]:
        with self._caption_view_lock:
            return len(self._pending_history), self._lost_history_writes

    def unsaved_captions(self, session_id: int) -> list[CaptionAdded]:
        with self._caption_view_lock:
            return [
                write.caption
                for (owner, _, _), write in self._pending_history.items()
                if owner == session_id and write.caption is not None
            ]

    def discard_pending_history(self, session_ids: set[int]) -> None:
        with self._caption_write_lock, self._caption_view_lock:
            for key in list(self._pending_history):
                if key[0] in session_ids:
                    del self._pending_history[key]

    def start_history_retry(self, notify_finished: Callable[[int], None]) -> bool:
        pending, _ = self.pending_history_counts()
        if not pending or self.capture is not None or self.history_retry or self.saved_translation:
            return False
        self.history_retry = Thread(
            target=self._retry_history_writes, args=(notify_finished,), name="history-save-retry"
        )
        try:
            self.history_retry.start()
        except RuntimeError:
            logger.exception("Could not start history save retry")
            notify_finished(0)
        return True

    def _retry_history_writes(self, notify_finished: Callable[[int], None]) -> None:
        saved = 0
        try:
            with self._caption_write_lock:
                # Preserve insertion order so an original is stored before its updates.
                for key, write in list(self._pending_history.items()):
                    if self._waits_for_original(key):
                        continue
                    try:
                        write.save()
                    except sqlite3.IntegrityError:
                        logger.exception("History record could not be saved for %s in session %d", key[1], key[0])
                        continue
                    except sqlite3.Error:
                        logger.exception("History retry failed for %s in session %d", key[1], key[0])
                        # The database may still be locked or full. One click is one attempt.
                        break
                    with self._caption_view_lock:
                        del self._pending_history[key]
                    saved += 1
        finally:
            notify_finished(saved)

    def finish_history_retry(self) -> None:
        if self.history_retry is not None and self.history_retry.ident is not None:
            self.history_retry.join()
        self.history_retry = None

    def _waits_for_original(self, key: tuple[int, str, str]) -> bool:
        session_id, kind, chunk_key = key
        return kind in CAPTION_UPDATE_KINDS and (session_id, "Caption", chunk_key) in self._pending_history

    def _write_history(
        self,
        session_id: int,
        kind: str,
        chunk_key: str,
        save: Callable[[], CaptionViewEvent | None],
        *,
        unsaved_caption: CaptionAdded | None = None,
    ) -> None:
        """Commit a write or retain it for retry with its original session ID."""
        key = (session_id, kind, chunk_key)
        if key in self._pending_history:
            return
        if self._waits_for_original(key):
            self._queue_caption_notice("History save pending")
        else:
            try:
                event = save()
            except sqlite3.Error:
                logger.exception("%s could not be saved to local history", kind)
                self._queue_caption_notice(
                    f"{kind} history save failed", save_failed=kind != "Session finish"
                )
            else:
                if event is not None:
                    self._queue_caption_event(event)
                return
        with self._caption_view_lock:
            retained = len(self._pending_history) < MAX_PENDING_HISTORY_WRITES
            if retained:
                self._pending_history[key] = PendingHistoryWrite(save, unsaved_caption)
            else:
                self._lost_history_writes += 1
                logger.error("History retry buffer full. Could not retain %s in session %d", kind, session_id)
        if retained and unsaved_caption is not None:
            self._queue_caption_event(unsaved_caption)

    def _wake_caption_view(self) -> None:
        with self._caption_view_lock:
            if self._caption_wake_pending or not (
                self._caption_view_events or self._caption_refresh is not None
                or self._caption_notice
            ):
                return
            self._caption_wake_pending = True
        try:
            self._notify_captions_ready()
        except Exception:
            with self._caption_view_lock:
                self._caption_wake_pending = False
            logger.exception("Could not notify the caption result consumer")

    def _queue_caption_event(self, event: CaptionViewEvent) -> None:
        unsaved = isinstance(event, CaptionAdded) and event.message_id is None
        with self._caption_view_lock:
            if len(self._caption_view_events) >= MAX_CAPTION_VIEW_EVENTS:
                if self.history_session_id is not None:
                    self._caption_refresh = self._caption_refresh or CaptionHistoryRefresh(
                        self.history_session_id
                    )
                    kept = deque()
                    for item in self._caption_view_events:
                        if isinstance(item, CaptionAdded) and item.message_id is None:
                            kept.append(item)
                        else:
                            self._caption_refresh.include(item)
                    self._caption_view_events = kept
            if unsaved and len(self._caption_view_events) >= MAX_CAPTION_VIEW_EVENTS:
                self._caption_unsaved_omitted += 1
                self._caption_notice = "Caption history save failed"
                logger.error("An unsaved caption exceeded the display recovery buffer")
            elif unsaved or self._caption_refresh is None:
                self._caption_view_events.append(event)
            else:
                self._caption_refresh.include(event)

    def _queue_caption_notice(self, message: str, *, save_failed: bool = False) -> None:
        with self._caption_view_lock:
            if save_failed or not self._caption_save_failed:
                self._caption_notice = message
                self._caption_save_failed = save_failed
        capture = self.capture
        if save_failed and capture is not None and isinstance(capture.monitor, CaptureSource):
            capture.pipeline.report_worker_failure(WorkerFailure(WorkerStage.HISTORY, message))

    def _present_caption_result(self, event: SessionEvent) -> None:
        try:
            self._on_event(event)
        except Exception:
            logger.exception("Could not display a saved caption result")
            notify_worker(
                self._on_event, SessionNotice(status="Caption display failed. Check saved history.")
            )

    def drain_captions(self, *, batch_size: int | None = CAPTION_VIEW_BATCH) -> bool:
        """Display a batch of committed changes on the caller thread."""
        with self._caption_view_lock:
            refresh = self._caption_refresh
            self._caption_refresh = None
            size = len(self._caption_view_events)
            count = size if batch_size is None else min(size, batch_size)
            events = [self._caption_view_events.popleft() for _ in range(count)]
            more = bool(self._caption_view_events)
            self._caption_wake_pending = more
            notice = self._caption_notice
            omitted = self._caption_unsaved_omitted
            self._caption_notice = None
            self._caption_save_failed = False
            self._caption_unsaved_omitted = 0
        if refresh is not None:
            self._present_caption_result(refresh)
        for event in events:
            self._present_caption_result(event)
        if notice is not None:
            if omitted:
                notice += f". {omitted} captions could not be shown live."
            self._present_caption_result(SessionNotice(status=notice))
        return more

    def _save_caption_result(self, result: CaptionResult) -> None:
        if isinstance(result, OriginalCaption):
            recognition = result.recognition
            target = (
                translation_target(recognition.language)
                if recognition.text.strip() and not (recognition.skipped or recognition.error)
                else None
            )
            self._save_live_caption(
                TranslationResult(recognition, None, target, 0.0, speaker=result.speaker),
                translation_state="pending" if target else "none",
            )
        elif isinstance(result, CaptionSpeakerUpdate):
            self._apply_live_speaker(result)
        elif isinstance(result, AudioGap):
            self._record_audio_gap(result)
        else:
            self._save_live_caption(result)

    def _record_audio_gap(self, gap: AudioGap) -> None:
        session_id = self.history_session_id
        if session_id is None:
            return
        start = gap.start_sample / VAD_SAMPLE_RATE
        end = gap.end_sample / VAD_SAMPLE_RATE
        occurred_at = _capture_time(gap.capture_origin, start) or local_timestamp()
        ended_at = _capture_time(gap.capture_origin, end)

        def save() -> HistoryEvent:
            event = self._history.add_audio_gap(session_id, start, end, occurred_at, ended_at)
            logger.info("Audio gap saved at %.3fs through %.3fs", start, end)
            return event

        self._write_history(
            session_id, "Audio gap", f"{gap.start_sample}:{gap.end_sample}", save,
        )

    def _save_live_caption(
        self, result: TranslationResult, *, translation_state: str | None = None
    ) -> None:
        recognition = result.recognition
        if recognition.live_chunk_key is not None and translation_state is None:
            self._apply_live_translation(result)
            return
        if recognition.skipped or recognition.error:
            self._queue_caption_notice("Caption warning")
        elif result.error:
            self._queue_caption_notice("Translation warning")
        session_id = self.history_session_id
        start = recognition.start_sample / VAD_SAMPLE_RATE
        end = recognition.end_sample / VAD_SAMPLE_RATE
        label, speaker = self._caption_speaker(result.speaker)
        caption = CaptionAdded(
            original_text=recognition.text or "[no speech recognized]",
            source_language=recognition.language,
            translated_text=result.translated_text,
            target_language=result.target_language,
            speaker=label,
            created_at=local_timestamp(timespec="microseconds"),
            capture_started_at=_capture_time(recognition.capture_origin, start),
            warning=bool(recognition.skipped or recognition.error or result.error),
            message_id=None,
            translation_state=translation_state or ("complete" if result.translated_text else "none"),
            session_person_id=None,
        )
        if session_id is None:
            self._queue_caption_event(caption)
            return

        key = recognition.live_chunk_key or uuid4().hex
        capture = self.capture

        def save() -> CaptionAdded:
            save_started = monotonic()
            message_id = self._history.add_message(
                session_id=session_id,
                speaker_label=label,
                start_offset_seconds=start,
                end_offset_seconds=end,
                source_language=caption.source_language,
                language_confidence=recognition.language_probability,
                original_text=caption.original_text,
                target_language=caption.target_language,
                translated_text=caption.translated_text,
                warning=caption.warning,
                error_text=recognition.error or result.error,
                created_at=caption.created_at,
                live_chunk_key=key,
                translation_state=caption.translation_state,
                capture_started_at=caption.capture_started_at,
                capture_ended_at=_capture_time(recognition.capture_origin, end),
                speaker=speaker,
                caption_completed_at=recognition.completed_at,
                translation_completed_at=result.completed_at,
            )
            message = self._history.get_message(session_id, message_id)
            if message is None:
                raise sqlite3.DatabaseError("The saved caption could not be read.")
            if (
                capture is not None and self.capture is capture and recognition.speech_ended_monotonic is not None
                and recognition.text and not recognition.error and not recognition.skipped
            ):
                capture.performance.register_caption(
                    message_id, recognition.speech_ended_monotonic,
                    whisper_started_at=recognition.started_monotonic, save_seconds=monotonic() - save_started,
                )
            logger.info(
                "Caption saved: message=%d, source=%s, target=%s, original characters=%d, "
                "recognition=%.3fs, session=%d, chunk=%s",
                message_id, message.source_language or "unknown", message.target_language or "unavailable",
                len(recognition.text), recognition.processing_seconds, session_id, key,
            )
            return CaptionAdded(
                original_text=message.original_text,
                source_language=message.source_language,
                translated_text=message.translated_text,
                target_language=message.target_language,
                speaker=message.speaker_label,
                created_at=message.created_at,
                capture_started_at=message.capture_started_at,
                warning=message.warning,
                message_id=message_id,
                translation_state=message.translation_state,
                session_person_id=message.session_person_id,
            )

        self._write_history(
            session_id, "Caption", key, save, unsaved_caption=replace(caption, save_key=key)
        )

    def _apply_live_translation(self, result: TranslationResult) -> None:
        session_id = self.history_session_id
        key = result.recognition.live_chunk_key
        if (
            session_id is None or key is None or result.target_language is None
            or result.deferred
        ):
            return
        if result.translated_text:
            state = "complete"
        elif result.skipped:
            state = "skipped"
        elif result.error is not None:
            state = "failed"
        else:
            return

        def save() -> CaptionTranslated | None:
            message_id = self._history.live_caption_id(session_id, key)
            if message_id is None:
                return None
            if self._history.update_caption_translation(
                session_id, message_id, state=state,
                translated_text=result.translated_text, error=result.error,
                translation_completed_at=result.completed_at,
            ):
                logger.info(
                    "Caption translation %s: message=%d, target=%s, translation=%.3fs, session=%d, chunk=%s",
                    state, message_id, result.target_language, result.processing_seconds, session_id, key,
                )
                return CaptionTranslated(
                    session_id, message_id, result.translated_text, state, result.error is not None
                )
            # A replay can follow a committed update whose result was never delivered.
            message = self._history.get_message(session_id, message_id)
            if message is None:
                return None
            return CaptionTranslated(
                session_id, message_id, message.translated_text, message.translation_state, message.warning
            )

        self._write_history(session_id, "Translation", key, save)

    def _apply_live_speaker(self, result: CaptionSpeakerUpdate) -> None:
        session_id = self.history_session_id
        if session_id is None:
            return
        label, speaker = self._caption_speaker(result.speaker)

        def save() -> CaptionSpeakerChanged | None:
            message_id = self._history.live_caption_id(session_id, result.chunk_key)
            if message_id is None:
                return None
            message = self._history.update_caption_speaker(session_id, message_id, label, speaker)
            if message is None:
                return None
            logger.debug("Speaker result: session=%d, chunk=%s, message=%d", session_id, result.chunk_key, message_id)
            return CaptionSpeakerChanged(session_id, message_id, message.speaker_label, message.session_person_id)

        self._write_history(session_id, "Speaker", result.chunk_key, save)

    def _caption_speaker(
        self, speaker: SpeakerIdentification | None
    ) -> tuple[str, CaptionSpeaker | None]:
        if speaker is None:
            return (self.capture.label if self.capture is not None else "Speaker"), None
        if speaker.session_speaker_index is None:
            return speaker.label, None
        signature = None
        if speaker.embedding is not None:
            embedding = np.asarray(speaker.embedding, dtype="<f4")
            signature = PersonVoiceSignature(
                embedding.tobytes(), SPEAKER_MODEL_NAME, SPEAKER_MODEL_VERSION,
                embedding.size, speaker.confidence,
            )
        return speaker.label, CaptionSpeaker(
            speaker.label, person_label(speaker.session_speaker_index),
            speaker.remembered_person_id, speaker.confidence, signature,
        )

    def can_translate_saved(self, session_id: int) -> bool:
        return (
            self.capture is None
            and self.saved_translation is None
            and self.history_retry is None
            and self._history.has_pending_translations(session_id)
        )

    def start_saved_translation(
        self,
        session_id: int,
        notify_update: SavedTranslationUpdate,
        notify_finished: SavedTranslationFinished,
    ) -> bool:
        if not self.can_translate_saved(session_id):
            return False
        run = SavedTranslationRun(session_id)
        run.thread = Thread(
            target=self._translate_saved_messages,
            args=(run, notify_update, notify_finished),
            name="saved-caption-translation",
        )
        self.saved_translation = run
        try:
            run.thread.start()
        except RuntimeError:
            logger.exception("Could not start saved caption translation")
            notify_finished(run, 0, 0, True)
        return True

    def _translate_saved_messages(
        self,
        run: SavedTranslationRun,
        notify_update: SavedTranslationUpdate,
        notify_finished: SavedTranslationFinished,
    ) -> None:
        completed = failed = after_id = 0
        database_error = False
        try:
            translator = LocalTranslator()
            while not run.cancelled.is_set():
                messages = self._history.pending_translations(
                    run.session_id, after_id=after_id
                )
                if not messages:
                    break
                for message in messages:
                    if run.cancelled.is_set():
                        break
                    after_id = message.id
                    try:
                        translated = translator.translate(
                            message.original_text,
                            message.source_language,
                            message.target_language or "",
                        )
                    except Exception as error:
                        logger.warning(
                            "Saved caption %d translation failed: %s", message.id, error
                        )
                        translated = None
                        error_text = "Translation failed. You can try again."
                    else:
                        error_text = None
                    state = "failed" if error_text else "complete"
                    if self._history.update_caption_translation(
                        run.session_id,
                        message.id,
                        state=state,
                        translated_text=translated,
                        error=error_text,
                        translation_completed_at=(
                            local_timestamp(timespec="microseconds") if translated else None
                        ),
                    ):
                        completed += int(error_text is None)
                        failed += int(error_text is not None)
                        notify_update(
                            run.session_id, message.id, translated, state, bool(error_text)
                        )
        except Exception:
            logger.exception("Saved caption translation was interrupted")
            database_error = True
        finally:
            notify_finished(run, completed, failed, database_error)

    def finish_saved_translation(self, run: SavedTranslationRun) -> bool:
        if self.saved_translation is not run:
            return False
        if run.thread.ident is not None:
            run.thread.join()
        self.saved_translation = None
        return True

"""Worker notifications and runtime states for one live caption session."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
import logging
from typing import TypeVar


logger = logging.getLogger(__name__)
_Payload = TypeVar("_Payload")


class WorkerStage(StrEnum):
    CAPTURE = "Audio capture"
    AUDIO_PROCESSING = "Audio preparation"
    VAD = "Speech detection"
    RECOGNITION = "Speech recognition"
    TRANSLATION = "Translation"
    SPEAKER = "Speaker detection"
    HISTORY = "Caption history"
    RESULT_DELIVERY = "Caption result delivery"


@dataclass(frozen=True, slots=True)
class WorkerFailure:
    stage: WorkerStage
    detail: str

    @property
    def requires_stop(self) -> bool:
        return self.stage not in {
            WorkerStage.TRANSLATION, WorkerStage.SPEAKER, WorkerStage.RESULT_DELIVERY,
        }

    @property
    def summary(self) -> str:
        return f"{self.stage.value} failed"

    @property
    def description(self) -> str:
        return f"{self.summary}. {self.detail}"


def notify_worker(callback: Callable[[_Payload], None], value: _Payload) -> None:
    """Keep an observer failure from interrupting processing or cleanup."""
    try:
        callback(value)
    except Exception:
        logger.exception("Worker notification callback failed")


def deliver_worker_result(
    callback: Callable[[_Payload], None],
    result: _Payload,
    report_failure: Callable[[WorkerFailure], None],
    *,
    stage: WorkerStage,
    start_sample: int,
    end_sample: int,
) -> None:
    """Report a failed delivery once; the receiver may have accepted the result."""
    try:
        callback(result)
    except Exception:
        detail = f"{stage.value} result for samples {start_sample}–{end_sample}."
        logger.exception("Could not deliver %s", detail)
        notify_worker(report_failure, WorkerFailure(WorkerStage.RESULT_DELIVERY, detail))


class RuntimeState(StrEnum):
    """Short-lived processing states, separate from saved-session status."""

    IDLE = "idle"
    STARTING = "starting"
    LIVE = "live"
    PAUSING = "pausing"
    PAUSED = "paused"
    RESUMING = "resuming"
    STOPPING = "stopping"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class CaptureControls:
    """Facts used by both the capture buttons and their command guards."""

    state: RuntimeState
    owns_capture: bool
    device_available: bool
    cancelling: bool = False
    captions_pending: bool = False

    @property
    def can_configure(self) -> bool:
        return not self.owns_capture and self.state in {
            RuntimeState.IDLE, RuntimeState.ERROR,
        }

    @property
    def can_start(self) -> bool:
        return self.can_configure and self.device_available

    @property
    def can_pause_or_resume(self) -> bool:
        return self.state in {RuntimeState.LIVE, RuntimeState.PAUSED}

    @property
    def can_stop(self) -> bool:
        return not self.cancelling and (
            self.state in {
                RuntimeState.STARTING, RuntimeState.RESUMING, RuntimeState.LIVE, RuntimeState.PAUSED,
            }
            or (self.state is RuntimeState.ERROR and self.owns_capture)
        )

    @property
    def can_manage_people(self) -> bool:
        return self.can_configure or (
            self.state is RuntimeState.PAUSED and not self.captions_pending
        )


class InvalidRuntimeTransition(RuntimeError):
    """Raised when the requested transition is not part of the workflow."""


_ALLOWED_TRANSITIONS: dict[RuntimeState, frozenset[RuntimeState]] = {
    RuntimeState.IDLE: frozenset({RuntimeState.STARTING}),
    RuntimeState.STARTING: frozenset(
        {RuntimeState.LIVE, RuntimeState.STOPPING, RuntimeState.ERROR}
    ),
    RuntimeState.LIVE: frozenset(
        {RuntimeState.PAUSING, RuntimeState.STOPPING, RuntimeState.ERROR}
    ),
    RuntimeState.PAUSING: frozenset({RuntimeState.PAUSED, RuntimeState.ERROR}),
    RuntimeState.PAUSED: frozenset(
        {RuntimeState.RESUMING, RuntimeState.STOPPING, RuntimeState.ERROR}
    ),
    RuntimeState.RESUMING: frozenset(
        {RuntimeState.LIVE, RuntimeState.STOPPING, RuntimeState.ERROR}
    ),
    RuntimeState.STOPPING: frozenset({RuntimeState.IDLE, RuntimeState.ERROR}),
    RuntimeState.ERROR: frozenset({RuntimeState.IDLE, RuntimeState.STOPPING}),
}


class RuntimeStateMachine:
    """Own and validate the current live-processing state."""

    def __init__(self) -> None:
        self._state = RuntimeState.IDLE

    @property
    def state(self) -> RuntimeState:
        return self._state

    def can_transition(self, target: RuntimeState) -> bool:
        return target in _ALLOWED_TRANSITIONS[self._state]

    def transition(self, target: RuntimeState) -> RuntimeState:
        if not self.can_transition(target):
            raise InvalidRuntimeTransition(
                f"Cannot change runtime state from {self._state.value} "
                f"to {target.value}."
            )
        self._state = target
        return self._state


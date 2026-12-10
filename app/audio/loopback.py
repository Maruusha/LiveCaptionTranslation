"""Windows computer-output capture through WASAPI loopback."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass, field
import logging
import sys
from threading import Event, Lock, Thread
from time import monotonic

import soundcard as sc

from app.audio.pipeline import (
    CaptionPipeline,
    CaptureStartCancelled,
    MicrophoneCaptureError,
    check_capture_cancelled,
)
from app.core.state import WorkerFailure, WorkerStage
from app.speakers.identification import (
    RememberedSpeakerProfile,
    SessionSpeakerProfile,
)
from app.speech.vad import SpeechEvent, SpeechSegment
from app.translation.translator import TranslationResult


LOOPBACK_SAMPLE_RATE = 48_000
LOOPBACK_CHANNELS = 2
LOOPBACK_BLOCK_FRAMES = 2_048
LOOPBACK_START_TIMEOUT = 5.0
LOOPBACK_RELEASE_WARNING_AFTER = 3.0

logger = logging.getLogger(__name__)


class LoopbackStartError(MicrophoneCaptureError):
    """A failed loopback run that needs background cleanup."""


COINIT_MULTITHREADED = 0


@contextmanager
def _capture_com() -> Iterator[None]:
    """Keep the Windows COM apartment alive for this recorder thread."""
    if sys.platform != "win32":
        yield
        return
    ole32 = ctypes.WinDLL("ole32.dll")
    initialize = ole32.CoInitializeEx
    initialize.argtypes = (ctypes.c_void_p, ctypes.c_ulong)
    initialize.restype = ctypes.c_long
    result = initialize(None, COINIT_MULTITHREADED)
    if result < 0:
        raise OSError(f"Could not initialize Windows audio COM (0x{result & 0xFFFFFFFF:08X})")
    try:
        yield
    finally:
        uninitialize = ole32.CoUninitialize
        uninitialize.argtypes = ()
        uninitialize.restype = None
        uninitialize()


@dataclass(slots=True)
class _CaptureRun:
    thread: Thread = field(init=False, repr=False)
    stop_requested: Event = field(default_factory=Event)
    capture_ready: Event = field(default_factory=Event)
    audio_enabled: Event = field(default_factory=Event)
    error: Exception | None = None

    def request_stop(self) -> None:
        self.stop_requested.set()
        self.audio_enabled.set()


@dataclass(frozen=True, slots=True)
class OutputAudioDevice:
    """One currently connected Windows speaker or headphone endpoint."""

    id: str
    name: str
    is_default: bool = False

    @property
    def display_name(self) -> str:
        default_suffix = " (Default)" if self.is_default else ""
        return f"{self.name}{default_suffix}"


def list_output_devices() -> list[OutputAudioDevice]:
    """Return connected playback endpoints with the Windows default first."""
    try:
        speakers = sc.all_speakers()
    except Exception as error:
        raise MicrophoneCaptureError(
            "Windows speaker and headphone devices could not be read."
        ) from error
    if not speakers:
        return []

    default_id = None
    try:
        default_speaker = sc.default_speaker()
        if default_speaker is not None:
            default_id = str(default_speaker.id)
    except RuntimeError as error:
        # A Windows endpoint may be available even when there is no default.
        logger.debug("Could not read the default playback endpoint: %s", error)

    devices = {
        str(speaker.id): OutputAudioDevice(
            id=str(speaker.id),
            name=" ".join(str(speaker.name).split()),
            is_default=str(speaker.id) == default_id,
        )
        for speaker in speakers
    }
    return sorted(
        devices.values(),
        key=lambda device: (
            not device.is_default,
            device.name.casefold(),
            device.id,
        ),
    )


def refresh_output_devices() -> list[OutputAudioDevice]:
    """Query fresh playback endpoint objects after a Windows device change."""
    return list_output_devices()


class LoopbackCaptureMonitor:
    """Feed Windows output sound into the existing local caption pipeline."""

    def __init__(
        self,
        output_device: OutputAudioDevice,
        level_callback: Callable[[float], None],
        warning_callback: Callable[[str], None],
        speech_event_callback: Callable[[SpeechEvent], None] | None = None,
        speech_segment_callback: Callable[[SpeechSegment], None] | None = None,
        caption_callback: Callable[[TranslationResult], None] | None = None,
        recognition_language: str | None = None,
        max_segment_seconds: float = 30.0,
        speech_threshold: float = 0.5,
        speaker_profiles: tuple[RememberedSpeakerProfile, ...] | None = None,
        session_speaker_profiles: tuple[SessionSpeakerProfile, ...] = (),
        speaker_match_threshold: float = 0.65,
    ) -> None:
        self.pipeline = CaptionPipeline(
            level_callback,
            warning_callback,
            speech_event_callback,
            speech_segment_callback,
            caption_callback,
            recognition_language,
            max_segment_seconds,
            speech_threshold,
            speaker_profiles=speaker_profiles,
            session_speaker_profiles=session_speaker_profiles,
            speaker_match_threshold=speaker_match_threshold,
        )
        self.output_device = output_device
        self._capture_run: _CaptureRun | None = None
        self._lifecycle_lock = Lock()

    @property
    def is_running(self) -> bool:
        run = self._capture_run
        return run is not None and run.thread.is_alive()

    def is_active(self) -> bool:
        return self.is_running

    @property
    def is_releasing_device(self) -> bool:
        run = self._capture_run
        return (
            run is not None
            and run.stop_requested.is_set()
            and run.thread.is_alive()
        )

    def start(
        self, *, cancel_event: Event | None = None, defer_audio: bool = False
    ) -> None:
        if not self._lifecycle_lock.acquire(blocking=False):
            raise MicrophoneCaptureError(
                "Computer audio capture is changing state. Try again once it settles."
            )
        try:
            previous_run = self._capture_run
            if previous_run is not None and previous_run.stop_requested.is_set():
                raise LoopbackStartError(
                    "Finish cleaning up the previous computer audio capture before restarting."
                )
            if self.is_running:
                return
            cancelled = cancel_event if cancel_event is not None else Event()
            try:
                self.pipeline.prepare(cancelled)
                self._start_capture(cancelled)
            except Exception:
                if not defer_audio:
                    self.pipeline.stop()
                raise
            if not defer_audio:
                self.enable_audio()
        finally:
            self._lifecycle_lock.release()

    def _start_capture(self, cancel_event: Event) -> None:
        check_capture_cancelled(cancel_event)
        run = _CaptureRun()
        run.thread = Thread(
            target=self._capture_loop,
            args=(run,),
            name="wasapi-loopback-capture",
            daemon=True,
        )
        try:
            run.thread.start()
        except RuntimeError as error:
            raise MicrophoneCaptureError(
                "The computer audio capture thread could not start."
            ) from error
        self._capture_run = run

        deadline = monotonic() + LOOPBACK_START_TIMEOUT
        while not run.capture_ready.wait(timeout=0.05):
            if cancel_event.is_set() or monotonic() >= deadline:
                break
        if cancel_event.is_set():
            run.request_stop()
            raise CaptureStartCancelled("Audio preparation was cancelled.")
        if not run.capture_ready.is_set():
            run.request_stop()
            raise LoopbackStartError(
                "Computer audio capture did not start in time."
            )
        if run.error is not None or not run.thread.is_alive():
            run.request_stop()
            raise LoopbackStartError(
                "The selected output device does not support WASAPI loopback "
                "capture. Try another connected speaker or headphone device."
            ) from run.error

        logger.info(
            "Computer audio recorder ready: device=%s, sample rate=%d Hz",
            self.output_device.name,
            LOOPBACK_SAMPLE_RATE,
        )

    def enable_audio(self) -> None:
        run = self._capture_run
        if run is not None:
            self.pipeline.begin_capture()
            run.audio_enabled.set()

    def stop(self) -> None:
        with self._lifecycle_lock:
            stop_error = self._close_capture_thread()
            pipeline_error = self.pipeline.stop()
            stop_error = stop_error or pipeline_error
            self.pipeline.log_capture_summary("Computer audio")
        if stop_error is not None:
            raise MicrophoneCaptureError(
                "Computer audio capture did not stop cleanly."
            ) from stop_error

    def pause(self) -> None:
        """Pause loopback capture while queued captions keep processing."""
        with self._lifecycle_lock:
            stop_error = self._close_capture_thread()
            pipeline_error = self.pipeline.pause()
            stop_error = stop_error or pipeline_error
        if stop_error is not None:
            raise MicrophoneCaptureError(
                "Computer audio capture did not pause cleanly."
            ) from stop_error
        logger.info(
            "Computer audio capture paused; caption workers remain active"
        )

    def _close_capture_thread(self) -> Exception | None:
        run = self._capture_run
        if run is None:
            return None

        run.request_stop()
        run.thread.join(timeout=LOOPBACK_RELEASE_WARNING_AFTER)
        if run.thread.is_alive():
            logger.warning("Still waiting for the computer audio device to release")
            run.thread.join()
        self._capture_run = None
        return run.error

    def _capture_loop(self, run: _CaptureRun) -> None:
        ready = False
        try:
            if run.stop_requested.is_set():
                return
            with _capture_com():
                microphone = sc.get_microphone(
                    self.output_device.id,
                    include_loopback=True,
                )
                if run.stop_requested.is_set():
                    return
                with microphone.recorder(
                    samplerate=LOOPBACK_SAMPLE_RATE,
                    channels=LOOPBACK_CHANNELS,
                    blocksize=LOOPBACK_BLOCK_FRAMES * 2,
                ) as recorder:
                    ready = True
                    run.capture_ready.set()
                    run.audio_enabled.wait()
                    while not run.stop_requested.is_set():
                        samples = recorder.record(numframes=LOOPBACK_BLOCK_FRAMES)
                        if run.stop_requested.is_set():
                            break
                        self.pipeline.accept_audio(samples, LOOPBACK_SAMPLE_RATE)
        except Exception as error:
            run.error = error
            if ready and not run.stop_requested.is_set():
                self.pipeline.report_worker_failure(WorkerFailure(WorkerStage.CAPTURE, str(error)))
        finally:
            run.capture_ready.set()


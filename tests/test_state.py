import pytest

from app.core.state import (
    CaptureControls,
    InvalidRuntimeTransition,
    RuntimeState,
    RuntimeStateMachine,
)


def test_normal_live_pause_resume_and_stop_transitions() -> None:
    machine = RuntimeStateMachine()

    assert machine.state is RuntimeState.IDLE
    for state in (
        RuntimeState.STARTING,
        RuntimeState.LIVE,
        RuntimeState.PAUSING,
        RuntimeState.PAUSED,
        RuntimeState.RESUMING,
        RuntimeState.LIVE,
        RuntimeState.STOPPING,
        RuntimeState.IDLE,
    ):
        assert machine.transition(state) is state


def test_invalid_transition_does_not_change_state() -> None:
    machine = RuntimeStateMachine()

    with pytest.raises(InvalidRuntimeTransition, match="idle to paused"):
        machine.transition(RuntimeState.PAUSED)

    assert machine.state is RuntimeState.IDLE


def test_error_can_recover_or_stop_safely() -> None:
    machine = RuntimeStateMachine()
    machine.transition(RuntimeState.STARTING)
    machine.transition(RuntimeState.ERROR)

    assert machine.can_transition(RuntimeState.IDLE)
    assert machine.can_transition(RuntimeState.STOPPING)


@pytest.mark.parametrize(
    ("state", "can_start", "can_pause_resume", "can_stop"),
    [
        (RuntimeState.IDLE, True, False, False),
        (RuntimeState.ERROR, True, False, False),
        (RuntimeState.STARTING, False, False, True),
        (RuntimeState.LIVE, False, True, True),
        (RuntimeState.PAUSING, False, False, False),
        (RuntimeState.PAUSED, False, True, True),
        (RuntimeState.RESUMING, False, False, True),
        (RuntimeState.STOPPING, False, False, False),
    ],
)
def test_capture_controls_follow_runtime_state(state, can_start, can_pause_resume, can_stop):
    controls = CaptureControls(state, owns_capture=not can_start, device_available=True)
    assert controls.can_configure is can_start
    assert controls.can_start is can_start
    assert controls.can_pause_or_resume is can_pause_resume
    assert controls.can_stop is can_stop


def test_capture_controls_use_device_ownership_and_pending_work_independently():
    no_device = CaptureControls(RuntimeState.IDLE, owns_capture=False, device_available=False)
    assert no_device.can_configure
    assert not no_device.can_start

    failed_capture = CaptureControls(RuntimeState.ERROR, owns_capture=True, device_available=True)
    assert not failed_capture.can_configure
    assert not failed_capture.can_start

    cancelling = CaptureControls(
        RuntimeState.STARTING, owns_capture=True, device_available=True, cancelling=True
    )
    assert not cancelling.can_stop

    paused = CaptureControls(
        RuntimeState.PAUSED, owns_capture=True, device_available=True, captions_pending=True
    )
    assert paused.can_pause_or_resume
    assert paused.can_stop
    assert not paused.can_manage_people


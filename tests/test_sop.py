import pytest

from livesop.core.sop import SopMachine, StepSpec, StepState
from tests.conftest import FakeClock

STEPS = [StepSpec('pick', '取件', 10), StepSpec('place', '放置', 10), StepSpec('check', '自检', 0)]


def states(machine):
    return [step.state for step in machine.view().steps]


def kinds(events):
    return [event.kind for event in events]


def test_cycle_passes_step_by_step_and_restarts():
    clock = FakeClock()
    machine = SopMachine(STEPS, clock=clock)
    assert kinds(machine.start()) == ['step_started']
    assert states(machine)[0] == StepState.RUNNING
    clock.advance(2)
    machine.pass_current()
    clock.advance(3)
    machine.pass_current()
    clock.advance(1)
    events = machine.pass_current()
    assert kinds(events) == ['step_passed', 'cycle_ended', 'step_started']
    cycle = events[1].cycle
    assert cycle.verdict == 'pass' and cycle.duration_s == pytest.approx(6)
    assert [step.elapsed_s for step in cycle.steps] == pytest.approx([2, 3, 1])
    view = machine.view()
    assert view.cycle_index == 2 and view.passed == 1 and view.failed == 0
    assert states(machine) == [StepState.RUNNING, StepState.PENDING, StepState.PENDING]


def test_ng_halts_until_release_and_cycle_counts_as_ng():
    clock = FakeClock()
    machine = SopMachine(STEPS, clock=clock)
    machine.start()
    assert kinds(machine.fail_current('漏拿')) == ['step_failed']
    assert machine.halted
    assert machine.pass_current() == []  # 停住时不推进
    clock.advance(30)
    assert machine.tick() == []  # 停住时也不再判超时
    events = machine.release()
    assert kinds(events) == ['step_released', 'step_started']
    assert states(machine)[:2] == [StepState.RELEASED, StepState.RUNNING]
    machine.pass_current()
    events = machine.pass_current()
    assert events[1].cycle.verdict == 'ng'
    assert machine.view().failed == 1


def test_step_timeout_from_clock():
    clock = FakeClock()
    machine = SopMachine(STEPS, clock=clock)
    machine.start()
    clock.advance(9.9)
    assert machine.tick() == []
    clock.advance(0.2)
    events = machine.tick()
    assert kinds(events) == ['step_timeout']
    assert '10' in events[0].reason
    assert states(machine)[0] == StepState.TIMEOUT


def test_zero_timeout_never_times_out_but_cycle_timeout_does():
    clock = FakeClock()
    machine = SopMachine(STEPS, cycle_timeout_s=60, clock=clock)
    machine.start()
    machine.pass_current()
    machine.pass_current()  # 到了 timeout_s = 0 的「自检」
    clock.advance(59)
    assert machine.tick() == []
    clock.advance(2)
    events = machine.tick()
    assert kinds(events) == ['step_timeout'] and '节拍' in events[0].reason


def test_reset_abandons_cycle_without_counting():
    machine = SopMachine(STEPS, clock=FakeClock())
    machine.start()
    machine.pass_current()
    machine.fail_current('x')
    events = machine.reset()
    assert kinds(events) == ['cycle_reset', 'step_started']
    view = machine.view()
    assert view.cycle_index == 2 and view.passed == 0 and view.failed == 0 and not view.halted
    assert states(machine)[0] == StepState.RUNNING


def test_signature_changes_on_state_change_only():
    clock = FakeClock()
    machine = SopMachine(STEPS, clock=clock)
    machine.start()
    first = machine.view().signature
    clock.advance(1)
    assert machine.view().signature == first  # 只是计时变了
    machine.pass_current()
    assert machine.view().signature != first


def test_rejects_empty_or_duplicate_steps():
    with pytest.raises(ValueError):
        SopMachine([])
    with pytest.raises(ValueError):
        SopMachine([StepSpec('a', 'A', 1), StepSpec('a', 'A2', 1)])

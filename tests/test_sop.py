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


def test_pause_freezes_step_and_cycle_timing():
    clock = FakeClock()
    machine = SopMachine(STEPS, cycle_timeout_s=30, clock=clock)
    machine.start()
    clock.advance(4)
    machine.pause()
    assert machine.paused and machine.view().paused
    clock.advance(100)  # 断流 100 秒：既不超时，也不算进用时
    assert machine.tick() == []
    view = machine.view()
    assert view.steps[0].elapsed_s == pytest.approx(4) and view.cycle_elapsed_s == pytest.approx(4)
    machine.pause()  # 重复暂停不影响
    machine.resume()
    machine.resume()
    clock.advance(2)
    assert machine.view().steps[0].elapsed_s == pytest.approx(6)
    clock.advance(5)
    assert kinds(machine.tick()) == ['step_timeout']  # 恢复后接着算：6 + 5 > 10


def test_paused_changes_signature():
    clock = FakeClock()
    machine = SopMachine(STEPS, clock=clock)
    machine.start()
    before = machine.view().signature
    machine.pause()
    assert machine.view().signature != before


def test_idle_between_cycles_until_next_cycle():
    clock = FakeClock()
    machine = SopMachine([StepSpec('eject', '出片', 10), StepSpec('pick', '取片', 10)], clock=clock, auto_next=False)
    assert machine.tick() == [] and machine.idle  # 开机空闲：不自己开始
    assert machine.pass_current() == [] and machine.view().idle and machine.view().cycle_index == 0
    assert kinds(machine.next_cycle()) == ['step_started']
    assert machine.next_cycle() == []  # 不在空闲时什么也不做
    clock.advance(1)
    machine.pass_current()
    clock.advance(2)
    events = machine.pass_current()
    assert kinds(events) == ['step_passed', 'cycle_ended']  # 不马上开始下一个
    assert events[-1].cycle.duration_s == pytest.approx(3)
    view = machine.view()
    assert view.idle and view.current is None and view.steps[1].state == StepState.PASS
    clock.advance(50)  # 空闲时不超时，用时也不走
    assert machine.tick() == [] and machine.view().cycle_elapsed_s == pytest.approx(3)
    assert machine.pass_current() == [] and machine.current_step is None
    assert kinds(machine.next_cycle()) == ['step_started']
    view = machine.view()
    assert not view.idle and view.cycle_index == 2 and view.cycle_elapsed_s == 0


def test_reset_goes_idle_when_engine_starts_cycles():
    clock = FakeClock()
    machine = SopMachine([StepSpec('eject', '出片', 10)], clock=clock, auto_next=False)
    machine.next_cycle()
    machine.fail_current('缺片')
    assert kinds(machine.reset()) == ['cycle_reset']
    view = machine.view()
    assert view.idle and not view.halted and view.passed == 0 and view.failed == 0
    assert view.steps[0].state == StepState.PENDING
    assert machine.reset() == []


def test_no_hold_records_ng_and_moves_on():
    clock = FakeClock()
    machine = SopMachine([StepSpec('eject', '出片', 10), StepSpec('pick', '取片', 10)], clock=clock, hold=False)
    machine.start()
    events = machine.fail_current('出片缺 4 号')
    assert kinds(events) == ['step_failed', 'step_started']  # 不停住，直接进下一步
    assert not machine.halted and machine.current_step.name == 'pick'
    clock.advance(11)
    assert kinds(machine.tick()) == ['step_timeout', 'cycle_ended', 'step_started']  # 超时也一样
    view = machine.view()
    assert view.failed == 1 and view.last_cycle.verdict == 'ng'
    assert [step.state for step in view.last_cycle.steps] == [StepState.NG, StepState.TIMEOUT]

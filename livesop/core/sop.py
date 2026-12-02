"""SOP 步骤状态机（纯数据，不起线程，时钟可注入，便于单测）。

一个节拍按配置顺序走完全部步骤：当前步骤“进行中”，判定通过就进入下一步；判定 NG 或超时就停在这一步（halted），
等操作员“消音放行”（这一步记为人工放行，继续下一步）或“复位”（放弃这个节拍，从第一步重来）。
最后一步结束时节拍结束：全部 PASS 才是 PASS，否则是 NG；随即开始下一个节拍。

``hold=False``：NG / 超时不停住，照样记下（这一步记 NG / 超时、报警），直接进下一步，节拍记 NG。
适合判定还在调的阶段：先只报警、不要人工介入。

``pause`` / ``resume``：视频断开期间暂停计时（步骤用时、节拍用时、超时都不走），恢复后接着算。

``auto_next=False``：节拍由引擎按现场开始。开机和每个节拍结束后都停在“空闲”（``idle``），
等引擎看到现场开始了再调 ``next_cycle``（例如出片检查：片出来了才开始，全部取走才结束，中间的空档不算）。
空闲时不计时、不超时；复位也回到空闲。

状态机属于平台、不属于引擎：引擎只回答“这一帧看到了什么”，然后调用 ``pass_current`` / ``fail_current`` 推进；
Mock 引擎与以后的真引擎共用同一套步骤规则。只在推理线程里使用，不加锁。
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class StepState(str, Enum):
    PENDING = 'pending'
    RUNNING = 'running'
    PASS = 'pass'
    NG = 'ng'
    TIMEOUT = 'timeout'
    RELEASED = 'released'


STEP_TEXT = {
    StepState.PENDING: '待执行',
    StepState.RUNNING: '进行中',
    StepState.PASS: 'PASS',
    StepState.NG: 'NG',
    StepState.TIMEOUT: '超时',
    StepState.RELEASED: '人工放行',
}

STEP_TONE = {
    StepState.PENDING: 'neutral',
    StepState.RUNNING: 'accent',
    StepState.PASS: 'ok',
    StepState.NG: 'ng',
    StepState.TIMEOUT: 'warn',
    StepState.RELEASED: 'warn',
}

VERDICT_TEXT = {'pass': 'PASS', 'ng': 'NG'}


@dataclass(frozen=True, slots=True)
class StepSpec:
    name: str
    label: str
    timeout_s: float
    roi: tuple[tuple[float, float], ...] | None = None


@dataclass(frozen=True, slots=True)
class StepView:
    name: str
    label: str
    state: StepState
    elapsed_s: float | None
    timeout_s: float
    reason: str = ''

    @property
    def text(self) -> str:
        return STEP_TEXT[self.state]

    @property
    def tone(self) -> str:
        return STEP_TONE[self.state]


@dataclass(frozen=True, slots=True)
class CycleResult:
    index: int
    started_at: datetime
    duration_s: float
    verdict: str  # 'pass' | 'ng'
    steps: tuple[StepView, ...]

    @property
    def verdict_text(self) -> str:
        return VERDICT_TEXT[self.verdict]


@dataclass(frozen=True, slots=True)
class SopEvent:
    #: step_started / step_passed / step_failed / step_timeout / step_released / cycle_ended / cycle_reset
    kind: str
    step: str | None = None
    label: str = ''
    reason: str = ''
    cycle: CycleResult | None = None


@dataclass(frozen=True, slots=True)
class SopView:
    steps: tuple[StepView, ...]
    cycle_index: int
    cycle_elapsed_s: float
    current: int | None
    halted: bool
    last_cycle: CycleResult | None
    passed: int
    failed: int
    #: 计时暂停中（视频断开）。
    paused: bool = False
    #: 两个节拍之间，等引擎开始下一个（``auto_next=False`` 时）。
    idle: bool = False

    @property
    def signature(self) -> tuple:
        """步骤状态的指纹：变了才需要通知界面（计时的变化不算）。"""

        last = self.last_cycle.index if self.last_cycle else 0
        steps = tuple(step.state for step in self.steps)
        return self.cycle_index, self.current, self.halted, steps, last, self.paused, self.idle


class SopMachine:
    def __init__(
        self,
        steps: Sequence[StepSpec],
        *,
        cycle_timeout_s: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], datetime] = lambda: datetime.now().astimezone(),
        auto_next: bool = True,
        hold: bool = True,
    ) -> None:
        if not steps:
            raise ValueError('SOP 至少要有一个步骤')
        names = [step.name for step in steps]
        if len(set(names)) != len(names):
            raise ValueError(f'SOP 步骤名重复：{names}')
        self.steps = tuple(steps)
        self.cycle_timeout_s = cycle_timeout_s
        self._clock = clock
        self._wall_clock = wall_clock
        self._started = False
        self._cycle_index = 0
        self._cycle_started = 0.0
        self._cycle_wall: datetime | None = None
        self._current = 0
        self._halted = False
        self._states: list[StepState] = []
        self._begin: list[float | None] = []
        self._end: list[float | None] = []
        self._reasons: list[str] = []
        self._last: CycleResult | None = None
        self._passed = 0
        self._failed = 0
        self._paused_at: float | None = None
        self._paused_total = 0.0
        self.auto_next = auto_next
        self.hold = hold
        self._done = False
        self._cycle_ended = 0.0

    # ------------------------------------------------------------------ 计时

    def _now(self) -> float:
        """只在没暂停时走的时钟：所有用时、超时都按它算。"""

        now = self._clock()
        if self._paused_at is not None:
            now = self._paused_at
        return now - self._paused_total

    @property
    def paused(self) -> bool:
        return self._paused_at is not None

    def pause(self) -> None:
        if self._paused_at is None:
            self._paused_at = self._clock()

    def resume(self) -> None:
        if self._paused_at is not None:
            self._paused_total += self._clock() - self._paused_at
            self._paused_at = None

    # ------------------------------------------------------------------ 查询

    @property
    def current_step(self) -> StepSpec | None:
        return self.steps[self._current] if self._started and not self._done else None

    @property
    def idle(self) -> bool:
        """两个节拍之间（``auto_next=False``）：开机后还没开始，或上一个已结束、下一个还没开始。"""

        return not self.auto_next and (not self._started or self._done)

    @property
    def halted(self) -> bool:
        return self._halted

    def view(self) -> SopView:
        now = self._now()
        if not self._started:
            pending = tuple(StepView(s.name, s.label, StepState.PENDING, None, s.timeout_s) for s in self.steps)
            return SopView(pending, 0, 0.0, None, False, self._last, self._passed, self._failed, self.paused, self.idle)
        end = self._cycle_ended if self._done else now
        return SopView(
            self._step_views(now),
            self._cycle_index,
            end - self._cycle_started,
            None if self._done else self._current,
            self._halted,
            self._last,
            self._passed,
            self._failed,
            self.paused,
            self._done,
        )

    def _step_views(self, now: float) -> tuple[StepView, ...]:
        views = []
        for index, spec in enumerate(self.steps):
            begin, end = self._begin[index], self._end[index]
            elapsed = None if begin is None else (end if end is not None else now) - begin
            views.append(
                StepView(spec.name, spec.label, self._states[index], elapsed, spec.timeout_s, self._reasons[index])
            )
        return tuple(views)

    # ------------------------------------------------------------------ 推进

    def start(self) -> list[SopEvent]:
        if self._started:
            return []
        self._started = True
        return self._new_cycle(self._now())

    def tick(self) -> list[SopEvent]:
        """检查超时（步骤超时、节拍超时）；没开始就开始第一个节拍。"""

        if not self._started:
            return [] if self.idle else self.start()
        if self._halted or self._done:
            return []
        now = self._now()
        spec = self.steps[self._current]
        begin = self._begin[self._current]
        if begin is not None and spec.timeout_s > 0 and now - begin > spec.timeout_s:
            return self._halt(StepState.TIMEOUT, f'超过 {spec.timeout_s:g} 秒', now)
        if self.cycle_timeout_s and now - self._cycle_started > self.cycle_timeout_s:
            return self._halt(StepState.TIMEOUT, f'节拍超过 {self.cycle_timeout_s:g} 秒', now)
        return []

    def pass_current(self, reason: str = '') -> list[SopEvent]:
        if self.idle:
            return []
        if not self._started:
            self.start()
        if self._halted or self._done:
            return []
        now = self._now()
        spec = self.steps[self._current]
        self._states[self._current] = StepState.PASS
        self._reasons[self._current] = reason
        self._end[self._current] = now
        return [SopEvent('step_passed', spec.name, spec.label, reason), *self._advance(now)]

    def fail_current(self, reason: str) -> list[SopEvent]:
        if self.idle:
            return []
        if not self._started:
            self.start()
        if self._halted or self._done:
            return []
        return self._halt(StepState.NG, reason, self._now())

    def timeout_current(self, reason: str = '手动注入超时') -> list[SopEvent]:
        if self.idle:
            return []
        if not self._started:
            self.start()
        if self._halted or self._done:
            return []
        return self._halt(StepState.TIMEOUT, reason, self._now())

    def release(self) -> list[SopEvent]:
        """消音放行：停住的这一步记为人工放行，继续下一步。没停住时什么也不做。"""

        if not self._halted:
            return []
        now = self._now()
        spec = self.steps[self._current]
        self._states[self._current] = StepState.RELEASED
        self._halted = False
        return [SopEvent('step_released', spec.name, spec.label, self._reasons[self._current]), *self._advance(now)]

    def next_cycle(self) -> list[SopEvent]:
        """``auto_next=False`` 时由引擎调用：现场开始了，开始一个节拍。不在空闲时什么也不做。"""

        if not self.idle:
            return []
        self._started = True
        return self._new_cycle(self._now())

    def reset(self) -> list[SopEvent]:
        """复位：放弃当前节拍（不计入 PASS / NG），从第一步重新开始；``auto_next=False`` 时回到空闲。"""

        if self.idle:
            return []
        if not self._started:
            return self.start()
        if not self.auto_next:
            now = self._now()
            self._states = [StepState.PENDING] * len(self.steps)
            self._begin = [None] * len(self.steps)
            self._end = [None] * len(self.steps)
            self._reasons = [''] * len(self.steps)
            self._halted = False
            self._done = True
            self._cycle_ended = now
            self._cycle_started = now
            return [SopEvent('cycle_reset')]
        return [SopEvent('cycle_reset'), *self._new_cycle(self._now())]

    # ------------------------------------------------------------------ 内部

    def _new_cycle(self, now: float) -> list[SopEvent]:
        count = len(self.steps)
        self._cycle_index += 1
        self._cycle_started = now
        self._done = False
        self._cycle_wall = self._wall_clock()
        self._current = 0
        self._halted = False
        self._states = [StepState.PENDING] * count
        self._begin = [None] * count
        self._end = [None] * count
        self._reasons = [''] * count
        return self._enter(0, now)

    def _enter(self, index: int, now: float) -> list[SopEvent]:
        self._current = index
        self._states[index] = StepState.RUNNING
        self._begin[index] = now
        spec = self.steps[index]
        return [SopEvent('step_started', spec.name, spec.label)]

    def _halt(self, state: StepState, reason: str, now: float) -> list[SopEvent]:
        spec = self.steps[self._current]
        self._states[self._current] = state
        self._reasons[self._current] = reason
        self._end[self._current] = now
        kind = 'step_failed' if state == StepState.NG else 'step_timeout'
        event = SopEvent(kind, spec.name, spec.label, reason)
        if not self.hold:  # 不停住：记下，接着走
            return [event, *self._advance(now)]
        self._halted = True
        return [event]

    def _advance(self, now: float) -> list[SopEvent]:
        if self._current + 1 < len(self.steps):
            return self._enter(self._current + 1, now)
        verdict = 'pass' if all(state == StepState.PASS for state in self._states) else 'ng'
        if verdict == 'pass':
            self._passed += 1
        else:
            self._failed += 1
        result = CycleResult(
            self._cycle_index,
            self._cycle_wall or self._wall_clock(),
            now - self._cycle_started,
            verdict,
            self._step_views(now),
        )
        self._last = result
        if not self.auto_next:
            self._done = True
            self._cycle_ended = now
            return [SopEvent('cycle_ended', cycle=result)]
        return [SopEvent('cycle_ended', cycle=result), *self._new_cycle(now)]


__all__ = [
    'CycleResult',
    'STEP_TEXT',
    'STEP_TONE',
    'SopEvent',
    'SopMachine',
    'SopView',
    'StepSpec',
    'StepState',
    'StepView',
    'VERDICT_TEXT',
]

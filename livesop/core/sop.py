"""SOP 步骤状态机（纯数据，不起线程，时钟可注入，便于单测）。

一个节拍按配置顺序走完全部步骤：当前步骤“进行中”，判定通过就进入下一步；判定 NG 或超时就停在这一步（halted），
等操作员“消音放行”（这一步记为人工放行，继续下一步）或“复位”（放弃这个节拍，从第一步重来）。
最后一步结束时节拍结束：全部 PASS 才是 PASS，否则是 NG；随即开始下一个节拍。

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

    @property
    def signature(self) -> tuple:
        """步骤状态的指纹：变了才需要通知界面（计时的变化不算）。"""

        last = self.last_cycle.index if self.last_cycle else 0
        return self.cycle_index, self.current, self.halted, tuple(step.state for step in self.steps), last


class SopMachine:
    def __init__(
        self,
        steps: Sequence[StepSpec],
        *,
        cycle_timeout_s: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], datetime] = lambda: datetime.now().astimezone(),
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

    # ------------------------------------------------------------------ 查询

    @property
    def current_step(self) -> StepSpec | None:
        return self.steps[self._current] if self._started else None

    @property
    def halted(self) -> bool:
        return self._halted

    def view(self) -> SopView:
        now = self._clock()
        if not self._started:
            pending = tuple(StepView(s.name, s.label, StepState.PENDING, None, s.timeout_s) for s in self.steps)
            return SopView(pending, 0, 0.0, None, False, self._last, self._passed, self._failed)
        return SopView(
            self._step_views(now),
            self._cycle_index,
            now - self._cycle_started,
            self._current,
            self._halted,
            self._last,
            self._passed,
            self._failed,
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
        return self._new_cycle(self._clock())

    def tick(self) -> list[SopEvent]:
        """检查超时（步骤超时、节拍超时）；没开始就开始第一个节拍。"""

        if not self._started:
            return self.start()
        if self._halted:
            return []
        now = self._clock()
        spec = self.steps[self._current]
        begin = self._begin[self._current]
        if begin is not None and spec.timeout_s > 0 and now - begin > spec.timeout_s:
            return self._halt(StepState.TIMEOUT, f'超过 {spec.timeout_s:g} 秒', now)
        if self.cycle_timeout_s and now - self._cycle_started > self.cycle_timeout_s:
            return self._halt(StepState.TIMEOUT, f'节拍超过 {self.cycle_timeout_s:g} 秒', now)
        return []

    def pass_current(self, reason: str = '') -> list[SopEvent]:
        if not self._started:
            self.start()
        if self._halted:
            return []
        now = self._clock()
        spec = self.steps[self._current]
        self._states[self._current] = StepState.PASS
        self._reasons[self._current] = reason
        self._end[self._current] = now
        return [SopEvent('step_passed', spec.name, spec.label, reason), *self._advance(now)]

    def fail_current(self, reason: str) -> list[SopEvent]:
        if not self._started:
            self.start()
        if self._halted:
            return []
        return self._halt(StepState.NG, reason, self._clock())

    def timeout_current(self, reason: str = '手动注入超时') -> list[SopEvent]:
        if not self._started:
            self.start()
        if self._halted:
            return []
        return self._halt(StepState.TIMEOUT, reason, self._clock())

    def release(self) -> list[SopEvent]:
        """消音放行：停住的这一步记为人工放行，继续下一步。没停住时什么也不做。"""

        if not self._halted:
            return []
        now = self._clock()
        spec = self.steps[self._current]
        self._states[self._current] = StepState.RELEASED
        self._halted = False
        return [SopEvent('step_released', spec.name, spec.label, self._reasons[self._current]), *self._advance(now)]

    def reset(self) -> list[SopEvent]:
        """复位：放弃当前节拍（不计入 PASS / NG），从第一步重新开始。"""

        if not self._started:
            return self.start()
        return [SopEvent('cycle_reset'), *self._new_cycle(self._clock())]

    # ------------------------------------------------------------------ 内部

    def _new_cycle(self, now: float) -> list[SopEvent]:
        count = len(self.steps)
        self._cycle_index += 1
        self._cycle_started = now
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
        self._halted = True
        kind = 'step_failed' if state == StepState.NG else 'step_timeout'
        return [SopEvent(kind, spec.name, spec.label, reason)]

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

"""检测引擎接口与它向界面输出的结构化结果。

引擎在推理线程里被调用：``process(帧)`` 返回一份 ``EngineResult``（SOP 步骤状态、画面叠层、HUD 文字、新告警、刚结束的节拍）。
没有新帧时也会被定期调用（``frame=None``），用来推进超时和执行操作员的指令，叠层沿用上一帧的。

``SopEngineBase`` 把与具体算法无关的部分做好了：SOP 状态机、指令队列（复位 / 消音放行 / 手动推进 / 注入 NG / 注入超时）、
把状态机事件翻译成告警。真引擎只需继承它、实现 ``inspect``。
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from .overlay import Overlay
from .sop import CycleResult, SopEvent, SopMachine, SopView, StepSpec
from .sources import FramePacket

#: 操作员 / 调试栏能发给引擎的指令；``pause`` / ``resume`` 由通道在视频断开 / 恢复时发（断流期间 SOP 不计时）。
COMMANDS = ('reset', 'release', 'advance', 'inject_ng', 'inject_timeout', 'pause', 'resume')


@dataclass(frozen=True, slots=True)
class EngineCommand:
    kind: str
    detail: str = ''

    def __post_init__(self) -> None:
        if self.kind not in COMMANDS:
            raise ValueError(f'引擎指令应为 {COMMANDS} 之一，实际为 {self.kind!r}')


@dataclass(frozen=True, slots=True)
class AlarmEvent:
    #: ng / timeout / order / stream / engine
    kind: str
    title: str
    detail: str = ''
    tone: str = 'ng'
    #: 要不要抓拍（存一张带叠层的图）。
    snapshot: bool = True


@dataclass(frozen=True, slots=True)
class Indicator:
    """状态卡上的一盏灯（例如一个槽口）：``label`` 灯上的字，``tone`` 颜色，``value`` 灯下的小字（工程调试里显示）。"""

    label: str
    tone: str = 'neutral'
    value: str = ''


@dataclass(frozen=True, slots=True)
class EngineResult:
    #: 这份结果是对哪一帧算的（没有新帧时沿用上一帧的序号）；画布据此判断叠层是否过期。
    frame_seq: int
    sop: SopView
    overlays: tuple[Overlay, ...] = ()
    #: 状态卡上的大字：``(名字, 值)``，例如 ``('有片', '6 / 8')``。
    hud: tuple[tuple[str, str], ...] = ()
    alarms: tuple[AlarmEvent, ...] = ()
    cycle: CycleResult | None = None
    #: 处理这一帧用了多久（毫秒）。
    elapsed_ms: float = 0.0
    #: 状态卡上的一排灯；没有就不显示。
    indicators: tuple[Indicator, ...] = ()


@dataclass(frozen=True, slots=True)
class EngineContext:
    channel: str
    steps: tuple[StepSpec, ...]
    cycle_timeout_s: float | None = None
    params: Mapping[str, Any] = field(default_factory=dict)
    clock: Callable[[], float] = time.monotonic
    #: NG / 超时时停住等人工（放行 / 复位）；``False`` 时只记 NG、报警，自动往下走。
    hold_on_ng: bool = True


class InspectionEngine(Protocol):
    name: str

    def start(self, context: EngineContext) -> None: ...

    def process(self, frame: FramePacket | None) -> EngineResult: ...

    def command(self, command: EngineCommand) -> None:
        """线程安全：界面线程调用，引擎在下一次 ``process`` 时执行。"""

    def stop(self) -> None: ...


class SopEngineBase:
    """带 SOP 状态机与指令队列的引擎底座；子类实现 ``inspect``。"""

    name = 'base'
    #: 节拍结束后马上开始下一个；``False`` 时停在空闲，由子类看到现场开始了再调 ``machine.next_cycle()``。
    auto_next = True

    def __init__(self) -> None:
        self.context: EngineContext | None = None
        self.machine: SopMachine | None = None
        self._commands: deque[EngineCommand] = deque(maxlen=64)
        self._lock = threading.Lock()
        self._overlays: tuple[Overlay, ...] = ()
        self._hud: tuple[tuple[str, str], ...] = ()
        self._indicators: tuple[Indicator, ...] = ()
        self._frame_seq = 0
        self._stream_paused = False
        self._calibration_paused = False

    # ------------------------------------------------------------------ 接口

    def start(self, context: EngineContext) -> None:
        self.context = context
        self.machine = SopMachine(
            context.steps,
            cycle_timeout_s=context.cycle_timeout_s,
            clock=context.clock,
            auto_next=self.auto_next,
            hold=context.hold_on_ng,
        )

    def command(self, command: EngineCommand) -> None:
        with self._lock:
            self._commands.append(command)

    def set_calibration_pause(self, active: bool) -> None:
        """标定期间暂停 SOP 计时（不干扰视频断流自带的暂停/恢复）。"""

        with self._lock:
            self._calibration_paused = bool(active)

    def _sync_pause(self, machine: SopMachine) -> None:
        with self._lock:
            paused = self._stream_paused or self._calibration_paused
        if paused:
            machine.pause()
        else:
            machine.resume()

    def stop(self) -> None:
        return None

    def process(self, frame: FramePacket | None) -> EngineResult:
        machine = self.machine
        if machine is None or self.context is None:
            raise RuntimeError('引擎还没有 start')
        started = time.perf_counter()
        self._sync_pause(machine)
        events: list[SopEvent] = [*machine.tick(), *self._apply_commands(machine)]
        extra_alarms: list[AlarmEvent] = []
        if frame is not None:
            overlays, hud, frame_events, frame_alarms = self.inspect(frame, machine)
            events.extend(frame_events)
            extra_alarms.extend(frame_alarms)
            self._overlays, self._hud, self._frame_seq = overlays, hud, frame.seq
            self._indicators = self.indicators()
        events.extend(machine.tick())
        alarms = [*self.alarms_for(events), *extra_alarms]
        cycle = next((event.cycle for event in reversed(events) if event.kind == 'cycle_ended'), None)
        return EngineResult(
            self._frame_seq,
            machine.view(),
            self._overlays,
            self._hud,
            tuple(alarms),
            cycle,
            (time.perf_counter() - started) * 1000.0,
            self._indicators,
        )

    # ------------------------------------------------------------------ 子类实现

    def inspect(
        self, frame: FramePacket, machine: SopMachine
    ) -> tuple[tuple[Overlay, ...], tuple[tuple[str, str], ...], list[SopEvent], list[AlarmEvent]]:
        """看这一帧：返回 ``(叠层, HUD, 状态机事件, 额外告警)``；推进步骤就调 ``machine.pass_current`` 等。"""

        raise NotImplementedError

    def indicators(self) -> tuple[Indicator, ...]:
        """``inspect`` 之后调用：状态卡上的一排灯。默认没有。"""

        return ()

    # ------------------------------------------------------------------ 公共部分

    def _apply_commands(self, machine: SopMachine) -> list[SopEvent]:
        with self._lock:
            commands = list(self._commands)
            self._commands.clear()
        events: list[SopEvent] = []
        for command in commands:
            if command.kind == 'reset':
                events.extend(machine.reset())
            elif command.kind == 'release':
                events.extend(machine.release())
            elif command.kind == 'advance':
                if machine.idle:  # 空闲时“手动推进”= 手动开始一个节拍
                    events.extend(machine.next_cycle())
                else:
                    events.extend(machine.pass_current(command.detail or '手动推进'))
            elif command.kind == 'inject_ng':
                events.extend(machine.fail_current(command.detail or '手动注入 NG'))
            elif command.kind == 'inject_timeout':
                events.extend(machine.timeout_current(command.detail or '手动注入超时'))
            elif command.kind == 'pause':
                with self._lock:
                    self._stream_paused = True
                self._sync_pause(machine)
            elif command.kind == 'resume':
                with self._lock:
                    self._stream_paused = False
                self._sync_pause(machine)
        return events

    @staticmethod
    def alarms_for(events: list[SopEvent]) -> list[AlarmEvent]:
        alarms = []
        for event in events:
            if event.kind == 'step_failed':
                alarms.append(AlarmEvent('ng', f'{event.label} NG', event.reason, 'ng'))
            elif event.kind == 'step_timeout':
                alarms.append(AlarmEvent('timeout', f'{event.label} 超时', event.reason, 'warn'))
        return alarms


__all__ = [
    'AlarmEvent',
    'COMMANDS',
    'EngineCommand',
    'EngineContext',
    'EngineResult',
    'Indicator',
    'InspectionEngine',
    'SopEngineBase',
]

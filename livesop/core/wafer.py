"""出片检查：模型判断 8 个槽口各自有没有圆片，按“出片 → 取片”切节拍。

每个槽口只出两类概率：空、有片。连续几帧都像有片才算有，连续几帧都像空才算空。

一个节拍（SOP 两步）：

1. **出片**：槽口空着时出现第一片，节拍开始。之后 ``fill_window_s`` 秒内 8 个槽口都要出现过（不要求同时在：
   手常常在最后几片露头前就把第 1 片拿走了），都出现过则通过；到时还有没出现过的 → NG「出片缺 x 号」。
2. **取片**：8 个槽口全空，节拍结束。没全空就又出片了（短时间内 ``refill_n`` 个以上槽口一起变成有片），
   上一个节拍在这一刻结束（记下剩了哪几号），新节拍开始。拿得对不对、全不全是下一阶段的事，这里不判。

两个节拍之间状态机空闲，不计时。开机时如果槽口里已经有片，要等它们取空（或下一次出片）才开始第一个节拍。
配置 ``sop.hold_on_ng: false``（现在的默认用法）时出片 NG 只报警、不停住，接着看取片，取完自动进下一轮；
改成 ``true`` 则停住等“消音放行 / 复位”，停住期间不开新节拍，槽口状态照常显示。
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence

import numpy as np

from .engine import EngineContext, Indicator, SopEngineBase
from .overlay import Box
from .sop import SopEvent, SopMachine
from .wafer_infer import CLASS_PRESENT, SlotPredictor
from .wafer_slots import SlotLayout, default_slots, layout_from_params

#: ``(8, 2)`` 概率：空、有片。
Predictor = Callable[[np.ndarray], np.ndarray]


def _as_slots(value: Sequence) -> tuple[tuple[float, float, float, float], ...]:
    slots = []
    for index, item in enumerate(value):
        if len(item) != 4:
            raise ValueError(f'第 {index + 1} 个槽口应为 [x0, y0, x1, y1]')
        x0, y0, x1, y1 = (float(number) for number in item)
        slots.append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
    if len(slots) != 8:
        raise ValueError(f'出片检查要 8 个槽口，实际 {len(slots)} 个')
    return tuple(slots)


EMPTY, FILL, PICK = 'empty', 'fill', 'pick'


class WaferEngine(SopEngineBase):
    """实时给出每个槽口有没有片；出片时 8 个都出现过则「出片」通过，全部取走则「取片」通过、节拍结束。"""

    name = 'WaferEngine'
    auto_next = False

    def start(self, context: EngineContext) -> None:
        names = [step.name for step in context.steps]
        if names[:2] != ['eject', 'pick']:
            raise ValueError(f'出片检查的 SOP 步骤应为 eject（出片）、pick（取片），实际为 {names}')
        super().start(context)
        params = context.params
        self._layout_lock = threading.Lock()
        self._layout = layout_from_params(params)
        self.slots = _as_slots(params['slots']) if params.get('slots') else self._layout.normalized()
        self._calibrating = False
        self._need_phase_reset = False
        self.fill_window_s = float(params.get('fill_window_s', 1.5))
        self.refill_n = int(params.get('refill_n', 3))
        self.refill_s = float(params.get('refill_s', 0.3))
        self.on_p = float(params.get('on_p', 0.65))
        self.off_p = float(params.get('off_p', 0.35))
        self.confirm_n = int(params.get('confirm_n', 2))
        self.clear_n = int(params.get('clear_n', 2))
        self.model_path = params.get('model')
        self._clock = context.clock
        self._predictor: Predictor | None = None
        self._probs = np.zeros((8, 2), np.float32)
        self._on = np.zeros(8, dtype=bool)
        self._high = np.zeros(8, dtype=int)
        self._low = np.zeros(8, dtype=int)
        #: 开机后确认过（有或空）的槽口；没确认全之前不算“全空”。
        self._known = np.zeros(8, dtype=bool)
        # 现场阶段：开机时不知道槽口里的片是哪一轮的，当作在取片，等取空。
        self.phase = PICK
        self._fill_since = 0.0
        self._seen = np.zeros(8, dtype=bool)
        #: 这一轮出片缺的槽口号（取片阶段接着显示）。
        self._missed = ''
        #: 最近变成“有片”的时刻（每个槽口），用来认出“没取空就又出片”。
        self._rose_at = np.full(8, -np.inf)
        #: 取片阶段里确认空过的槽口：只有它们重新有片才算又出片（手挡一下、刚出的片都不算）。
        self._cleared = np.zeros(8, dtype=bool)

    def layout(self) -> SlotLayout:
        """当前槽口锚点与框尺寸（线程安全）。"""

        with self._layout_lock:
            return self._layout

    def set_layout(self, layout: SlotLayout) -> None:
        """热更新槽口锚点与框尺寸，下一帧立即生效，不重载模型。"""

        slots = layout.normalized()
        with self._layout_lock:
            self._layout = layout
            self.slots = slots

    def set_calibrating(self, active: bool) -> None:
        """进入 / 退出标定模式：标定中仍实时算各槽概率，但不推进 SOP、不报警。"""

        active = bool(active)
        with self._layout_lock:
            was = self._calibrating
            self._calibrating = active
            if was and not active:
                self._need_phase_reset = True
        self.set_calibration_pause(active)

    def _reset_slot_state(self) -> None:
        self._on = np.zeros(8, dtype=bool)
        self._high = np.zeros(8, dtype=int)
        self._low = np.zeros(8, dtype=int)
        self._known = np.zeros(8, dtype=bool)
        self.phase = PICK
        self._fill_since = 0.0
        self._seen = np.zeros(8, dtype=bool)
        self._missed = ''
        self._rose_at = np.full(8, -np.inf)
        self._cleared = np.zeros(8, dtype=bool)

    def predict(self, image: np.ndarray) -> np.ndarray:
        """一帧 → ``(8, 2)`` 概率。测试可以换成自己的函数。"""

        with self._layout_lock:
            slots = self.slots
        if self._predictor is None:
            self._predictor = SlotPredictor(self.model_path, slots)
        elif hasattr(self._predictor, 'slots'):
            self._predictor.slots = slots
        return self._predictor(image)

    def _update_slots(self, probs: np.ndarray, now: float) -> None:
        for index in range(8):
            present_p = float(probs[index, CLASS_PRESENT])
            if present_p >= self.on_p:
                self._high[index] += 1
                self._low[index] = 0
                if self._high[index] >= self.confirm_n:
                    self._known[index] = True
                    if not self._on[index]:
                        self._on[index] = True
                        self._rose_at[index] = now
            elif present_p <= self.off_p:
                self._low[index] += 1
                self._high[index] = 0
                if self._low[index] >= self.clear_n:
                    self._known[index] = True
                    self._on[index] = False
            else:
                self._high[index] = 0
                self._low[index] = 0

    @staticmethod
    def _numbers(mask: np.ndarray) -> str:
        return ' '.join(str(index + 1) for index, on in enumerate(mask) if on)

    def _step(self, machine: SopMachine) -> str | None:
        current = machine.current_step
        return None if current is None or machine.halted else current.name

    def _begin_fill(self, now: float, machine: SopMachine) -> list[SopEvent]:
        events: list[SopEvent] = []
        if self._step(machine) == 'pick':  # 放行晚了，上一个节拍还在“取片”：到此结束
            events.extend(machine.pass_current('又出片了'))
        self.phase = FILL
        self._fill_since = now
        self._seen = self._on.copy()
        self._missed = ''
        events.extend(machine.next_cycle())  # 停住时什么也不做
        return events

    def inspect(self, frame, machine: SopMachine):
        now = self._clock()
        with self._layout_lock:
            calibrating = self._calibrating
            need_reset = self._need_phase_reset
            self._need_phase_reset = False
            slots = self.slots
        if need_reset:
            self._reset_slot_state()
        self._probs = np.asarray(self.predict(frame.image), np.float32)
        if calibrating:
            self._on = self._probs[:, CLASS_PRESENT] >= self.on_p
            count = int(self._on.sum())
            overlays = tuple(
                Box(x0, y0, x1, y1, str(index + 1), 'ok' if self._on[index] else 'neutral')
                for index, (x0, y0, x1, y1) in enumerate(slots)
            )
            hud = (('标定中', f'{count} / 8'),)
            return overlays, hud, [], []
        self._update_slots(self._probs, now)
        count = int(self._on.sum())
        events: list[SopEvent] = []

        if self.phase == EMPTY:
            if count:
                events.extend(self._begin_fill(now, machine))
            elif self._step(machine) == 'pick':  # 出片 NG 放行时片已经取空了
                events.extend(machine.pass_current('8 个都取走了'))
        elif self.phase == PICK:
            self._cleared |= self._low >= self.clear_n
            back = self._on & self._cleared & (now - self._rose_at <= self.refill_s)
            refilled = int(back.sum()) >= self.refill_n
            empty = count == 0 and bool(self._known.all())
            if empty or refilled:
                if self._step(machine) == 'pick':
                    left = self._numbers(self._on & ~back)
                    reason = '8 个都取走了' if empty else (f'没取空就又出片了（剩 {left} 号）' if left else '又出片了')
                    events.extend(machine.pass_current(reason))
                self.phase = EMPTY
                if refilled:
                    events.extend(self._begin_fill(now, machine))

        if self.phase == FILL:
            self._seen |= self._on
            missing = self._numbers(~self._seen)
            done = not missing
            late = now - self._fill_since >= self.fill_window_s
            if done or late:
                if self._step(machine) == 'eject':
                    if done:
                        events.extend(machine.pass_current(f'8 个都出了，用了 {now - self._fill_since:.1f} s'))
                    else:
                        events.extend(machine.fail_current(f'出片缺 {missing} 号'))
                self._missed = missing
                self.phase = PICK
                self._cleared = self._low >= self.clear_n
                if count == 0:  # 出片窗口里就全取走了
                    if self._step(machine) == 'pick':
                        events.extend(machine.pass_current('8 个都取走了'))
                    self.phase = EMPTY

        overlays = []
        for index, slot in enumerate(slots):
            x0, y0, x1, y1 = slot
            tone = 'ok' if self._on[index] else 'neutral'
            overlays.append(Box(x0, y0, x1, y1, str(index + 1), tone))
        if self.phase == FILL:
            hud = (('有片', f'{count} / 8'), ('没出', self._numbers(~self._seen) or '无'))
        elif self.phase == PICK:
            hud = (('有片', f'{count} / 8'), ('剩', self._numbers(self._on) or '无'))
            if self._missed:
                hud += (('出片缺', self._missed),)
        else:
            hud = (('有片', f'{count} / 8'),)
        return tuple(overlays), hud, events, []

    def indicators(self) -> tuple[Indicator, ...]:
        """8 盏灯：有片绿；没判有片但概率在两个阈值之间（拿不准）黄；空灰。灯下是有片概率。"""

        lamps = []
        for index in range(8):
            present_p = float(self._probs[index, CLASS_PRESENT])
            if self._on[index]:
                tone = 'ok'
            elif self.off_p < present_p < self.on_p:
                tone = 'warn'
            else:
                tone = 'neutral'
            lamps.append(Indicator(str(index + 1), tone, f'{present_p:.2f}'))
        return tuple(lamps)


__all__ = ['WaferEngine', 'default_slots']

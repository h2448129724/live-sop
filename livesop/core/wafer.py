"""出片检查：模型判断 8 个槽口各自有没有圆片。

每个槽口只出两类概率：空、有片。连续几帧都像有片才算有，连续几帧都像空才算空。
8 个同时有片并稳住一会儿，SOP 的「出片」通过。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from .engine import EngineContext, SopEngineBase
from .overlay import Box
from .sop import SopEvent, SopMachine
from .wafer_infer import CLASS_PRESENT, SlotPredictor
from .wafer_slots import default_slots, layout_from_params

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


class WaferEngine(SopEngineBase):
    """实时给出每个槽口有没有片；8 个都有并稳住 ``stable_s`` 秒则「出片」通过。"""

    name = 'WaferEngine'

    def start(self, context: EngineContext) -> None:
        super().start(context)
        params = context.params
        self.slots = _as_slots(params['slots']) if params.get('slots') else layout_from_params(params).normalized()
        self.stable_s = float(params.get('stable_s', 0.4))
        self.rearm_below = int(params.get('rearm_below', 6))
        self.clear_s = float(params.get('clear_s', 0.6))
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
        self._full_since: float | None = None
        self._clear_since: float | None = None
        # 刚判过「都有片」之后，要先看到槽口空开一会儿才允许下一轮。
        self._armed = True

    def predict(self, image: np.ndarray) -> np.ndarray:
        """一帧 → ``(8, 2)`` 概率。测试可以换成自己的函数。"""

        if self._predictor is None:
            self._predictor = SlotPredictor(self.model_path, self.slots)
        return self._predictor(image)

    def _update_slots(self, probs: np.ndarray) -> None:
        for index in range(8):
            present_p = float(probs[index, CLASS_PRESENT])
            if present_p >= self.on_p:
                self._high[index] += 1
                self._low[index] = 0
                if self._high[index] >= self.confirm_n:
                    self._on[index] = True
            elif present_p <= self.off_p:
                self._low[index] += 1
                self._high[index] = 0
                if self._low[index] >= self.clear_n:
                    self._on[index] = False
            else:
                self._high[index] = 0
                self._low[index] = 0

    def inspect(self, frame, machine: SopMachine):
        now = self._clock()
        self._probs = np.asarray(self.predict(frame.image), np.float32)
        self._update_slots(self._probs)
        present = self._on.tolist()
        count = sum(present)
        events: list[SopEvent] = []

        if count <= self.rearm_below:
            if self._clear_since is None:
                self._clear_since = now
            elif not self._armed and now - self._clear_since >= self.clear_s:
                self._armed = True
        else:
            self._clear_since = None
        if self._armed and count == 8:
            if self._full_since is None:
                self._full_since = now
            elif now - self._full_since >= self.stable_s:
                current = machine.current_step
                if current is not None and current.name == 'eject' and not machine.halted:
                    events.extend(machine.pass_current('8 个位置都有片'))
                    self._armed = False
                    self._full_since = None
        else:
            self._full_since = None

        overlays = []
        for index, slot in enumerate(self.slots):
            x0, y0, x1, y1 = slot
            if present[index]:
                tone, text = 'ok', str(index + 1)
            else:
                tone, text = 'neutral', str(index + 1)
            overlays.append(Box(x0, y0, x1, y1, text, tone))
        missing = ' '.join(str(index + 1) for index, on in enumerate(present) if not on)
        state = '出片' if self._armed else '等挑完'
        hud = ((state, f'{count}/8'), ('缺', missing or '无'))
        return tuple(overlays), hud, events, []


__all__ = ['WaferEngine', 'default_slots']

"""Mock 检测引擎：真算法到位之前的占位，用来把视频、状态机、叠层、告警、界面整条链路跑通。

它做的事：
* 按颜色找橙色手套（合成画面里的“手”；真实画面里戴橙色手套也能找到），给出检测框；
* 画出各步骤的 ROI（当前步骤实线高亮，已完成的变绿）；
* ``auto: true`` 时，手在当前步骤的 ROI 里停留 ``dwell_s`` 秒就判 PASS；没有 ROI 的步骤在 ``fallback_s`` 秒后判 PASS；
* 手先在后面某一步的 ROI 里停留，报“顺序异常”；
* 调试栏的指令（推进、注入 NG / 超时、复位、消音放行）由底座统一执行。
"""

from __future__ import annotations

import cv2
import numpy as np

from .engine import AlarmEvent, EngineContext, SopEngineBase
from .overlay import Box, Overlay, Polygon, point_in_polygon
from .sop import SopEvent, SopMachine, StepState
from .sources import FramePacket
from .wafer import WaferEngine

#: 橙色手套的 HSV 范围（OpenCV：H 0–180）。
GLOVE_LOWER = (5, 150, 150)
GLOVE_UPPER = (22, 255, 255)


def find_glove(image: np.ndarray, *, work_width: int = 320, min_area_ratio: float = 0.0015):
    """在 BGR 图里找最大的一块橙色：返回归一化外框 ``(x0, y0, x1, y1, 面积占比)``，找不到返回 ``None``。"""

    height, width = image.shape[:2]
    scale = work_width / width if width > work_width else 1.0
    small = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, GLOVE_LOWER, GLOVE_UPPER)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    small_h, small_w = mask.shape[:2]
    ratio = cv2.contourArea(contour) / float(small_w * small_h)
    if ratio < min_area_ratio:
        return None
    x, y, w, h = cv2.boundingRect(contour)
    return x / small_w, y / small_h, (x + w) / small_w, (y + h) / small_h, ratio


class MockInspectionEngine(SopEngineBase):
    name = 'MockInspectionEngine'

    def start(self, context: EngineContext) -> None:
        super().start(context)
        params = context.params
        self.auto = bool(params.get('auto', True))
        self.dwell_s = float(params.get('dwell_s', 1.2))
        self.fallback_s = float(params.get('fallback_s', 3.0))
        self.detect = bool(params.get('detect', True))
        self._clock = context.clock
        self._inside: str | None = None  # 手现在停在哪个步骤的 ROI 里
        self._inside_since = 0.0
        self._order_alarmed: str | None = None
        # 刚启动时手可能停在任何地方：第一次判过 PASS 之后（动作与节拍对上了）才检查顺序。
        self._synced = False

    def _apply_commands(self, machine: SopMachine):
        events = super()._apply_commands(machine)
        if any(event.kind == 'cycle_reset' for event in events):
            self._synced = False  # 复位后手不一定在第一步：重新对齐再查顺序
        return events

    def inspect(self, frame: FramePacket, machine: SopMachine):
        now = self._clock()
        events: list[SopEvent] = []
        alarms: list[AlarmEvent] = []
        overlays: list[Overlay] = []

        hand = find_glove(frame.image) if self.detect else None
        center = None
        if hand is not None:
            x0, y0, x1, y1, ratio = hand
            confidence = min(0.99, 0.82 + ratio * 6)
            overlays.append(Box(x0, y0, x1, y1, f'手 {confidence:.2f}', 'ok'))
            center = ((x0 + x1) / 2, (y0 + y1) / 2)

        # 手停在哪个 ROI 里、停了多久
        inside = None
        if center is not None:
            for step in machine.steps:
                if step.roi and point_in_polygon(center[0], center[1], step.roi):
                    inside = step.name
                    break
        if inside != self._inside:
            self._inside, self._inside_since = inside, now
            self._order_alarmed = None if inside is None else self._order_alarmed
        dwell = now - self._inside_since if inside is not None else 0.0

        current = machine.current_step
        if current is not None and not machine.halted:
            if self.auto:
                if current.roi and inside == current.name and dwell >= self.dwell_s:
                    events.extend(machine.pass_current(f'在 ROI 内停留 {dwell:.1f} 秒'))
                    self._synced = True
                    # 手还停在刚完成的这个 ROI 里：不连判两步，也不因为它排在新节拍第一步后面而报顺序异常。
                    self._inside_since = now
                    self._order_alarmed = inside
                elif not current.roi:
                    view = machine.view()
                    elapsed = view.steps[view.current].elapsed_s if view.current is not None else None
                    if elapsed is not None and elapsed >= self.fallback_s:
                        events.extend(machine.pass_current(f'无 ROI，{self.fallback_s:g} 秒后自动通过'))
            current = machine.current_step
            order = [step.name for step in machine.steps]
            if (
                self._synced
                and inside is not None
                and current is not None
                and inside != current.name
                and dwell >= self.dwell_s
                and order.index(inside) > order.index(current.name)
                and self._order_alarmed != inside
            ):
                label = next(step.label for step in machine.steps if step.name == inside)
                alarms.append(
                    AlarmEvent('order', '顺序异常', f'先到了「{label}」，当前应为「{current.label}」', 'warn')
                )
                self._order_alarmed = inside

        view = machine.view()
        for index, step in enumerate(machine.steps):
            if not step.roi:
                continue
            state = view.steps[index].state
            if index == view.current:
                tone = {StepState.NG: 'ng', StepState.TIMEOUT: 'warn'}.get(state, 'accent')
                overlays.insert(0, Polygon(step.roi, f'ROI {step.label}', tone, dashed=False))
            else:
                tone = 'ok' if state == StepState.PASS else 'roi'
                overlays.insert(0, Polygon(step.roi, f'ROI {step.label}', tone, dashed=True))

        hud = (('引擎', 'Mock'), ('手', '已找到' if hand is not None else '未找到'))
        return tuple(overlays), hud, events, alarms


ENGINES = {'mock': MockInspectionEngine, 'wafer': WaferEngine}


def create_engine(kind: str):
    try:
        return ENGINES[kind]()
    except KeyError:
        raise ValueError(f'不认识的引擎 {kind!r}，可用：{sorted(ENGINES)}') from None


__all__ = ['ENGINES', 'MockInspectionEngine', 'WaferEngine', 'create_engine', 'find_glove']

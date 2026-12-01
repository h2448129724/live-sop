from datetime import datetime

import numpy as np

from livesop.core.engine import EngineContext
from livesop.core.mock_engine import create_engine
from livesop.core.overlay import Box
from livesop.core.sop import StepSpec, StepState
from livesop.core.sources import FramePacket
from livesop.core.wafer import WaferEngine
from tests.conftest import FakeClock

STEP = (StepSpec('eject', '出片', 30),)


def packet(seq: int) -> FramePacket:
    return FramePacket(seq, np.zeros((32, 32, 3), np.uint8), 0.0, datetime.now(), 'test')


class ScriptedSlots:
    """按测试脚本给出每个槽口的概率，不加载模型。"""

    def __init__(self) -> None:
        self.filled: set[int] = set()

    def __call__(self, _image: np.ndarray) -> np.ndarray:
        probs = np.zeros((8, 2), np.float32)
        for index in range(8):
            if index in self.filled:
                probs[index] = (0.1, 0.9)
            else:
                probs[index] = (0.9, 0.1)
        return probs


def started(clock: FakeClock) -> tuple[WaferEngine, ScriptedSlots]:
    engine = WaferEngine()
    engine.start(EngineContext('main', STEP, None, {'stable_s': 0.4, 'clear_s': 0.6}, clock))
    script = ScriptedSlots()
    engine.predict = script
    return engine, script


def show(engine: WaferEngine, script: ScriptedSlots, seq: int, frames: int = 1):
    result = None
    for offset in range(frames):
        result = engine.process(packet(seq + offset))
    return result


def test_all_eight_stable_passes_once_then_waits_for_them_to_leave():
    clock = FakeClock()
    engine, script = started(clock)
    script.filled = set(range(8))
    show(engine, script, 1, 2)  # 连续两帧才确认有片
    clock.advance(0.5)
    result = show(engine, script, 10)
    assert result.sop.passed == 1
    assert result.sop.done and result.sop.steps[0].state == StepState.PASS  # 停在“出片完成”，不马上开始下一轮
    assert result.hud[0] == ('有片', '8 / 8')
    assert sum(isinstance(item, Box) and item.tone == 'ok' for item in result.overlays) == 8

    clock.advance(0.5)
    result = show(engine, script, 20)
    assert result.sop.passed == 1  # 片还在，不能把下一轮也算通过

    script.filled = set()
    show(engine, script, 30)  # 只空一帧，确认状态还在
    script.filled = set(range(8))
    clock.advance(0.5)
    result = show(engine, script, 40)
    assert result.sop.passed == 1

    script.filled = set()
    show(engine, script, 50, 2)  # 连续两帧空，槽口确认变空
    clock.advance(0.7)
    result = show(engine, script, 60)  # 空开够久，开始下一轮
    assert not result.sop.done and result.sop.cycle_index == 2 and result.sop.cycle_elapsed_s == 0
    script.filled = set(range(8))
    show(engine, script, 70, 2)
    clock.advance(0.5)
    result = show(engine, script, 80)
    assert result.sop.passed == 2


def test_seven_present_stays_running_and_names_the_gap():
    clock = FakeClock()
    engine, script = started(clock)
    script.filled = {0, 1, 2, 3, 4, 5, 6}
    show(engine, script, 1, 2)
    clock.advance(1.0)
    result = show(engine, script, 10)
    assert result.sop.steps[0].state == StepState.RUNNING
    assert result.hud == (('有片', '7 / 8'), ('缺', '8'))
    assert [lamp.tone for lamp in result.indicators] == ['ok'] * 7 + ['neutral']


def test_one_uncertain_frame_does_not_flip_a_filled_slot():
    clock = FakeClock()
    engine, script = started(clock)
    script.filled = {0}
    show(engine, script, 1, 2)
    assert engine._on[0]

    def half(_image: np.ndarray) -> np.ndarray:
        probs = np.zeros((8, 2), np.float32)
        probs[:, 0] = 0.5
        probs[:, 1] = 0.5
        return probs

    engine.predict = half
    show(engine, script, 10)
    assert engine._on[0]


def test_create_engine_wafer():
    assert isinstance(create_engine('wafer'), WaferEngine)


def test_anchors_in_params_move_the_boxes():
    engine = WaferEngine()
    params = {'anchors': [[100, 200]] * 8, 'frame': [1280, 720], 'box': [18, 4, 48]}
    engine.start(EngineContext('main', STEP, None, params, FakeClock()))
    x0, y0, x1, y1 = engine.slots[0]
    assert x0 == (100 - 18) / 1280
    assert y0 == (200 - 4) / 720
    assert x1 == (100 + 18) / 1280
    assert y1 == (200 + 48) / 720

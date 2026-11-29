from datetime import datetime

import numpy as np
import pytest

from livesop.core.engine import EngineCommand, EngineContext
from livesop.core.mock_engine import MockInspectionEngine, create_engine, find_glove
from livesop.core.overlay import Box, Polygon, rect_polygon
from livesop.core.sop import StepSpec, StepState
from livesop.core.sources import GLOVE_BGR, SYNTHETIC_STATIONS
from tests.conftest import FakeClock

STEPS = tuple(StepSpec(name.lower(), name, 20, rect_polygon(*rect)) for name, rect in SYNTHETIC_STATIONS[:3])


def frame_with_glove(seq, center):
    image = np.full((180, 320, 3), 60, np.uint8)
    if center is not None:
        import cv2

        cv2.circle(image, (round(center[0] * 320), round(center[1] * 180)), 10, GLOVE_BGR, -1)
    from livesop.core.sources import FramePacket

    return FramePacket(seq, image, 0.0, datetime.now(), 'test')


def station_center(index):
    x0, y0, x1, y1 = SYNTHETIC_STATIONS[index][1]
    return (x0 + x1) / 2, (y0 + y1) / 2


def started_engine(clock, **params):
    engine = MockInspectionEngine()
    engine.start(EngineContext('main', STEPS, None, {'dwell_s': 1.0, **params}, clock))
    return engine


def test_find_glove():
    assert find_glove(frame_with_glove(1, None).image) is None
    x0, y0, x1, y1, _ratio = find_glove(frame_with_glove(1, (0.5, 0.5)).image)
    assert x0 < 0.5 < x1 and y0 < 0.5 < y1


def test_dwell_in_current_roi_passes_step():
    clock = FakeClock()
    engine = started_engine(clock)
    seq = 0
    for _ in range(3):
        seq += 1
        result = engine.process(frame_with_glove(seq, station_center(0)))
        clock.advance(0.6)
    assert result.sop.steps[0].state == StepState.PASS
    assert result.sop.steps[1].state == StepState.RUNNING
    assert any(isinstance(item, Box) for item in result.overlays)
    assert sum(isinstance(item, Polygon) for item in result.overlays) == 3


def test_commands_inject_ng_release_and_alarm():
    clock = FakeClock()
    engine = started_engine(clock, auto=False)
    engine.process(None)
    engine.command(EngineCommand('inject_ng', '漏装'))
    result = engine.process(None)
    assert result.sop.halted and result.sop.steps[0].state == StepState.NG
    assert [(alarm.kind, alarm.detail) for alarm in result.alarms] == [('ng', '漏装')]
    engine.command(EngineCommand('release'))
    result = engine.process(None)
    assert result.sop.steps[0].state == StepState.RELEASED and result.sop.current == 1


def test_timeout_raises_alarm():
    clock = FakeClock()
    engine = started_engine(clock, auto=False)
    engine.process(None)
    clock.advance(21)
    result = engine.process(None)
    assert result.sop.steps[0].state == StepState.TIMEOUT
    assert result.alarms[0].kind == 'timeout'


def test_order_alarm_only_after_synced():
    clock = FakeClock()
    engine = started_engine(clock)
    seq = 0

    def feed(index, seconds):
        nonlocal seq
        alarms = []
        for _ in range(round(seconds / 0.5)):
            seq += 1
            alarms.extend(engine.process(frame_with_glove(seq, station_center(index))).alarms)
            clock.advance(0.5)
        return alarms

    assert feed(2, 2.0) == []  # 刚启动就停在第三步：还没对齐，不报
    feed(0, 1.5)  # 第一步通过，对齐了
    alarms = feed(2, 2.0)  # 跳过第二步，直接去第三步
    assert [alarm.kind for alarm in alarms] == ['order']


def test_engine_result_keeps_last_frame_seq_without_new_frame():
    clock = FakeClock()
    engine = started_engine(clock)
    engine.process(frame_with_glove(7, None))
    assert engine.process(None).frame_seq == 7


def test_create_engine_unknown_kind():
    assert isinstance(create_engine('mock'), MockInspectionEngine)
    with pytest.raises(ValueError):
        create_engine('yolo')

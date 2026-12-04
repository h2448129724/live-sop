from datetime import datetime

import numpy as np
import pytest

from livesop.core.config import load_config
from livesop.core.engine import EngineCommand, EngineContext
from livesop.core.mock_engine import create_engine
from livesop.core.overlay import Box
from livesop.core.sop import StepSpec, StepState
from livesop.core.sources import FramePacket
from livesop.core.wafer import WaferEngine
from livesop.core.wafer_slots import (
    INPUT_H,
    INPUT_W,
    SlotLayout,
    crop_slot_contexts,
    default_layout,
    load_layout,
    parse_roi_sizes,
    sample_roi_from_context,
    save_layout_override,
)
from tests.conftest import FakeClock

STEPS = (StepSpec('eject', '出片', 10), StepSpec('pick', '取片', 60))
ALL = set(range(8))


def packet(seq: int) -> FramePacket:
    return FramePacket(seq, np.zeros((32, 32, 3), np.uint8), 0.0, datetime.now(), 'test')


class ScriptedSlots:
    """按测试脚本给出每个槽口的概率，不加载模型。"""

    def __init__(self) -> None:
        self.filled: set[int] = set()

    def __call__(self, _image: np.ndarray) -> np.ndarray:
        probs = np.zeros((8, 2), np.float32)
        for index in range(8):
            probs[index] = (0.1, 0.9) if index in self.filled else (0.9, 0.1)
        return probs


class Rig:
    def __init__(self, clock: FakeClock, hold: bool = True, **params) -> None:
        self.clock = clock
        self.engine = WaferEngine()
        params = {'fill_window_s': 1.5, **params}
        self.engine.start(EngineContext('main', STEPS, None, params, clock, hold_on_ng=hold))
        self.script = ScriptedSlots()
        self.engine.predict = self.script
        self.seq = 0
        self.cycles = []
        self.alarms = []

    def show(self, filled: set[int], frames: int = 2, dt: float = 0.04):
        """槽口状态保持 ``frames`` 帧（默认两帧，够确认）。"""

        self.script.filled = set(filled)
        result = None
        for _ in range(frames):
            self.clock.advance(dt)
            self.seq += 1
            result = self.engine.process(packet(self.seq))
            if result.cycle:
                self.cycles.append(result.cycle)
            self.alarms.extend(result.alarms)
        return result


def test_cycle_runs_from_first_wafer_to_all_taken():
    rig = Rig(FakeClock())
    result = rig.show(set())  # 开机：槽口空，空闲
    assert result.sop.idle and result.sop.cycle_index == 0
    assert result.hud == (('有片', '0 / 8'),)

    result = rig.show({1, 2, 5})  # 第一片露头：节拍开始，出片中
    began = rig.clock()
    assert not result.sop.idle and result.sop.current == 0
    assert result.hud == (('有片', '3 / 8'), ('没出', '1 4 5 7 8'))
    result = rig.show(ALL - {0})  # 第 1 片还没露头
    assert result.sop.current == 0
    rig.show(ALL - {7})  # 第 1 片出来了，第 8 片被手挡住：都出现过就算出齐
    result = rig.show(ALL - {7})
    assert result.sop.current == 1 and result.sop.steps[0].state == StepState.PASS
    assert result.hud == (('有片', '7 / 8'), ('剩', '1 2 3 4 5 6 7'))
    assert sum(isinstance(item, Box) and item.tone == 'ok' for item in result.overlays) == 7

    for left in range(1, 7):  # 从左往右取（8 号一直被挡着）
        result = rig.show(set(range(left, 7)), frames=10)
        assert result.sop.current == 1 and not rig.cycles
    result = rig.show(set())
    assert result.sop.idle and result.sop.passed == 1
    (cycle,) = rig.cycles
    assert cycle.verdict == 'pass' and cycle.steps[1].reason == '8 个都取走了'
    assert cycle.duration_s == pytest.approx(rig.clock() - began)  # 第一片露头 → 全部取走

    rig.clock.advance(5)  # 两轮之间不计时
    result = rig.show(set())
    assert result.sop.idle and result.sop.cycle_elapsed_s == pytest.approx(cycle.duration_s)
    result = rig.show(ALL)
    assert result.sop.cycle_index == 2 and result.sop.current == 1  # 一下全出：出片当场通过


def test_missing_slot_fails_eject_after_window():
    rig = Rig(FakeClock())
    rig.show(set())
    rig.show(ALL - {3})
    result = rig.show(ALL - {3}, frames=40)  # 1.6 s 还没见过 4 号
    assert result.sop.halted and result.sop.steps[0].state == StepState.NG
    assert [alarm.title for alarm in rig.alarms] == ['出片 NG']
    assert rig.alarms[0].detail == '出片缺 4 号'

    result = rig.show(set())  # 停住期间片都取走了
    assert result.sop.halted
    rig.engine.command(EngineCommand('release'))
    result = rig.show(set())  # 放行后进“取片”，片早就空了：节拍结束，记 NG
    assert result.sop.idle and result.sop.failed == 1
    assert rig.cycles[-1].verdict == 'ng'

    result = rig.show(ALL)  # 下一轮照常
    assert result.sop.cycle_index == 2 and result.sop.current == 1


def test_missing_slot_without_hold_alarms_and_carries_on():
    rig = Rig(FakeClock(), hold=False)
    rig.show(set())
    rig.show(ALL - {3})
    result = rig.show(ALL - {3}, frames=40)
    assert not result.sop.halted and result.sop.current == 1  # 只报警，接着看取片
    assert [alarm.detail for alarm in rig.alarms] == ['出片缺 4 号']
    assert result.hud == (('有片', '7 / 8'), ('剩', '1 2 3 5 6 7 8'), ('出片缺', '4'))
    result = rig.show(set())
    assert result.sop.idle and result.sop.failed == 1 and rig.cycles[-1].verdict == 'ng'
    result = rig.show(ALL)  # 自动下一轮
    assert result.sop.cycle_index == 2 and result.sop.current == 1 and len(result.hud) == 2


def test_refill_before_empty_ends_the_cycle_and_starts_the_next():
    rig = Rig(FakeClock())
    rig.show(set())
    rig.show(ALL)
    rig.show({7}, frames=10)  # 取到只剩 8 号
    result = rig.show({0, 1, 2, 7})  # 1 2 3 号一起冒出来：又出片了
    assert len(rig.cycles) == 1 and rig.cycles[0].steps[1].reason == '没取空就又出片了（剩 8 号）'
    assert result.sop.cycle_index == 2 and result.sop.current == 0
    result = rig.show(ALL)
    assert result.sop.current == 1


def test_hand_flicker_does_not_count_as_refill():
    rig = Rig(FakeClock())
    rig.show(set())
    rig.show(ALL)
    rig.show({5, 6, 7}, frames=10)
    rig.show({4, 5, 6, 7})  # 手挡一下：一个槽口反复
    rig.show({5, 6, 7})
    result = rig.show({3, 5, 6, 7})
    assert not rig.cycles and result.sop.cycle_index == 1 and result.sop.current == 1


def test_startup_with_wafers_waits_for_them_to_clear():
    rig = Rig(FakeClock())
    result = rig.show({2, 3, 4, 5, 6, 7})  # 开机时正在取片
    assert result.sop.idle and result.hud[1][0] == '剩'
    result = rig.show({6, 7}, frames=10)
    assert result.sop.idle
    rig.show(set())
    result = rig.show(ALL)
    assert result.sop.cycle_index == 1 and result.sop.current == 1 and not rig.cycles


def test_lamps_and_uncertain_frames():
    rig = Rig(FakeClock())
    rig.show(set())
    result = rig.show(set(range(7)))
    assert [lamp.tone for lamp in result.indicators] == ['ok'] * 7 + ['neutral']

    def half(_image: np.ndarray) -> np.ndarray:
        return np.full((8, 2), 0.5, np.float32)

    rig.engine.predict = half
    result = rig.engine.process(packet(99))
    assert rig.engine._on[0]  # 拿不准的一帧不翻转
    assert result.indicators[7].tone == 'warn'


def test_wafer_needs_eject_and_pick_steps():
    with pytest.raises(ValueError, match='eject'):
        WaferEngine().start(EngineContext('main', (StepSpec('eject', '出片', 10),), None, {}, FakeClock()))


def test_create_engine_wafer():
    assert isinstance(create_engine('wafer'), WaferEngine)


def test_anchors_in_params_move_the_boxes():
    # 新格式：box: [宽, 高]（以锚点为中心）
    engine = WaferEngine()
    params = {'anchors': [[100, 200]] * 8, 'frame': [1280, 720], 'box': [36, 52]}
    engine.start(EngineContext('main', STEPS, None, params, FakeClock()))
    x0, y0, x1, y1 = engine.slots[0]
    assert x0 == pytest.approx((100 - 18) / 1280)
    assert y0 == pytest.approx((200 - 26) / 720)
    assert x1 == pytest.approx((100 + 18) / 1280)
    assert y1 == pytest.approx((200 + 26) / 720)

    # 兼容旧格式：box: [半宽, 上延, 下延]（槽顶锚点自动换算为等价中心锚点与宽高）
    legacy = WaferEngine()
    legacy_params = {'anchors': [[100, 200]] * 8, 'frame': [1280, 720], 'box': [18, 4, 48]}
    legacy.start(EngineContext('main', STEPS, None, legacy_params, FakeClock()))
    lx0, ly0, lx1, ly1 = legacy.slots[0]
    assert lx0 == pytest.approx((100 - 18) / 1280)
    assert ly0 == pytest.approx((200 - 4) / 720)
    assert lx1 == pytest.approx((100 + 18) / 1280)
    assert ly1 == pytest.approx((200 + 48) / 720)
    assert (legacy.layout().box_w, legacy.layout().box_h) == (36, 52)


def test_slot_layout_edits_and_interpolation():
    layout = default_layout()
    moved = layout.with_anchor(0, -10, 9999)
    assert moved.anchors[0] == (0, 719)
    assert moved.anchors[1:] == layout.anchors[1:]

    shifted = layout.shift(10, -5)
    assert shifted.anchors[0] == (layout.anchors[0][0] + 10, layout.anchors[0][1] - 5)
    assert shifted.anchors[-1] == (layout.anchors[-1][0] + 10, layout.anchors[-1][1] - 5)

    ends = SlotLayout(((100, 400),) + ((0, 0),) * 6 + ((800, 470),))
    interp = ends.interpolate_between_ends()
    assert interp.anchors[0] == (100, 400)
    assert interp.anchors[-1] == (800, 470)
    assert interp.anchors[1] == (200, 410)
    assert interp.anchors[4] == (500, 440)

    resized = layout.with_size(48, 66)
    assert (resized.box_w, resized.box_h) == (48, 66)


def test_multi_roi_context_cropping_and_size_parsing():
    assert parse_roi_sizes('28x40, 36×52, 48x68') == ((28, 40), (36, 52), (48, 68))
    with pytest.raises(ValueError):
        parse_roi_sizes('36')

    image = np.zeros((360, 640, 3), np.uint8)
    # 在第一个槽口中心画一块亮色，检验不同宽/高倍率裁剪都能切出有效网络输入尺寸
    layout = default_layout()
    cx, cy = layout.anchors[0]
    px, py = round(cx * 640 / layout.frame_w), round(cy * 360 / layout.frame_h)
    image[py - 10 : py + 10, px - 6 : px + 6] = 220
    contexts = crop_slot_contexts(image, layout, context_scale=2.2)
    assert contexts.shape == (8, 128, 96, 3)

    for sw, sh in ((0.7, 0.7), (1.0, 1.0), (1.4, 1.4), (1.3, 0.8)):
        crop = sample_roi_from_context(
            contexts[0], context_scale=2.2, scale_w=sw, scale_h=sh, shift_x=0.05, shift_y=-0.05
        )
        assert crop.shape == (INPUT_H, INPUT_W, 3) and crop.dtype == np.uint8
        assert crop.max() > 150


def test_save_layout_override_preserves_other_local_keys_and_reloads(tmp_path):
    cfg = tmp_path / 'configs' / 'wafer.yaml'
    cfg.parent.mkdir(parents=True)
    cfg.write_text(
        'channels:\n'
        '  main: {source: "synthetic:"}\n'
        'engine:\n'
        '  kind: wafer\n'
        '  params:\n'
        '    fill_window_s: 1.5\n'
        '    frame: [1280, 720]\n'
        '    box: [36, 52]\n'
        '    anchors:\n'
        '      - [300, 512]\n'
        '      - [390, 512]\n'
        '      - [480, 512]\n'
        '      - [570, 512]\n'
        '      - [660, 512]\n'
        '      - [750, 512]\n'
        '      - [840, 512]\n'
        '      - [930, 512]\n'
        'sop:\n'
        '  steps:\n'
        '    - {name: eject, label: 出片, timeout_s: 10}\n'
        '    - {name: pick, label: 取片, timeout_s: 60}\n',
        encoding='utf-8',
    )
    local = tmp_path / 'configs' / 'wafer.local.yaml'
    local.write_text(
        'channels:\n'
        '  main:\n'
        '    source: "rtsp://user:pass@192.168.1.64:554/stream"\n'
        'engine:\n'
        '  params:\n'
        '    fill_window_s: 2.0\n',
        encoding='utf-8',
    )
    updated = default_layout().shift(12, -8).with_size(44, 60)
    saved_path = save_layout_override(cfg, updated)
    assert saved_path == local
    text = local.read_text(encoding='utf-8')
    assert '# 槽1' in text and '# 槽8' in text
    assert 'box: [44, 60]' in text
    assert 'rtsp://user:pass@192.168.1.64:554/stream' in text

    reloaded = load_config(cfg)
    assert reloaded.channels[0].source == 'rtsp://user:pass@192.168.1.64:554/stream'
    assert reloaded.engine.params['fill_window_s'] == 2.0
    assert load_layout(cfg) == updated


def test_wafer_calibration_hot_updates_without_triggering_sop_or_alarms():
    rig = Rig(FakeClock())
    rig.show(set())

    # 进入标定：单帧即时反馈有片，但绝不开启节拍、不触发告警
    rig.engine.set_calibrating(True)
    new_layout = default_layout().with_anchor(0, 120, 240)
    rig.engine.set_layout(new_layout)
    result = rig.show({0, 2}, frames=1)
    assert result.sop.idle and not rig.alarms
    assert result.hud == (('标定中', '2 / 8'),)
    assert result.indicators[0].tone == 'ok' and result.indicators[1].tone == 'neutral'
    first_box = result.overlays[0]
    assert isinstance(first_box, Box)
    assert first_box.x0 == pytest.approx((120 - new_layout.box_w / 2.0) / new_layout.frame_w)

    # 长时间停留也不会产生超时告警
    result = rig.show({0}, frames=50)
    assert not rig.alarms and not result.sop.halted

    # 退出标定后恢复正常节拍逻辑
    rig.engine.set_calibrating(False)
    rig.show(set())
    result = rig.show(ALL)
    assert result.sop.cycle_index == 1 and result.sop.current == 1

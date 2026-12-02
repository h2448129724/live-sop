"""画面下方的状态条：用时条的刻度与颜色、正常 / 横幅几种状态。"""

import pytest

pytest.importorskip('PySide6')

from PySide6.QtWidgets import QApplication  # noqa: E402

from livesop.ui.sop_strip import SopStrip, time_bar_scale, time_tone  # noqa: E402


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def test_time_bar_scale_and_tone():
    assert time_bar_scale(3, 6, 90) == (12, 0.5)  # 满格 = 标准两倍，标准线在中间
    assert time_bar_scale(3, 6, 8) == (8, 0.75)  # 不超过超时
    assert time_bar_scale(3, None, 90) == (90, None)  # 没有标准：按超时画，不画标准线
    assert time_bar_scale(3, None, None) == (None, None)
    assert time_tone(5, 6, 90) == 'accent'
    assert time_tone(7, 6, 90) == 'warn'
    assert time_tone(75, 6, 90) == 'ng'


def channel(**sop):
    base = {
        'steps': [{'label': '出片'}],
        'step_index': 0,
        'idle': False,
        'halted': False,
        'paused': False,
        'cycle_elapsed': 4.2,
        'standard': 6.5,
        'timeout': 90.0,
        'last_verdict': 'PASS',
        'last_duration': 6.2,
        'passed': 12,
        'failed': 0,
        'halt_text': '',
        'halt_reason': '',
        'halt_tone': 'neutral',
    }
    base.update(sop)
    return {
        'state': 'connected',
        'state_text': '已连接',
        'detail': '',
        'hud': [('有片', '6 / 8'), ('缺', '7 8')],
        'indicators': [(str(i + 1), 'ok', '0.99') for i in range(6)]
        + [('7', 'warn', '0.50'), ('8', 'neutral', '0.02')],
        'sop': base,
    }


def test_normal_strip(app):
    strip = SopStrip()
    strip.show_channel(channel())
    assert strip.mode == 'normal'
    assert (strip.step_hint.text(), strip.step_name.text()) == ('第 1 步', '出片')
    assert strip.big.text() == '6 / 8' and strip.small.text() == '缺 7 8'
    assert strip.time_left.text() == '用时 4.2 s' and strip.time_right.text() == '标准 6.5 s · 超时 90 s'
    assert strip.tally.text() == '上轮 PASS 6.2 s · PASS 12 · NG 0'
    assert [item[1] for item in strip.segments.items][-2:] == ['warn', 'neutral']
    strip.set_large(True)
    strip.show_channel(channel())
    assert strip.segments.height() == 72


def test_idle_between_cycles(app):
    strip = SopStrip()
    strip.show_channel(channel(idle=True, step_index=None))
    assert strip.mode == 'normal'
    assert (strip.step_hint.text(), strip.step_name.text()) == ('等下一轮', '等出片')
    assert strip.time_left.text() == '两轮之间不计时' and strip.time_bar.elapsed == 0
    assert strip.time_right.text() == '标准 6.5 s'


def test_banners(app):
    strip = SopStrip()
    strip.show_channel(channel(halted=True, halt_text='出片 超时', halt_reason='超过 90 秒', halt_tone='warn'))
    assert strip.banner_title.text() == '出片 超时' and strip.banner_note.text() == '超过 90 秒'
    assert not strip.release_button.isHidden() and not strip.reset_button.isHidden()
    lost = channel(paused=True)
    lost.update(state='reconnecting', detail='摄像头断流')
    strip.show_channel(lost)
    assert strip.banner_title.text() == '没有画面' and '计时暂停 4.2 s' in strip.banner_note.text()
    strip.show_channel(channel())
    assert strip.mode == 'normal'

"""界面冒烟：离屏跑起主窗口，画面、叠层、面板、视图切换、按钮、关闭都走一遍。"""

import time
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip('PySide6')

from PySide6.QtWidgets import QApplication  # noqa: E402

from livesop.core.config import load_config  # noqa: E402
from livesop.core.host import LiveHost  # noqa: E402
from livesop.ui.main_window import MainWindow  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def pump(app, seconds, until=None):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        if until is not None and until():
            return True
        time.sleep(0.01)
    return until is None


def make_window(tmp_path, name='demo.yaml', view=None):
    config = load_config(ROOT / 'configs' / name)
    config = replace(config, alarms=replace(config.alarms, directory=tmp_path / 'alarms'))
    host = LiveHost(config)
    host.start()
    window = MainWindow(host, view=view)
    window.resize(1280, 800)
    window.show()
    return host, window


def test_workbench_shows_frames_overlays_and_handles_buttons(app, tmp_path):
    host, window = make_window(tmp_path)
    try:
        assert pump(app, 5, lambda: window.canvas.shown_seq > 0 and window.canvas._overlays)
        # 画面为主：状态条在下面，抽屉默认收起
        assert pump(app, 3, lambda: window.strip.mode == 'normal')  # 面板每 250 ms 刷新一次
        assert window.strip.isVisible()
        assert window.strip.step_name.text() == '取件'
        assert not any(drawer.isVisible() for drawer in window.drawers.values())
        assert window.canvas.width() > window.strip.width() * 0.9

        window.debug_button.click()
        assert window.drawers['debug'].isVisible() and window.debug_bar.isVisible()
        assert window.sop_panel.cycle_chip.text()
        window.debug_bar.command.emit('inject_ng')
        # 停住：状态条换成横幅，带放行 / 复位；告警按钮变成“告警 1”
        assert pump(app, 3, lambda: window.strip.mode == 'banner' and window.strip.release_button.isVisible())
        assert 'NG' in window.strip.banner_title.text()
        assert pump(app, 3, lambda: window.alarm_button.text() == '告警 1')
        window.strip.release_clicked.emit()
        assert pump(app, 3, lambda: window.strip.mode == 'normal')

        window.alarm_button.click()  # 同时只开一个抽屉
        assert window.drawers['alarms'].isVisible() and not window.drawers['debug'].isVisible()
        assert pump(app, 3, lambda: window.alarm_panel.list.count() > 0)
        window.alarm_button.click()
        assert not window.drawers['alarms'].isVisible()

        window.set_view('board')
        assert not window.debug_button.isVisible() and window.alarm_button.isVisible()
        assert window.source_picker.isVisible() and window.strip.isVisible()
    finally:
        assert window.shutdown()


def test_grid_view_renders_all_channels(app, tmp_path):
    host, window = make_window(tmp_path, 'demo-grid.yaml')
    try:
        assert pump(app, 6, lambda: all(cell.canvas.shown_seq > 0 for cell in window.cells.values()))
        assert len(window.cells) == 4
        window._open_channel('s3')
        assert window._view == 'workbench' and window._focus == 's3'
        assert pump(app, 3, lambda: window.canvas.shown_seq > 0)
    finally:
        assert window.shutdown()

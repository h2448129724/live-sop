"""界面冒烟：离屏跑起主窗口，画面、叠层、面板、视图切换、按钮、关闭都走一遍。"""

import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('PySide6')

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from livesop.core.config import load_config  # noqa: E402
from livesop.core.host import LiveHost  # noqa: E402
from livesop.core.wafer_slots import load_layout  # noqa: E402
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
        assert not window.calibrate_button.isVisible()
        assert window.source_picker.isVisible() and window.strip.isVisible()
    finally:
        assert window.shutdown()


def test_wafer_calibration_drawer_edits_freezes_and_saves(app, tmp_path):
    cfg = tmp_path / 'configs' / 'wafer.yaml'
    cfg.parent.mkdir(parents=True)
    cfg.write_text(
        'title: 出片测试\n'
        'view: workbench\n'
        'display_fps: 25\n'
        'channels:\n'
        '  main: {label: 出片工位, source: "synthetic:"}\n'
        'engine:\n'
        '  kind: wafer\n'
        '  params:\n'
        '    frame: [1280, 720]\n'
        '    box: [36, 52]\n'
        '    anchors:\n'
        '      - [300, 490]\n'
        '      - [390, 490]\n'
        '      - [480, 490]\n'
        '      - [570, 490]\n'
        '      - [660, 490]\n'
        '      - [750, 490]\n'
        '      - [840, 490]\n'
        '      - [930, 490]\n'
        'sop:\n'
        '  steps:\n'
        '    - {name: eject, label: 出片, timeout_s: 10}\n'
        '    - {name: pick, label: 取片, timeout_s: 60}\n'
        'alarms:\n'
        '  directory: alarms\n',
        encoding='utf-8',
    )
    config = load_config(cfg)
    host = LiveHost(config)
    # 避免单测依赖 ONNX 文件
    host.channels['main'].engine.predict = lambda _image: np.tile(np.array([[0.2, 0.8]], np.float32), (8, 1))
    host.start()
    window = MainWindow(host, view='workbench')
    window.resize(1280, 800)
    window.show()
    try:
        assert pump(app, 5, lambda: window.canvas.shown_seq > 0)
        assert window.calibrate_button.isVisible()

        window.calibrate_button.click()
        app.processEvents()
        assert window.calibration_panel.isVisible()
        assert window.canvas.geometry().right() < window.calibration_panel.geometry().left()
        assert host.channels['main'].is_calibrating()
        assert window.canvas._calib_layout is not None

        # 定格画面
        window.calibration_panel.freeze_button.click()
        assert host.is_frozen('main')
        assert window.calibration_panel.freeze_button.text() == '恢复实时'

        # 通过微调框改 1 号槽 + 键盘右移 5px（Shift+Right）+ 改 ROI 宽高
        window.calibration_panel.anchor_spins[0][0].setValue(310)
        assert host.slot_layout('main').anchors[0] == (310, 490)
        window.canvas.keyPressEvent(
            QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
        )
        assert host.slot_layout('main').anchors[0] == (315, 490)
        window.calibration_panel.width_spin.setValue(44)
        window.calibration_panel.height_spin.setValue(60)
        assert (host.slot_layout('main').box_w, host.slot_layout('main').box_h) == (44, 60)

        # 整体平移 + 首尾等分
        window.calibration_panel.move_all_button.click()
        window.canvas.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Up, Qt.KeyboardModifier.NoModifier))
        assert host.slot_layout('main').anchors[0] == (315, 489)
        assert host.slot_layout('main').anchors[7] == (930, 489)

        # 保存到 wafer.local.yaml
        window.calibration_panel.save_button.click()
        saved = load_layout(cfg)
        assert saved.anchors[0] == (315, 489)
        assert (saved.box_w, saved.box_h) == (44, 60)
        assert window.calibration_panel.status_chip.text() == '已保存'

        # 再改一点然后点恢复原值
        window.calibration_panel.anchor_spins[1][0].setValue(410)
        assert host.slot_layout('main').anchors[1][0] == 410
        window.calibration_panel.revert_button.click()
        assert host.slot_layout('main').anchors[1][0] == saved.anchors[1][0]

        # 无未保存改动时点退出直接关闭并解除定格
        window.calibration_panel.close_button.click()
        assert not window.calibration_panel.isVisible()
        assert not host.channels['main'].is_calibrating()
        assert not host.is_frozen('main')

        # 看板视图隐藏标定按钮
        window.set_view('board')
        assert not window.calibrate_button.isVisible()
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


def test_settings_dialog_toggles_recording_and_rtsp(app, tmp_path):
    cfg = tmp_path / 'configs' / 'demo.yaml'
    cfg.parent.mkdir(parents=True)
    cfg.write_text(
        'title: 录像设置测试\n'
        'view: workbench\n'
        'display_fps: 25\n'
        'channels:\n'
        '  main: {label: 测试通道, source: "synthetic:"}\n'
        'sop:\n'
        '  steps: [{name: pick, label: 取件, timeout_s: 20}]\n'
        'alarms: {directory: alarms}\n',
        encoding='utf-8',
    )
    config = load_config(cfg)
    host = LiveHost(config)
    host.start()
    window = MainWindow(host, view='workbench')
    window.resize(1280, 800)
    window.show()
    try:
        assert pump(app, 5, lambda: window.canvas.shown_seq > 0)
        assert not window.rec_button.isVisible()
        assert window.settings_button.isVisible()

        rec_dir = tmp_path / 'recordings'
        dialog = window.create_settings_dialog()
        dialog.raw_checkbox.setChecked(True)
        dialog.predicted_checkbox.setChecked(True)
        dialog.dir_edit.setText(str(rec_dir))
        dialog.fps_spin.setValue(15)
        auto_idx = dialog.transport_combo.findData('auto')
        dialog.transport_combo.setCurrentIndex(auto_idx)
        dialog.save_local_checkbox.setChecked(True)
        assert dialog.apply_settings()
        dialog.close()
        dialog.deleteLater()

        assert host.rtsp_options().transport == 'auto'
        assert pump(
            app,
            4,
            lambda: (
                window.rec_button.isVisible()
                and '原+预' in window.rec_button.text()
                and host.channel_view('main')['recording']['raw']['frames'] >= 3
                and host.channel_view('main')['recording']['predicted']['frames'] >= 3
            ),
        )

        # 本机覆盖配置已写入并能重新加载
        reloaded = load_config(cfg)
        assert reloaded.recording.record_raw and reloaded.recording.record_predicted
        assert reloaded.rtsp.transport == 'auto'

        # 断流横幅显示立即重连按钮
        host.simulate_loss('main', 5.0)
        assert pump(app, 3, lambda: window.strip.mode == 'banner' and window.strip.reconnect_button.isVisible())
        window.strip.reconnect_button.click()
        assert pump(app, 4, lambda: host.channel_view('main')['state'] == 'connected')
    finally:
        assert window.shutdown()

    assert list(rec_dir.rglob('*_raw_*'))
    assert list(rec_dir.rglob('*_pred_*'))

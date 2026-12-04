"""主窗口：顶栏（标题、通道、视频源、连接状态、告警、调试、视图切换）+ 两种页面（单路：看板 / 工程调试；2×2 分屏）。

单路页面以画面为主：画面占满宽度，下方一条状态条（``SopStrip``）。告警、调试（步骤明细 + Mock 按钮）是从右侧滑出的抽屉，
盖在画面上，不常驻占位；顶栏按钮上显示待确认告警数。看板用大号状态条、画面上不画帧率；F11 全屏 / 退出全屏，Esc 退出全屏。

刷新分三种节奏，界面线程上都不读帧、不缩放大图：
* 画面：``QTimer`` 按显示帧率从 ``DisplayPrep`` 取最新的显示图、从宿主取最新的结果，有变化才 ``update()``；
* 面板（步骤、告警、HUD 文字）：每 250 毫秒读一次 ``host.view()``；
* 宿主的变化通知（步骤状态变了、断流、新告警）：经 ``gui_thread.post`` 排一次面板刷新，多次通知合并成一次。
"""

from __future__ import annotations

import logging
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from livesop.core.host import LiveHost
from livesop.core.meters import FpsMeter
from livesop.core.wafer_slots import SlotLayout

from .calibration_panel import CalibrationPanel
from .display_prep import DisplayPrep
from .gui_thread import gui_thread
from .panels import AlarmPanel, DebugBar, SnapshotDialog, SopPanel, card, chip, set_chip
from .settings_dialog import SettingsDialog
from .sop_strip import SopStrip
from .source_picker import SourcePicker
from .theme import alarm_button_style
from .video_canvas import VideoCanvas

logger = logging.getLogger('livesop.ui')

VIEW_LABELS = {'board': '看板', 'workbench': '工程调试', 'grid': '2×2 分屏'}
PANEL_INTERVAL_MS = 250


def _fps(value: float) -> str:
    return f'{value:.0f}'


class _GridCell(QWidget):
    def __init__(self, title: str) -> None:
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        frame, layout, header = card(title)
        outer.addWidget(frame)
        self.state = chip()
        header.addWidget(self.state)
        self.canvas = VideoCanvas(compact=True)
        layout.addWidget(self.canvas, 1)


class _Drawer(QFrame):
    """从页面右侧滑出的面板：盖在画面上（不盖下面的状态条），宽度固定。"""

    WIDTH = 460

    def __init__(self, page: QWidget, content: QWidget) -> None:
        super().__init__(page)
        self.setObjectName('drawer')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.addWidget(content)
        self.hide()

    def place(self, width: int, height: int) -> None:
        drawer_width = min(self.WIDTH, width)
        self.setGeometry(width - drawer_width, 0, drawer_width, max(0, height))


class _Page(QWidget):
    """单路页面：画面或状态条大小变了，就把抽屉贴到画面右侧（到状态条上沿为止）。"""

    def __init__(self) -> None:
        super().__init__()
        self.drawers: list[_Drawer] = []
        self.canvas: QWidget | None = None

    def place_drawers(self) -> None:
        height = self.canvas.geometry().bottom() + 1 if self.canvas is not None else self.height()
        for drawer in self.drawers:
            drawer.place(self.width(), height)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.place_drawers()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.place_drawers()


class MainWindow(QMainWindow):
    def __init__(self, host: LiveHost, *, view: str | None = None) -> None:
        super().__init__()
        self.host = host
        self.setWindowTitle(f'{host.config.title} · 视觉 SOP')
        self.resize(1440, 900)
        self._names = list(host.channels)
        self._focus = self._names[0]
        self._view = view or host.config.view
        self._display_meters = {name: FpsMeter() for name in self._names}
        self._display_seq: dict[int, int] = {}
        self._result_seq: dict[int, int] = {}
        self._refresh_pending = False
        self._started_at = time.monotonic()
        self._closed = False
        self._drawer: str | None = None
        self._calib_channel: str | None = None
        self._calib_saved: SlotLayout | None = None
        self._calib_current: SlotLayout | None = None

        self.prep = DisplayPrep(host, max_fps=host.config.display_fps)
        self._build()
        self.prep.start()

        self._frame_timer = QTimer(self)
        self._frame_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._frame_timer.timeout.connect(self._on_frame_tick)
        self._frame_timer.start(max(10, round(1000 / host.config.display_fps)))
        self._panel_timer = QTimer(self)
        self._panel_timer.timeout.connect(self.refresh_panels)
        self._panel_timer.start(PANEL_INTERVAL_MS)
        self._unsubscribe = host.subscribe(lambda: gui_thread.post(self._schedule_refresh))

        self.set_view(self._view)
        self.refresh_panels()

    # ------------------------------------------------------------------ 构建

    def _build(self) -> None:
        root = QWidget()
        layout = QVBoxLayout(root)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(10)

        top = QHBoxLayout()
        title = QLabel(self.host.config.title)
        title.setObjectName('title')
        top.addWidget(title)
        top.addSpacing(12)
        self.channel_box = QComboBox()
        for name in self._names:
            self.channel_box.addItem(self.host.channels[name].config.label, name)
        self.channel_box.currentIndexChanged.connect(lambda _i: self.set_focus(self.channel_box.currentData()))
        self.channel_box.setVisible(len(self._names) > 1)
        top.addWidget(self.channel_box)
        top.addSpacing(8)
        self.source_picker = SourcePicker(
            base_dir=self.host.config.base_dir,
            rtsp_options_provider=self.host.rtsp_options,
        )
        self.source_picker.switch_source.connect(self._on_switch_source)
        self.source_picker.rtsp_options_changed.connect(
            lambda opts: self.host.update_rtsp_options(opts, reconnect=False)
        )
        top.addWidget(self.source_picker)
        top.addSpacing(8)
        self.stream_chip = chip()
        top.addWidget(self.stream_chip)
        self.rec_button = QPushButton('● 录像中')
        self.rec_button.setStyleSheet(alarm_button_style('ng'))
        self.rec_button.setToolTip('录像进行中，点击打开录像设置')
        self.rec_button.clicked.connect(lambda: self.open_settings(initial_tab=0))
        self.rec_button.hide()
        top.addWidget(self.rec_button)
        top.addStretch(1)
        self.alarm_button = QPushButton('告警')
        self.alarm_button.setCheckable(True)
        self.alarm_button.setToolTip('告警与取证')
        self.alarm_button.clicked.connect(lambda checked: self._open_drawer('alarms' if checked else None))
        top.addWidget(self.alarm_button)
        self.debug_button = QPushButton('调试')
        self.debug_button.setCheckable(True)
        self.debug_button.setToolTip('步骤明细与 Mock 调试')
        self.debug_button.clicked.connect(lambda checked: self._open_drawer('debug' if checked else None))
        top.addWidget(self.debug_button)
        self.calibrate_button = QPushButton('标定槽口')
        self.calibrate_button.setCheckable(True)
        self.calibrate_button.setToolTip('拖动画面或微调坐标标定 8 个槽口锚点，保存到本机覆盖配置')
        self.calibrate_button.clicked.connect(self._on_calibrate_button_clicked)
        top.addWidget(self.calibrate_button)
        self.settings_button = QPushButton('设置')
        self.settings_button.setToolTip('录像开关（原始视频 / 预测视频）与 RTSP 拉流参数 (Ctrl+,)')
        self.settings_button.clicked.connect(lambda: self.open_settings())
        top.addWidget(self.settings_button)
        top.addSpacing(12)
        self.mode_group = QButtonGroup(self)
        self.mode_buttons: dict[str, QPushButton] = {}
        for key, text in VIEW_LABELS.items():
            button = QPushButton(text)
            button.setCheckable(True)
            button.clicked.connect(lambda _checked=False, key=key: self.set_view(key))
            self.mode_group.addButton(button)
            self.mode_buttons[key] = button
            top.addWidget(button)
        layout.addLayout(top)

        self.stack = QStackedWidget()
        layout.addWidget(self.stack, 1)
        self.stack.addWidget(self._build_single())
        self.stack.addWidget(self._build_grid())
        self.setCentralWidget(root)
        self.status_label = QLabel()
        self.statusBar().addWidget(self.status_label, 1)

    def _build_single(self) -> QWidget:
        page = _Page()
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)
        stage = QHBoxLayout()
        stage.setContentsMargins(0, 0, 0, 0)
        stage.setSpacing(10)
        self.canvas = VideoCanvas()
        self.canvas.resized.connect(self._update_targets)
        self.canvas.resized.connect(page.place_drawers)  # 看板 / 工程调试切换时状态条高度会变
        self.canvas.layout_changed.connect(self._on_calibration_layout_changed)
        stage.addWidget(self.canvas, 1)
        # 标定面板并排停靠在画面右侧，不遮挡视频（8 个槽口全程完整可见）
        self.calibration_panel = CalibrationPanel()
        self.calibration_panel.hide()
        self.canvas.slot_selected.connect(self.calibration_panel.select_slot)
        self.calibration_panel.layout_changed.connect(self._on_calibration_layout_changed)
        self.calibration_panel.slot_selected.connect(self.canvas.set_calibration_selected)
        self.calibration_panel.move_all_toggled.connect(self.canvas.set_calibration_move_all)
        self.calibration_panel.freeze_toggled.connect(self._on_calibration_freeze_toggled)
        self.calibration_panel.save_requested.connect(self._save_calibration)
        self.calibration_panel.revert_requested.connect(self._revert_calibration)
        self.calibration_panel.close_requested.connect(self._request_close_calibration)
        stage.addWidget(self.calibration_panel)
        column.addLayout(stage, 1)
        page.canvas = self.canvas
        self.strip = SopStrip()
        self.strip.reset_clicked.connect(lambda: self.host.command(self._focus, 'reset'))
        self.strip.release_clicked.connect(lambda: self.host.command(self._focus, 'release'))
        self.strip.reconnect_clicked.connect(lambda: self.host.reconnect(self._focus))
        column.addWidget(self.strip)

        # 抽屉：盖在页面右侧，不进布局
        self.alarm_panel = AlarmPanel()
        self.alarm_panel.acknowledge.connect(self.host.acknowledge)
        self.alarm_panel.false_positive.connect(self.host.mark_false_positive)
        self.alarm_panel.open_snapshot.connect(self._open_snapshot)
        debug = QWidget()
        debug_layout = QVBoxLayout(debug)
        debug_layout.setContentsMargins(0, 0, 0, 0)
        debug_layout.setSpacing(10)
        self.sop_panel = SopPanel()
        self.sop_panel.reset_clicked.connect(lambda: self.host.command(self._focus, 'reset'))
        self.sop_panel.release_clicked.connect(lambda: self.host.command(self._focus, 'release'))
        debug_layout.addWidget(self.sop_panel)
        self.debug_bar = DebugBar()
        self.debug_bar.command.connect(lambda kind: self.host.command(self._focus, kind))
        self.debug_bar.drop_stream.connect(lambda: self.host.simulate_loss(self._focus))
        debug_layout.addWidget(self.debug_bar)
        debug_layout.addStretch(1)
        self.drawers = {
            'alarms': _Drawer(page, self.alarm_panel),
            'debug': _Drawer(page, debug),
        }
        page.drawers = list(self.drawers.values())
        return page

    def _build_grid(self) -> QWidget:
        page = QWidget()
        grid = QGridLayout(page)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(10)
        self.cells: dict[str, _GridCell] = {}
        for index in range(4):
            if index < len(self._names):
                name = self._names[index]
                cell = _GridCell(self.host.channels[name].config.label)
                cell.canvas.resized.connect(self._update_targets)
                cell.canvas.clicked.connect(lambda _x, _y, name=name: self._open_channel(name))
                cell.canvas.setToolTip('点击进入这一路的工程调试')
                self.cells[name] = cell
                grid.addWidget(cell, index // 2, index % 2)
            else:
                empty, layout, _header = card('未配置')
                placeholder = QLabel('（配置里没有第 %d 路）' % (index + 1))
                placeholder.setObjectName('muted')
                placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
                layout.addWidget(placeholder, 1)
                grid.addWidget(empty, index // 2, index % 2)
        grid.setRowStretch(0, 1)
        grid.setRowStretch(1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        return page

    # ------------------------------------------------------------------ 视图

    def set_view(self, view: str) -> None:
        self._view = view
        self.mode_buttons[view].setChecked(True)
        self.stack.setCurrentIndex(1 if view == 'grid' else 0)
        board = view == 'board'
        self.strip.set_large(board)
        self.strip.set_detail(not board)
        self.debug_button.setVisible(view == 'workbench')
        self.calibrate_button.setVisible(view == 'workbench' and self.host.slot_layout(self._focus) is not None)
        self.alarm_button.setVisible(view != 'grid')
        if view == 'grid' or (board and self._drawer in ('debug', 'calibrate')):
            self._open_drawer(None)
        self.channel_box.setEnabled(view != 'grid')
        self._update_targets()
        self.refresh_panels()

    def set_focus(self, name: str | None) -> None:
        if not name or name == self._focus:
            return
        if self._drawer == 'calibrate':
            self._open_drawer(None)
        self._focus = name
        self.calibrate_button.setVisible(self._view == 'workbench' and self.host.slot_layout(self._focus) is not None)
        self.canvas.clear_image()
        self.canvas.set_result((), 0)
        self._display_seq.pop(id(self.canvas), None)
        self._result_seq.pop(id(self.canvas), None)
        self._update_targets()
        self.refresh_panels()

    def _open_channel(self, name: str) -> None:
        self.channel_box.setCurrentIndex(self._names.index(name))
        self.set_focus(name)
        self.set_view('workbench')

    def _open_drawer(self, name: str | None) -> None:
        """打开一个面板（同时只开一个）；``None`` 收起。标定面板并排停靠不挡画面，告警/调试以抽屉浮出。"""

        if self._drawer == 'calibrate' and name != 'calibrate':
            self._exit_calibration(revert=True)
        if name == 'calibrate' and self._drawer != 'calibrate':
            if not self._enter_calibration():
                name = None
        self._drawer = name
        for key, drawer in self.drawers.items():
            drawer.setVisible(key == name)
            if key == name:
                drawer.raise_()
        self.calibration_panel.setVisible(name == 'calibrate')
        self.alarm_button.setChecked(name == 'alarms')
        self.debug_button.setChecked(name == 'debug')
        self.calibrate_button.setChecked(name == 'calibrate')
        self._update_targets()
        if name is not None:
            self.refresh_panels()

    # ------------------------------------------------------------------ 槽口标定

    def _calibration_dirty(self) -> bool:
        return (
            self._calib_saved is not None
            and self._calib_current is not None
            and self._calib_current != self._calib_saved
        )

    def _enter_calibration(self) -> bool:
        layout = self.host.slot_layout(self._focus)
        if layout is None:
            return False
        self._calib_channel = self._focus
        self._calib_saved = layout
        self._calib_current = layout
        self.host.set_calibrating(self._focus, True)
        self.canvas.set_calibration(layout, selected=0, move_all=False)
        self.calibration_panel.load(layout, self.host.local_config_path(), frozen=self.host.is_frozen(self._focus))
        self.canvas.setFocus()
        return True

    def _exit_calibration(self, *, revert: bool = True) -> None:
        channel = self._calib_channel
        saved = self._calib_saved
        if channel is not None:
            if revert and saved is not None and self._calibration_dirty():
                self.host.set_slot_layout(channel, saved)
            self.host.set_calibrating(channel, False)
        self._calib_channel = None
        self._calib_saved = None
        self._calib_current = None
        self.canvas.set_calibration(None)

    def _on_calibrate_button_clicked(self, checked: bool) -> None:
        if checked:
            self._open_drawer('calibrate')
        else:
            self._request_close_calibration()

    def _request_close_calibration(self) -> None:
        if self._drawer != 'calibrate':
            return
        if not self._calibration_dirty():
            self._open_drawer(None)
            return
        box = QMessageBox(self)
        box.setWindowTitle('保存槽口标定')
        box.setText('槽口锚点有未保存的改动，退出前要保存吗？')
        save_btn = box.addButton('保存并退出', QMessageBox.ButtonRole.AcceptRole)
        discard_btn = box.addButton('放弃改动', QMessageBox.ButtonRole.DestructiveRole)
        box.addButton('继续标定', QMessageBox.ButtonRole.RejectRole)
        box.exec()
        clicked = box.clickedButton()
        if clicked is save_btn:
            if self._save_calibration():
                self._open_drawer(None)
            else:
                self.calibrate_button.setChecked(True)
        elif clicked is discard_btn:
            self._open_drawer(None)
        else:
            self.calibrate_button.setChecked(True)

    def _on_calibration_layout_changed(self, layout: SlotLayout) -> None:
        if self._calib_channel is None:
            return
        self._calib_current = layout
        dirty = self._calibration_dirty()
        self.canvas.set_calibration(layout)
        self.calibration_panel.set_layout(layout, dirty=dirty)
        self.host.set_slot_layout(self._calib_channel, layout)

    def _on_calibration_freeze_toggled(self, checked: bool) -> None:
        if self._calib_channel is None:
            return
        ok = self.host.set_frozen(self._calib_channel, checked)
        if checked and not ok:
            self.calibration_panel.set_frozen(False)
            self.calibration_panel.show_note('暂无画面', 'warn')
            return
        self.calibration_panel.set_frozen(self.host.is_frozen(self._calib_channel))

    def _save_calibration(self) -> bool:
        if self._calib_channel is None or self._calib_current is None:
            return False
        try:
            saved = self.host.save_slot_layout(self._calib_channel, self._calib_current)
        except Exception as error:  # noqa: BLE001
            logger.exception('保存槽口标定失败')
            self.calibration_panel.show_note('保存失败', 'ng')
            self.calibration_panel.hint_label.setText(f'保存失败：{error}')
            return False
        self._calib_saved = self._calib_current
        self.calibration_panel.mark_saved(saved)
        return True

    def _revert_calibration(self) -> None:
        if self._calib_channel is None or self._calib_saved is None:
            return
        self._calib_current = self._calib_saved
        self.canvas.set_calibration(self._calib_saved)
        self.calibration_panel.set_layout(self._calib_saved, dirty=False)
        self.host.set_slot_layout(self._calib_channel, self._calib_saved)

    def _visible_canvases(self) -> dict[str, VideoCanvas]:
        if self._view == 'grid':
            return {name: cell.canvas for name, cell in self.cells.items()}
        return {self._focus: self.canvas}

    def _update_targets(self) -> None:
        targets = {}
        for name, canvas in self._visible_canvases().items():
            ratio = canvas.devicePixelRatioF()
            targets[name] = (round(canvas.width() * ratio), round(canvas.height() * ratio))
        self.prep.set_targets(targets)

    # ------------------------------------------------------------------ 刷新

    def _on_frame_tick(self) -> None:
        for name, canvas in self._visible_canvases().items():
            changed = False
            display = self.prep.images[name].latest()
            if display is not None and self._display_seq.get(id(canvas)) != display[0]:
                self._display_seq[id(canvas)] = display[0]
                image = display[1]
                is_new_frame = image.frame_seq != canvas.shown_seq
                canvas.set_image(image.image, image.source_size, image.frame_seq)
                if is_new_frame:
                    self._display_meters[name].tick()
                changed = True
            result = self.host.result(name)
            if result is not None and self._result_seq.get(id(canvas)) != result[0]:
                self._result_seq[id(canvas)] = result[0]
                canvas.set_result(result[1].overlays, result[1].frame_seq)
                changed = True
            if changed:
                canvas.update()

    def _schedule_refresh(self) -> None:
        if self._refresh_pending or self._closed:
            return
        self._refresh_pending = True
        QTimer.singleShot(30, self.refresh_panels)

    def refresh_panels(self) -> None:
        self._refresh_pending = False
        if self._closed:
            return
        view = self.host.view()
        channels = {channel['name']: channel for channel in view['channels']}
        focus = channels[self._focus]
        self.source_picker.show_channel(focus)

        set_chip(self.stream_chip, focus['state_text'], focus['state_tone'])
        self._update_recording_indicator(focus.get('recording'))
        pending = view['alarms']['counts'].get('new', 0)
        self.alarm_button.setText(f'告警 {pending}' if pending else '告警')
        tone = 'ng' if pending else ''
        if self.alarm_button.property('tone') != tone:
            self.alarm_button.setProperty('tone', tone)
            self.alarm_button.setStyleSheet(alarm_button_style(tone))
        if self._view != 'grid':
            self._apply_hud(self.canvas, focus)
            self.strip.show_channel(focus)
            if self._drawer == 'debug':
                self.sop_panel.show_sop(focus['sop'])
                self.debug_bar.show_channel(focus)
            if self._drawer == 'alarms':
                self.alarm_panel.show_alarms(
                    self.host.alarms.entries(),
                    view['alarms']['version'],
                    view['alarms']['counts'],
                    self.host.config.alarms.max_entries,
                )
            if self._drawer == 'calibrate':
                self.calibration_panel.set_frozen(bool(focus.get('frozen')))
        else:
            for name, cell in self.cells.items():
                channel = channels[name]
                sop = channel['sop']
                if channel['state'] != 'connected':
                    set_chip(cell.state, channel['state_text'], channel['state_tone'])
                elif sop['halted']:
                    set_chip(cell.state, sop['cycle_text'], sop['cycle_tone'])
                else:
                    set_chip(cell.state, sop['current_text'] or sop['cycle_text'], 'accent')
                cell.canvas.set_hud(
                    top_left=f'{_fps(self._display_meters[name].fps())} FPS',
                    top_right=f'PASS {sop["passed"]} · NG {sop["failed"]}',
                )
                notice = '' if channel['state'] == 'connected' else (channel['detail'] or channel['state_text'])
                cell.canvas.set_placeholder(channel['detail'] or channel['state_text'])
                cell.canvas.set_connection_notice(notice)
                cell.canvas.update()

        uptime = int(time.monotonic() - self._started_at)
        counts = view['alarms']['counts']
        rec_summary = self._recording_status_summary(focus.get('recording'))
        rec_part = f' · {rec_summary}' if rec_summary else ''
        self.status_label.setText(
            f'已运行 {uptime // 3600:02d}:{uptime % 3600 // 60:02d}:{uptime % 60:02d} · '
            f'{len(channels)} 路 · 告警待确认 {counts.get("new", 0)}{rec_part}'
        )

    def _on_switch_source(self, spec: str) -> None:
        self.canvas.clear_image()
        self.canvas.set_result((), 0)
        self._display_seq.pop(id(self.canvas), None)
        self._result_seq.pop(id(self.canvas), None)
        self.host.switch_source(self._focus, spec)
        self.refresh_panels()

    def create_settings_dialog(self, *, initial_tab: int = 0) -> SettingsDialog:
        return SettingsDialog(self.host, focus_channel=self._focus, initial_tab=initial_tab, parent=self)

    def open_settings(self, *, initial_tab: int = 0) -> None:
        dialog = self.create_settings_dialog(initial_tab=initial_tab)
        dialog.exec()
        self.refresh_panels()

    def _update_recording_indicator(self, rec: dict | None) -> None:
        if not rec or not rec.get('any_enabled'):
            self.rec_button.hide()
            return
        parts = []
        if rec['raw']['enabled']:
            parts.append('原')
        if rec['predicted']['enabled']:
            parts.append('预')
        tag = '+'.join(parts)
        text = f'● 录像中 ({tag})' if rec.get('any_active') else f'○ 等待录像 ({tag})'
        if self.rec_button.text() != text:
            self.rec_button.setText(text)
        has_err = bool(rec['raw']['error'] or rec['predicted']['error'])
        tone = 'warn' if (not rec.get('any_active') and not has_err) else 'ng'
        if self.rec_button.property('tone') != tone:
            self.rec_button.setProperty('tone', tone)
            self.rec_button.setStyleSheet(alarm_button_style(tone))
        tip_lines = [f'保存目录：{rec["directory"]}']
        if rec['raw']['enabled']:
            tip_lines.append(
                f'原始视频：{rec["raw"]["frames"]} 帧'
                + (f'（异常：{rec["raw"]["error"]}）' if rec['raw']['error'] else '')
            )
        if rec['predicted']['enabled']:
            tip_lines.append(
                f'预测视频：{rec["predicted"]["frames"]} 帧'
                + (f'（异常：{rec["predicted"]["error"]}）' if rec['predicted']['error'] else '')
            )
        tip_lines.append('点击打开录像设置')
        self.rec_button.setToolTip('\n'.join(tip_lines))
        self.rec_button.show()

    @staticmethod
    def _recording_status_summary(rec: dict | None) -> str:
        if not rec or not rec.get('any_enabled'):
            return ''
        parts = []
        if rec['raw']['enabled']:
            parts.append(f'原始 {rec["raw"]["frames"]} 帧')
        if rec['predicted']['enabled']:
            parts.append(f'预测 {rec["predicted"]["frames"]} 帧')
        return '录像：' + ' / '.join(parts)

    def _apply_hud(self, canvas: VideoCanvas, channel: dict) -> None:
        if self._view == 'board':  # 看板只看画面和状态条
            canvas.set_hud(top_left='', top_right='', bottom_left='')
        else:
            latency = channel['latency_ms']
            canvas.set_hud(
                top_left=(
                    f'读 {_fps(channel["read_fps"])} · 推理 {_fps(channel["infer_fps"])} · '
                    f'显示 {_fps(self._display_meters[channel["name"]].fps())} FPS · '
                    + (f'延迟 {latency:.0f} ms · ' if latency is not None else '')
                    + f'丢帧 {channel["dropped"]}'
                ),
                top_right='',
                bottom_left='',
            )
        notice = '' if channel['state'] == 'connected' else (channel['detail'] or channel['state_text'])
        canvas.set_placeholder(channel['detail'] or channel['state_text'])
        canvas.set_connection_notice(notice)
        canvas.update()

    def _open_snapshot(self, alarm_id: int) -> None:
        entry = self.host.alarms.get(alarm_id)
        if entry is not None:
            SnapshotDialog(entry, self).exec()

    # ------------------------------------------------------------------ 全屏

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_F11:
            self.toggle_fullscreen()
        elif event.key() == Qt.Key.Key_Comma and (event.modifiers() & Qt.KeyboardModifier.ControlModifier):
            self.open_settings()
        elif event.key() == Qt.Key.Key_Escape and self.isFullScreen():
            self.showNormal()
        elif event.key() == Qt.Key.Key_Escape and self._drawer == 'calibrate':
            self._request_close_calibration()
        else:
            super().keyPressEvent(event)

    # ------------------------------------------------------------------ 关闭

    def closeEvent(self, event) -> None:  # noqa: N802
        self.shutdown()
        super().closeEvent(event)

    def shutdown(self) -> bool:
        if self._closed:
            return True
        if self._drawer == 'calibrate':
            self._open_drawer(None)
        self._closed = True
        self._frame_timer.stop()
        self._panel_timer.stop()
        self._unsubscribe()
        self.prep.stop()
        stopped = self.host.shutdown(5.0)
        if not stopped:
            logger.warning('有通道没在 5 秒内停下，直接退出')
        return stopped


__all__ = ['MainWindow', 'VIEW_LABELS']

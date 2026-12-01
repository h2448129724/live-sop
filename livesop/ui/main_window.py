"""主窗口：顶栏（标题、通道、视图切换）+ 两种页面（单路：看板 / 工程调试；2×2 分屏）。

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
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from livesop.core.host import LiveHost
from livesop.core.meters import FpsMeter

from .display_prep import DisplayPrep
from .gui_thread import gui_thread
from .panels import AlarmPanel, DebugBar, SnapshotDialog, SopPanel, card, chip, set_chip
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
        self._result_seq: dict[int, int] = {}
        self._refresh_pending = False
        self._started_at = time.monotonic()
        self._closed = False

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
        source_label = QLabel('视频源')
        source_label.setObjectName('muted')
        top.addWidget(source_label)
        self.source_box = QComboBox()
        self.source_box.setMinimumContentsLength(22)
        self.source_box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.source_box.setToolTip('实时监控或本地录像，选中即切换')
        self.source_box.activated.connect(self._on_source_picked)
        self._source_specs: tuple[str, ...] = ()
        self._wanted_source: str | None = None
        top.addWidget(self.source_box)
        top.addStretch(1)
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
        page = QWidget()
        row = QHBoxLayout(page)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)

        left = QVBoxLayout()
        left.setSpacing(10)
        monitor, monitor_layout, header = card('实时监控')
        self.monitor_title = header.itemAt(0).widget()
        self.monitor_state = chip()
        header.addWidget(self.monitor_state)
        self.canvas = VideoCanvas()
        self.canvas.resized.connect(self._update_targets)
        monitor_layout.addWidget(self.canvas, 1)
        left.addWidget(monitor, 5)
        self.alarm_panel = AlarmPanel()
        self.alarm_panel.acknowledge.connect(self.host.acknowledge)
        self.alarm_panel.false_positive.connect(self.host.mark_false_positive)
        self.alarm_panel.open_snapshot.connect(self._open_snapshot)
        left.addWidget(self.alarm_panel, 2)

        right = QVBoxLayout()
        right.setSpacing(10)
        self.sop_panel = SopPanel()
        self.sop_panel.reset_clicked.connect(lambda: self.host.command(self._focus, 'reset'))
        self.sop_panel.release_clicked.connect(lambda: self.host.command(self._focus, 'release'))
        right.addWidget(self.sop_panel)
        self.debug_bar = DebugBar()
        self.debug_bar.switch_source.connect(lambda spec: self.host.switch_source(self._focus, spec))
        self.debug_bar.command.connect(lambda kind: self.host.command(self._focus, kind))
        self.debug_bar.drop_stream.connect(lambda: self.host.simulate_loss(self._focus))
        right.addWidget(self.debug_bar)
        right.addStretch(1)

        row.addLayout(left, 7)
        row.addLayout(right, 4)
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
        self.debug_bar.setVisible(view == 'workbench')
        self.channel_box.setEnabled(view != 'grid')
        self._update_targets()
        self.refresh_panels()

    def set_focus(self, name: str | None) -> None:
        if not name or name == self._focus:
            return
        self._focus = name
        self._wanted_source = None
        self.canvas.clear_image()
        self.canvas.set_result((), 0)
        self._result_seq.pop(id(self.canvas), None)
        self._update_targets()
        self.refresh_panels()

    def _open_channel(self, name: str) -> None:
        self.channel_box.setCurrentIndex(self._names.index(name))
        self.set_focus(name)
        self.set_view('workbench')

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
            if display is not None and display[1].frame_seq != canvas.shown_seq:
                image = display[1]
                canvas.set_image(image.image, image.source_size, image.frame_seq)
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
        self._show_sources(focus)

        if self._view != 'grid':
            self.monitor_title.setText(f'实时监控 · {focus["label"]}')
            set_chip(self.monitor_state, focus['state_text'], focus['state_tone'])
            self._apply_hud(self.canvas, focus)
            self.sop_panel.show_sop(focus['sop'])
            if self._view == 'workbench':
                self.debug_bar.show_channel(focus)
            self.alarm_panel.show_alarms(
                self.host.alarms.entries(),
                view['alarms']['version'],
                view['alarms']['counts'],
                self.host.config.alarms.max_entries,
            )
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
                cell.canvas.set_placeholder(channel['detail'] or channel['state_text'])
                cell.canvas.update()

        uptime = int(time.monotonic() - self._started_at)
        counts = view['alarms']['counts']
        self.status_label.setText(
            f'已运行 {uptime // 3600:02d}:{uptime % 3600 // 60:02d}:{uptime % 60:02d} · '
            f'{len(channels)} 路 · 告警待确认 {counts.get("new", 0)}'
        )

    def _show_sources(self, channel: dict) -> None:
        specs = tuple(spec for spec, _label in channel['sources'])
        if specs != self._source_specs:
            self._source_specs = specs
            self.source_box.blockSignals(True)
            self.source_box.clear()
            for spec, label in channel['sources']:
                self.source_box.addItem(label, spec)
            self.source_box.blockSignals(False)
        if self.source_box.view().isVisible():
            return
        spec = channel['spec']
        if self._wanted_source and self._wanted_source != spec:
            spec = self._wanted_source
        elif self._wanted_source == spec:
            self._wanted_source = None
        index = self.source_box.findData(spec)
        if index >= 0 and index != self.source_box.currentIndex():
            self.source_box.blockSignals(True)
            self.source_box.setCurrentIndex(index)
            self.source_box.blockSignals(False)

    def _on_source_picked(self, index: int) -> None:
        spec = self.source_box.itemData(index)
        if spec:
            self._wanted_source = spec
            self.host.switch_source(self._focus, spec)

    def _apply_hud(self, canvas: VideoCanvas, channel: dict) -> None:
        latency = channel['latency_ms']
        canvas.set_hud(
            top_left=(
                f'读 {_fps(channel["read_fps"])} · 推理 {_fps(channel["infer_fps"])} · '
                f'显示 {_fps(self._display_meters[channel["name"]].fps())} FPS'
            ),
            top_right=f'丢帧 {channel["dropped"]} · 结果延迟 {latency:.0f} ms' if latency is not None else '',
            bottom_left=f'当前：{channel["sop"]["current_text"]}' if channel['sop']['current_text'] else '',
        )
        canvas.set_placeholder(channel['detail'] or channel['state_text'])
        canvas.update()

    def _open_snapshot(self, alarm_id: int) -> None:
        entry = self.host.alarms.get(alarm_id)
        if entry is not None:
            SnapshotDialog(entry, self).exec()

    # ------------------------------------------------------------------ 关闭

    def closeEvent(self, event) -> None:  # noqa: N802
        self.shutdown()
        super().closeEvent(event)

    def shutdown(self) -> bool:
        if self._closed:
            return True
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

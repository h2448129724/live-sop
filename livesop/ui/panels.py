"""右栏与下栏的几块：SOP 步骤、告警与取证、视频源与 Mock 调试。都只把宿主视图里的现成文字和色调摆出来。"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

import numpy as np
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFrame,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from livesop.core.alarms import AlarmEntry
from livesop.core.discovery import CREDENTIALS_PLACEHOLDER, DiscoveryReport, FoundCamera, discover_all

from .gui_thread import gui_thread
from .theme import chip_style


def card(title: str) -> tuple[QFrame, QVBoxLayout, QHBoxLayout]:
    """一张卡片：返回 ``(卡片, 内容布局, 标题行)``；标题行右侧可以再放东西。"""

    frame = QFrame()
    frame.setObjectName('card')
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(12, 10, 12, 10)
    layout.setSpacing(8)
    header = QHBoxLayout()
    label = QLabel(title)
    label.setObjectName('cardTitle')
    header.addWidget(label)
    header.addStretch(1)
    layout.addLayout(header)
    return frame, layout, header


def chip(text: str = '', tone: str = 'neutral') -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(chip_style(tone))
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    label.setProperty('tone', tone)
    return label


def set_chip(label: QLabel, text: str, tone: str) -> None:
    if label.text() != text:
        label.setText(text)
    if label.property('tone') != tone:
        label.setProperty('tone', tone)
        label.setStyleSheet(chip_style(tone))


def muted(text: str = '') -> QLabel:
    label = QLabel(text)
    label.setObjectName('muted')
    return label


# ---------------------------------------------------------------------- SOP 步骤


class SopPanel(QWidget):
    reset_clicked = Signal()
    release_clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        frame, layout, header = card('SOP 步骤')
        outer.addWidget(frame)
        self.cycle_chip = chip('等待开始')
        header.addWidget(self.cycle_chip)
        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(8)
        self.grid.setVerticalSpacing(6)
        self.grid.setColumnStretch(1, 1)
        layout.addLayout(self.grid)
        self._rows: list[tuple[QLabel, QLabel, QProgressBar, QLabel, QLabel]] = []
        footer = QHBoxLayout()
        self.last_label = muted('上一节拍 —')
        self.count_label = muted('PASS 0 · NG 0')
        footer.addWidget(self.last_label)
        footer.addStretch(1)
        footer.addWidget(self.count_label)
        layout.addLayout(footer)
        buttons = QHBoxLayout()
        self.reset_button = QPushButton('复位')
        self.reset_button.setToolTip('放弃当前节拍，从第一步重新开始（不计入 PASS / NG）')
        self.release_button = QPushButton('消音放行')
        self.release_button.setToolTip('当前 NG / 超时的步骤记为人工放行，继续下一步')
        self.reset_button.clicked.connect(self.reset_clicked)
        self.release_button.clicked.connect(self.release_clicked)
        buttons.addWidget(self.reset_button)
        buttons.addWidget(self.release_button)
        buttons.addStretch(1)
        layout.addLayout(buttons)

    def _ensure_rows(self, count: int) -> None:
        while len(self._rows) < count:
            row = len(self._rows)
            index = muted(str(row + 1))
            name = QLabel()
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setTextVisible(False)
            bar.setFixedHeight(4)
            elapsed = muted()
            elapsed.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            state = chip()
            state.setMinimumWidth(64)
            box = QVBoxLayout()
            box.setSpacing(3)
            box.addWidget(name)
            box.addWidget(bar)
            self.grid.addWidget(index, row, 0)
            self.grid.addLayout(box, row, 1)
            self.grid.addWidget(elapsed, row, 2)
            self.grid.addWidget(state, row, 3)
            self._rows.append((index, name, bar, elapsed, state))

    def show_sop(self, sop: dict[str, Any]) -> None:
        set_chip(self.cycle_chip, sop['cycle_text'], sop['cycle_tone'])
        steps = sop['steps']
        self._ensure_rows(len(steps))
        for (_index, name, bar, elapsed, state), step in zip(self._rows, steps):
            name.setText(step['label'])
            name.setToolTip(step['reason'])
            elapsed.setText(step['elapsed_text'])
            set_chip(state, step['text'], step['tone'])
            progress = step['progress']
            bar.setVisible(progress is not None)
            if progress is not None:
                bar.setValue(round(progress * 1000))
        self.last_label.setText(sop['last_text'])
        self.count_label.setText(f'PASS {sop["passed"]} · NG {sop["failed"]}')
        self.release_button.setEnabled(True)


# ---------------------------------------------------------------------- 告警与取证


def thumbnail_pixmap(thumbnail: np.ndarray | None, size: QSize) -> QPixmap:
    if thumbnail is None:
        pixmap = QPixmap(size)
        pixmap.fill(QColor('#0e1115'))
        painter = QPainter(pixmap)
        painter.setPen(QColor('#525e6e'))
        painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, '无抓拍')
        painter.end()
        return pixmap
    height, width = thumbnail.shape[:2]
    image = QImage(thumbnail.data, width, height, 3 * width, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(image).scaled(
        size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
    )


class _AlarmRow(QWidget):
    def __init__(self, entry: AlarmEntry, panel: 'AlarmPanel') -> None:
        super().__init__()
        self.setObjectName('plain')
        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 6, 2, 6)
        layout.setSpacing(10)
        thumb = QLabel()
        thumb.setPixmap(thumbnail_pixmap(entry.thumbnail, QSize(72, 40)))
        thumb.setFixedSize(72, 40)
        layout.addWidget(thumb)
        layout.addWidget(muted(f'{entry.wall_time:%H:%M:%S}'))
        text = QLabel(f'<b>{entry.title}</b>  <span style="color:#8b949e">{entry.detail}</span>')
        text.setToolTip(f'{entry.channel} · {entry.wall_time:%Y-%m-%d %H:%M:%S}')
        layout.addWidget(text, 1)
        layout.addWidget(chip(entry.status_text, entry.status_tone))
        if entry.status == 'new':
            ack = QPushButton('确认异常')
            false_positive = QPushButton('标记误报')
            ack.clicked.connect(lambda: panel.acknowledge.emit(entry.id))
            false_positive.clicked.connect(lambda: panel.false_positive.emit(entry.id))
            layout.addWidget(ack)
            layout.addWidget(false_positive)


class AlarmPanel(QWidget):
    acknowledge = Signal(int)
    false_positive = Signal(int)
    open_snapshot = Signal(int)

    #: 列表里最多显示多少条（告警簿本身另有上限）。
    MAX_ROWS = 100

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        frame, layout, header = card('告警与取证')
        outer.addWidget(frame)
        self.summary = muted()
        header.addWidget(self.summary)
        self.list = QListWidget()
        self.list.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.list.itemDoubleClicked.connect(lambda item: self.open_snapshot.emit(item.data(Qt.ItemDataRole.UserRole)))
        self.list.setToolTip('双击查看抓拍')
        layout.addWidget(self.list, 1)
        self.empty = muted('还没有告警')
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.empty, 1)
        self._version = -1

    def show_alarms(self, entries: list[AlarmEntry], version: int, counts: dict[str, int], max_entries: int) -> None:
        self.summary.setText(f'待确认 {counts.get("new", 0)} · 最多保留 {max_entries} 条')
        if version == self._version:
            return
        self._version = version
        self.list.clear()
        for entry in entries[: self.MAX_ROWS]:
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, entry.id)
            row = _AlarmRow(entry, self)
            item.setSizeHint(row.sizeHint())
            self.list.addItem(item)
            self.list.setItemWidget(item, row)
        self.empty.setVisible(not entries)
        self.list.setVisible(bool(entries))


class SnapshotDialog(QDialog):
    """看抓拍：滚轮缩放、拖动平移、双击恢复。"""

    def __init__(self, entry: AlarmEntry, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f'抓拍 · {entry.title} · {entry.wall_time:%Y-%m-%d %H:%M:%S}')
        self.resize(960, 600)
        layout = QVBoxLayout(self)
        pixmap = QPixmap(entry.snapshot_path) if entry.snapshot_path else QPixmap()
        if pixmap.isNull():
            pixmap = thumbnail_pixmap(entry.thumbnail, QSize(960, 540))
        self.view = QGraphicsView()
        self.view.setScene(QGraphicsScene(self.view))
        self.view.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.view.setRenderHints(QPainter.RenderHint.SmoothPixmapTransform)
        self.item = QGraphicsPixmapItem(pixmap)
        self.view.scene().addItem(self.item)
        self.view.wheelEvent = self._wheel
        self.view.mouseDoubleClickEvent = lambda event: self._fit()
        layout.addWidget(self.view, 1)
        detail = muted(f'{entry.channel} · {entry.detail} · {entry.snapshot_path or "没有落盘的抓拍"}')
        detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(detail)

    def _fit(self) -> None:
        self.view.fitInView(self.item, Qt.AspectRatioMode.KeepAspectRatio)

    def _wheel(self, event) -> None:
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self.view.scale(factor, factor)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._fit()


# ---------------------------------------------------------------------- 视频源与 Mock 调试


class DebugBar(QWidget):
    switch_source = Signal(str)
    command = Signal(str)
    drop_stream = Signal()
    #: 搜索结束（测试用）。
    search_finished = Signal()

    def __init__(self, parent: QWidget | None = None, *, search: Callable[[], DiscoveryReport] = discover_all) -> None:
        super().__init__(parent)
        self._search = search
        self._found: list[FoundCamera] = []
        self._searching = False
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        frame, layout, _header = card('视频源与 Mock 调试')
        outer.addWidget(frame)
        row = QHBoxLayout()
        self.sources = QComboBox()
        self.sources.setEditable(True)
        self.sources.setToolTip('可直接输入：synthetic: / file:路径 / usb:序号 / rtsp://地址 / hik:序列号')
        self.sources.activated.connect(self._picked)
        self.switch_button = QPushButton('切换')
        self.switch_button.clicked.connect(self._switch)
        self.search_button = QPushButton('搜索相机')
        self.search_button.setToolTip(
            '搜索海康面阵相机（MVS）和局域网里的网络摄像机（ONVIF / 海康 SADP），结果加进下拉框'
        )
        self.search_button.clicked.connect(self.start_search)
        row.addWidget(self.sources, 1)
        row.addWidget(self.switch_button)
        row.addWidget(self.search_button)
        layout.addLayout(row)
        self.search_label = muted()
        self.search_label.setWordWrap(True)
        self.search_label.hide()
        layout.addWidget(self.search_label)
        buttons = QGridLayout()
        for index, (text, kind) in enumerate(
            [('推进步骤', 'advance'), ('注入 NG', 'inject_ng'), ('注入超时', 'inject_timeout'), ('模拟断流', 'drop')]
        ):
            button = QPushButton(text)
            if kind == 'drop':
                button.clicked.connect(self.drop_stream)
            else:
                button.clicked.connect(lambda _checked=False, kind=kind: self.command.emit(kind))
            buttons.addWidget(button, index // 2, index % 2)
        layout.addLayout(buttons)
        self.engine_label = muted()
        self.detail_label = muted()
        self.detail_label.setWordWrap(True)
        layout.addWidget(self.engine_label)
        layout.addWidget(self.detail_label)
        self._channel: str | None = None
        self._wanted: str | None = None

    def _switch(self) -> None:
        index = self.sources.currentIndex()
        text = self.sources.currentText().strip()
        spec = self.sources.itemData(index) if index >= 0 and self.sources.itemText(index) == text else text
        if spec and CREDENTIALS_PLACEHOLDER in spec:
            self._picked(index)
            self._say(f'先把地址里的“{CREDENTIALS_PLACEHOLDER}”换成摄像机的账号密码，再点切换')
            return
        if spec:
            self._wanted = spec
            self.switch_source.emit(spec)

    def _picked(self, index: int) -> None:
        """选中下拉里的一项就切换。要填账号密码的模板先放进输入框，不直接连。"""

        spec = self.sources.itemData(index) if index >= 0 else None
        if not spec:
            return
        if CREDENTIALS_PLACEHOLDER not in spec:
            self._wanted = spec
            self.switch_source.emit(spec)
            return
        editor = self.sources.lineEdit()
        editor.setText(spec)
        start = spec.index(CREDENTIALS_PLACEHOLDER)
        editor.setSelection(start, len(CREDENTIALS_PLACEHOLDER))
        editor.setFocus()

    def _select_spec(self, spec: str | None) -> None:
        """让下拉框停在正在用的那一项。弹出列表时不动，免得把人手上的选择冲掉。"""

        if not spec or self.sources.view().isVisible():
            return
        if self._wanted and self._wanted != spec:
            spec = self._wanted
        elif self._wanted == spec:
            self._wanted = None
        index = self.sources.findData(spec)
        if index >= 0 and index != self.sources.currentIndex():
            self.sources.setCurrentIndex(index)

    def _say(self, text: str) -> None:
        self.search_label.setText(text)
        self.search_label.setVisible(bool(text))

    def _add_found(self) -> None:
        known = {self.sources.itemData(i) for i in range(self.sources.count())}
        for camera in self._found:
            if camera.spec not in known:
                self.sources.addItem(camera.label, camera.spec)
                known.add(camera.spec)

    def start_search(self) -> None:
        """在工作线程里搜相机（要几秒），结果排回界面线程加进下拉框。"""

        if self._searching:
            return
        self._searching = True
        self.search_button.setEnabled(False)
        self.search_button.setText('搜索中…')
        self._say('正在搜索海康面阵相机和局域网里的网络摄像机……')

        def work() -> None:
            try:
                report = self._search()
            except Exception as error:  # noqa: BLE001 —— 搜索失败只提示，不影响别的
                report = DiscoveryReport(notes=[f'搜索出错：{error}'])
            gui_thread.post(lambda: self._search_done(report))

        threading.Thread(target=work, name='live-discover', daemon=True).start()

    def _search_done(self, report: DiscoveryReport) -> None:
        try:
            self._searching = False
            self.search_button.setEnabled(True)
            self.search_button.setText('搜索相机')
        except RuntimeError:  # 窗口已经关了
            return
        found = {camera.spec: camera for camera in self._found}
        found.update({camera.spec: camera for camera in report.cameras})
        self._found = list(found.values())
        self._add_found()
        self._say(report.summary())
        self.search_finished.emit()

    def show_channel(self, channel: dict[str, Any]) -> None:
        if channel['name'] != self._channel:
            self._channel = channel['name']
            self._wanted = None
            self.sources.clear()
            for spec, label in channel['sources']:
                self.sources.addItem(label, spec)
            self._add_found()
        self._select_spec(channel.get('spec'))
        self.engine_label.setText(f'引擎：{channel["engine"]}')
        detail = channel['detail'] or f'重连 {channel["reconnects"]} 次 · 引擎异常 {channel["engine_errors"]} 次'
        self.detail_label.setText(detail)


__all__ = ['AlarmPanel', 'DebugBar', 'SnapshotDialog', 'SopPanel', 'card', 'chip', 'muted', 'set_chip']

"""顶栏的视频源选择：配置里的候选、搜到的相机、“自定义…”，选中即切换；旁边是“搜索相机”。

* 搜到的网络摄像机地址里带着 ``用户名:密码`` 占位：选中时弹框问账号密码，填好才切。
* “自定义…”：弹框输入任意写法（``rtsp://…`` / ``hik:序列号`` / ``file:路径`` / ``usb:0``）。
* 正在用的源不在列表里（自定义的、填了账号密码的）时，列表顶上多一项显示它（名字里不带密码）。
* 搜索在工作线程里跑（要几秒），结果经 ``gui_thread.post`` 回到界面线程。
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QPushButton,
    QWidget,
)

from livesop.core.discovery import CREDENTIALS_PLACEHOLDER, DiscoveryReport, FoundCamera, discover_all
from livesop.core.sources import menu_label

from .gui_thread import gui_thread
from .panels import muted

CUSTOM = '__custom__'
SUMMARY_WIDTH = 420


class CredentialsDialog(QDialog):
    """网络摄像机的账号密码。"""

    def __init__(self, address: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f'连接 {address}')
        form = QFormLayout(self)
        form.addRow(QLabel(f'摄像机 {address} 的账号密码（只用来拉流，不会写进配置）'))
        self.user = QLineEdit('admin')
        self.password = QLineEdit()
        self.password.setEchoMode(QLineEdit.EchoMode.Password)
        form.addRow('用户名', self.user)
        form.addRow('密码', self.password)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.password.setFocus()


def ask_credentials_dialog(parent: QWidget, address: str) -> tuple[str, str] | None:
    dialog = CredentialsDialog(address, parent)
    if dialog.exec() != QDialog.DialogCode.Accepted or not dialog.user.text().strip():
        return None
    return dialog.user.text().strip(), dialog.password.text()


def ask_custom_dialog(parent: QWidget) -> str | None:
    text, ok = QInputDialog.getText(
        parent,
        '自定义视频源',
        '写法：rtsp://用户名:密码@IP:554/路径 · hik:序列号 · file:路径 · usb:0',
    )
    return text.strip() if ok and text.strip() else None


class SourcePicker(QWidget):
    switch_source = Signal(str)
    #: 搜索结束（测试用）。
    search_finished = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        search: Callable[[], DiscoveryReport] = discover_all,
        ask_credentials: Callable[[QWidget, str], tuple[str, str] | None] = ask_credentials_dialog,
        ask_custom: Callable[[QWidget], str | None] = ask_custom_dialog,
    ) -> None:
        super().__init__(parent)
        self._search = search
        self._ask_credentials = ask_credentials
        self._ask_custom = ask_custom
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(muted('视频源'))
        self.combo = QComboBox()
        self.combo.setMinimumContentsLength(24)
        self.combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.combo.setToolTip('选中即切换。网络摄像机会先问账号密码；“自定义…”可以输入任意写法')
        self.combo.activated.connect(self._picked)
        layout.addWidget(self.combo)
        self.search_button = QPushButton('搜索相机')
        self.search_button.setToolTip('搜索海康面阵相机（MVS）和局域网里的网络摄像机（ONVIF / 海康 SADP）')
        self.search_button.clicked.connect(self.start_search)
        layout.addWidget(self.search_button)
        self.summary = muted()
        self.summary.hide()
        layout.addWidget(self.summary)
        self._channel: str | None = None
        self._config_sources: list[tuple[str, str]] = []
        self._found: list[FoundCamera] = []
        self._current: str | None = None
        self._wanted: str | None = None
        self._built: tuple | None = None
        self._searching = False

    # ------------------------------------------------------------------ 列表

    def _items(self) -> list[tuple[str, str]]:
        items = list(self._config_sources)
        known = {spec for spec, _label in items}
        for camera in self._found:
            if camera.spec not in known:
                items.append((camera.spec, camera.label))
                known.add(camera.spec)
        if self._current and self._current not in known:
            items.insert(0, (self._current, menu_label(self._current)))
        return items

    def _rebuild(self) -> None:
        items = self._items()
        signature = tuple(items)
        if signature == self._built:
            return
        self._built = signature
        self.combo.blockSignals(True)
        self.combo.clear()
        for spec, label in items:
            self.combo.addItem(label, spec)
        self.combo.insertSeparator(self.combo.count())
        self.combo.addItem('自定义…', CUSTOM)
        self.combo.blockSignals(False)
        self._sync()

    def _sync(self) -> None:
        """下拉框停在正在用的那一项；刚选的还没生效时停在刚选的那项。弹出列表时不动。"""

        if self.combo.view().isVisible():
            return
        spec = self._wanted if self._wanted and self._wanted != self._current else self._current
        if self._wanted == self._current:
            self._wanted = None
        index = self.combo.findData(spec) if spec else -1
        if index >= 0 and index != self.combo.currentIndex():
            self.combo.blockSignals(True)
            self.combo.setCurrentIndex(index)
            self.combo.blockSignals(False)

    def show_channel(self, channel: dict[str, Any]) -> None:
        if channel['name'] != self._channel:
            self._channel = channel['name']
            self._wanted = None
        self._config_sources = list(channel['sources'])
        self._current = channel['spec']
        self._rebuild()
        self._sync()

    # ------------------------------------------------------------------ 选中

    def _picked(self, index: int) -> None:
        spec = self.combo.itemData(index)
        chosen: str | None = None
        if spec == CUSTOM:
            chosen = self._ask_custom(self)
        elif spec and CREDENTIALS_PLACEHOLDER in spec:
            address = spec.split('@', 1)[1].split('/', 1)[0].split(':', 1)[0]
            credentials = self._ask_credentials(self, address)
            if credentials is not None:
                user, password = credentials
                chosen = spec.replace(CREDENTIALS_PLACEHOLDER, f'{user}:{password}')
        elif spec:
            chosen = spec
        if chosen:
            self._wanted = chosen
            self.switch_source.emit(chosen)
            if self.combo.findData(chosen) < 0:  # 列表里没有：先占一项，等通道切过去
                self._current = chosen
                self._rebuild()
        self._sync()

    # ------------------------------------------------------------------ 搜索

    def start_search(self) -> None:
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
        self._rebuild()
        self._say(report.summary())
        self.search_finished.emit()

    def _say(self, text: str) -> None:
        metrics = QFontMetrics(self.summary.font())
        self.summary.setText(metrics.elidedText(text, Qt.TextElideMode.ElideRight, SUMMARY_WIDTH))
        self.summary.setToolTip(text)
        self.summary.setVisible(bool(text))


__all__ = ['CUSTOM', 'CredentialsDialog', 'SourcePicker']

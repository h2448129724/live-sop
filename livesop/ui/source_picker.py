"""视频源选择：顶栏紧凑按钮 + 结构化弹窗（预设/本地视频、RTSP 快捷配置与连接测试、相机搜索与其他源）。

* 顶栏只占一个按钮，显示当前视频源名字（RTSP 自动去掉账号密码）；点击弹出 ``SourcePickerDialog``。
* 「预设与本地视频」：展示配置里的候选源、本机 ``data/videos`` 里的录像文件，支持系统文件选择框直接选本地视频。
* 「RTSP 摄像头」：IP / 端口 / 账号 / 密码 / 厂家流路径模板与完整地址双向同步；自动转义密码里的特殊字符；
  支持后台「测试连接」（返回分辨率、帧率、延迟或精确中文故障诊断）。
* 「搜索相机 / 其他」：异步枚举海康面阵相机（MVS）与局域网网络摄像机（ONVIF / SADP）；点选网络摄像机自动带入 RTSP 页填密码。
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from livesop.core.discovery import CREDENTIALS_PLACEHOLDER, DiscoveryReport, FoundCamera, discover_all
from livesop.core.sources import (
    RTSP_PRESET_PATHS,
    RtspOptions,
    RtspProbeResult,
    SourceError,
    build_rtsp_url,
    mask_url,
    menu_label,
    parse_rtsp_url,
    probe_rtsp,
)

from .gui_thread import gui_thread
from .panels import card, chip, muted, set_chip

VIDEO_FILE_FILTER = '视频文件 (*.mp4 *.avi *.mkv *.mov *.ts *.flv *.m4v);;所有文件 (*)'
VIDEO_EXTENSIONS = frozenset({'.mp4', '.avi', '.mkv', '.mov', '.ts', '.flv', '.m4v'})
BUTTON_MAX_WIDTH = 260

TRANSPORT_ITEMS: tuple[tuple[str, str], ...] = (
    ('TCP（推荐，抗丢包）', 'tcp'),
    ('UDP（更低延迟）', 'udp'),
    ('自动（优先 TCP，失败回退 UDP）', 'auto'),
)


def _source_tag(spec: str) -> str:
    lowered = (spec or '').strip().lower()
    if lowered.startswith(('rtsp://', 'rtsps://')):
        return 'RTSP'
    if lowered.startswith(('http://', 'https://')):
        return 'HTTP'
    if lowered.startswith('file:'):
        return '视频'
    if lowered.startswith('usb:'):
        return 'USB'
    if lowered.startswith('hik:'):
        return '海康'
    if lowered.startswith('synthetic'):
        return '合成'
    return '自定义'


def _browse_video_file(parent: QWidget, start_dir: str) -> str:
    path, _ = QFileDialog.getOpenFileName(parent, '选择本地视频文件', start_dir, VIDEO_FILE_FILTER)
    return path


class CredentialsDialog(QDialog):
    """网络摄像机的账号密码（保留给直接调用场景）。"""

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
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton('取消')
        ok = QPushButton('确定')
        ok.setObjectName('primary')
        cancel.clicked.connect(self.reject)
        ok.clicked.connect(self.accept)
        buttons.addWidget(cancel)
        buttons.addWidget(ok)
        form.addRow(buttons)
        self.password.setFocus()


class SourcePickerDialog(QDialog):
    """选择视频源弹窗：预设与本地视频 / RTSP 摄像机 / 搜索相机与其他源。"""

    search_finished = Signal()
    probe_finished = Signal()

    def __init__(
        self,
        *,
        channel_label: str,
        current_spec: str,
        config_sources: list[tuple[str, str]],
        found_cameras: list[FoundCamera],
        recent_sources: list[tuple[str, str]],
        rtsp_options: RtspOptions,
        base_dir: Path | None = None,
        search: Callable[[], DiscoveryReport] = discover_all,
        probe: Callable[[str, RtspOptions], RtspProbeResult] = lambda url, opts: probe_rtsp(url, options=opts),
        browse_file: Callable[[QWidget, str], str] = _browse_video_file,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f'选择视频源 · {channel_label}')
        self.resize(720, 560)
        self._channel_label = channel_label
        self._current_spec = current_spec
        self._config_sources = list(config_sources)
        self._found = list(found_cameras)
        self._recent = list(recent_sources)
        self._rtsp_options = rtsp_options
        self._base_dir = base_dir
        self._search = search
        self._probe = probe
        self._browse_file = browse_file
        self._searching = False
        self._probing = False
        self._syncing_rtsp = False
        self._closed = False
        self.selected_spec: str | None = None
        self.selected_rtsp_options: RtspOptions | None = None

        self._build()
        self._populate_presets()
        self._populate_found()
        self._prefill_rtsp_from_current()

    # ------------------------------------------------------------------ 构建界面

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel(f'视频源 · {self._channel_label}')
        title.setObjectName('title')
        header.addWidget(title)
        header.addStretch(1)
        current_text = menu_label(self._current_spec) if self._current_spec else '未选择'
        self.current_chip = chip(f'当前：{current_text}', 'accent')
        header.addWidget(self.current_chip)
        root.addLayout(header)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_preset_tab(), '预设与本地视频')
        self.tabs.addTab(self._build_rtsp_tab(), 'RTSP 摄像机')
        self.tabs.addTab(self._build_discover_tab(), '搜索相机 / 其他')
        root.addWidget(self.tabs, 1)

        footer = QHBoxLayout()
        footer.addWidget(muted('提示：RTSP 账号密码仅用于拉流，界面与日志自动隐藏'))
        footer.addStretch(1)
        self.cancel_button = QPushButton('取消')
        self.cancel_button.clicked.connect(self.reject)
        self.apply_button = QPushButton('切换视频源')
        self.apply_button.setObjectName('primary')
        self.apply_button.clicked.connect(self._on_apply)
        footer.addWidget(self.cancel_button)
        footer.addWidget(self.apply_button)
        root.addLayout(footer)

    def _build_preset_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 10, 8, 8)
        layout.setSpacing(10)

        # 预设列表
        list_card, list_layout, list_header = card('配置候选与本机录像（双击即可切换）')
        self.preset_count = muted()
        list_header.addWidget(self.preset_count)
        self.preset_list = QListWidget()
        self.preset_list.setAlternatingRowColors(False)
        self.preset_list.itemDoubleClicked.connect(lambda _item: self._accept_preset())
        list_layout.addWidget(self.preset_list, 1)
        layout.addWidget(list_card, 1)

        # 选择任意本地视频文件
        file_card, file_layout, _file_header = card('选择本地视频文件')
        row = QHBoxLayout()
        row.setSpacing(8)
        self.file_path_edit = QLineEdit()
        self.file_path_edit.setPlaceholderText('选择本地 MP4 / AVI / MKV / MOV 视频文件（循环播放）…')
        self.browse_button = QPushButton('浏览文件…')
        self.browse_button.clicked.connect(self._on_browse_file)
        self.play_file_button = QPushButton('使用此文件')
        self.play_file_button.clicked.connect(self._accept_local_file)
        row.addWidget(self.file_path_edit, 1)
        row.addWidget(self.browse_button)
        row.addWidget(self.play_file_button)
        file_layout.addLayout(row)
        layout.addWidget(file_card)
        return page

    def _build_rtsp_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 10, 8, 8)
        layout.setSpacing(10)

        frame, body, _header = card('RTSP 摄像机参数')
        form = QFormLayout()
        form.setSpacing(8)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        host_row = QHBoxLayout()
        host_row.setSpacing(6)
        self.rtsp_host = QLineEdit()
        self.rtsp_host.setPlaceholderText('例如 192.168.1.64')
        self.rtsp_port = QSpinBox()
        self.rtsp_port.setRange(1, 65535)
        self.rtsp_port.setValue(554)
        self.rtsp_port.setFixedWidth(90)
        host_row.addWidget(self.rtsp_host, 1)
        host_row.addWidget(muted('端口'))
        host_row.addWidget(self.rtsp_port)
        form.addRow('摄像机 IP', host_row)

        auth_row = QHBoxLayout()
        auth_row.setSpacing(6)
        self.rtsp_user = QLineEdit('admin')
        self.rtsp_user.setPlaceholderText('用户名')
        self.rtsp_password = QLineEdit()
        self.rtsp_password.setPlaceholderText('密码（支持 @ # % 等特殊字符）')
        self.rtsp_password.setEchoMode(QLineEdit.EchoMode.Password)
        self.toggle_pwd_button = QPushButton('显示')
        self.toggle_pwd_button.setCheckable(True)
        self.toggle_pwd_button.setFixedWidth(56)
        self.toggle_pwd_button.toggled.connect(self._on_toggle_password)
        auth_row.addWidget(self.rtsp_user, 1)
        auth_row.addWidget(muted('密码'))
        auth_row.addWidget(self.rtsp_password, 2)
        auth_row.addWidget(self.toggle_pwd_button)
        form.addRow('账号密码', auth_row)

        path_row = QHBoxLayout()
        path_row.setSpacing(6)
        self.rtsp_preset = QComboBox()
        for label, path in RTSP_PRESET_PATHS:
            self.rtsp_preset.addItem(label, path)
        self.rtsp_preset.addItem('自定义路径', '')
        self.rtsp_preset.currentIndexChanged.connect(self._on_rtsp_preset_changed)
        self.rtsp_path = QLineEdit('/Streaming/Channels/102')
        path_row.addWidget(self.rtsp_preset)
        path_row.addWidget(self.rtsp_path, 1)
        form.addRow('流路径', path_row)

        self.rtsp_transport = QComboBox()
        for label, value in TRANSPORT_ITEMS:
            self.rtsp_transport.addItem(label, value)
        idx = self.rtsp_transport.findData(self._rtsp_options.transport)
        if idx >= 0:
            self.rtsp_transport.setCurrentIndex(idx)
        form.addRow('传输协议', self.rtsp_transport)

        self.rtsp_url = QLineEdit()
        self.rtsp_url.setPlaceholderText(
            '也可直接粘贴完整地址：rtsp://admin:密码@192.168.1.64:554/Streaming/Channels/102'
        )
        form.addRow('完整地址', self.rtsp_url)

        body.addLayout(form)

        # 连接测试条
        test_row = QHBoxLayout()
        test_row.setSpacing(8)
        self.test_rtsp_button = QPushButton('测试连接')
        self.test_rtsp_button.setToolTip('尝试连接摄像机并读取一帧，检查分辨率、帧率与网络/认证状态')
        self.test_rtsp_button.clicked.connect(self.start_probe)
        self.probe_chip = chip('未测试', 'neutral')
        self.probe_detail = muted('')
        self.probe_detail.setWordWrap(True)
        test_row.addWidget(self.test_rtsp_button)
        test_row.addWidget(self.probe_chip)
        test_row.addWidget(self.probe_detail, 1)
        body.addLayout(test_row)

        layout.addWidget(frame)
        layout.addStretch(1)

        # 双向同步信号
        for widget in (self.rtsp_host, self.rtsp_user, self.rtsp_password, self.rtsp_path):
            widget.textEdited.connect(self._sync_fields_to_url)
        self.rtsp_port.valueChanged.connect(lambda _v: self._sync_fields_to_url())
        self.rtsp_url.textEdited.connect(self._sync_url_to_fields)
        return page

    def _build_discover_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 10, 8, 8)
        layout.setSpacing(10)

        disc_card, disc_layout, disc_header = card('自动搜索相机（海康 MVS / ONVIF / SADP）')
        self.search_button = QPushButton('搜索相机')
        self.search_button.clicked.connect(self.start_search)
        disc_header.addWidget(self.search_button)
        self.search_summary = muted('点击「搜索相机」查找海康面阵相机和局域网网络摄像机')
        self.search_summary.setWordWrap(True)
        disc_layout.addWidget(self.search_summary)
        self.found_list = QListWidget()
        self.found_list.itemDoubleClicked.connect(self._on_found_activated)
        disc_layout.addWidget(self.found_list, 1)
        layout.addWidget(disc_card, 1)

        # 其他源（USB / 海康序列号 / 合成 / 自定义）
        other_card, other_layout, _other_header = card('其他视频源（USB / 海康序列号 / 合成画面 / 自定义）')
        other_row = QHBoxLayout()
        other_row.setSpacing(8)
        self.other_kind = QComboBox()
        self.other_kind.addItem('自定义写法', 'custom')
        self.other_kind.addItem('USB 相机 (usb:序号)', 'usb')
        self.other_kind.addItem('海康面阵相机 (hik:序列号)', 'hik')
        self.other_kind.addItem('合成演示画面 (synthetic:)', 'synthetic')
        self.other_kind.currentIndexChanged.connect(self._on_other_kind_changed)
        self.other_input = QLineEdit()
        self.other_input.setPlaceholderText('输入完整写法，如 usb:0 · hik:DA1234567 · file:samples/demo.mp4')
        other_row.addWidget(self.other_kind)
        other_row.addWidget(self.other_input, 1)
        other_layout.addLayout(other_row)
        layout.addWidget(other_card)
        return page

    # ------------------------------------------------------------------ 填充列表

    def _discover_local_videos(self) -> list[tuple[str, str]]:
        if self._base_dir is None:
            return []
        videos_dir = self._base_dir / 'data' / 'videos'
        if not videos_dir.is_dir():
            return []
        files = [p for p in videos_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        result: list[tuple[str, str]] = []
        for path in files[:20]:
            rel = path.relative_to(self._base_dir)
            spec = f'file:{rel.as_posix()}'
            size_mb = path.stat().st_size / (1024 * 1024)
            result.append((spec, f'本机录像 · {path.name} ({size_mb:.1f} MB)'))
        return result

    def _preset_items(self) -> list[tuple[str, str]]:
        ordered: dict[str, str] = {}
        for spec, label in self._config_sources:
            ordered[spec] = label
        for spec, label in self._recent:
            ordered.setdefault(spec, label)
        if self._current_spec and self._current_spec not in ordered:
            ordered = {self._current_spec: menu_label(self._current_spec), **ordered}
        for spec, label in self._discover_local_videos():
            ordered.setdefault(spec, label)
        return list(ordered.items())

    def _populate_presets(self) -> None:
        self.preset_list.clear()
        items = self._preset_items()
        selected_row = 0
        for index, (spec, label) in enumerate(items):
            tag = _source_tag(spec)
            is_current = spec == self._current_spec
            suffix = '   [当前]' if is_current else ''
            shown_spec = mask_url(spec)
            text = f'[{tag}]  {label}{suffix}\n      {shown_spec}'
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, spec)
            item.setToolTip(shown_spec)
            self.preset_list.addItem(item)
            if is_current:
                selected_row = index
        if items:
            self.preset_list.setCurrentRow(selected_row)
        self.preset_count.setText(f'共 {len(items)} 项')

    def _populate_found(self) -> None:
        self.found_list.clear()
        for camera in self._found:
            suffix = '（双击带入 RTSP 页填密码）' if camera.needs_credentials else '（双击直接切换）'
            item = QListWidgetItem(f'{camera.label}  {suffix}\n      {mask_url(camera.spec)}')
            item.setData(Qt.ItemDataRole.UserRole, camera)
            self.found_list.addItem(item)

    # ------------------------------------------------------------------ RTSP 同步与测试

    def _prefill_rtsp_from_current(self) -> None:
        candidate = ''
        if self._current_spec.lower().startswith(('rtsp://', 'rtsps://')):
            candidate = self._current_spec
        else:
            for spec, _label in self._config_sources:
                if spec.lower().startswith(('rtsp://', 'rtsps://')):
                    candidate = spec
                    break
        if candidate:
            self._load_rtsp_url(candidate)

    def _load_rtsp_url(self, url: str) -> None:
        self._syncing_rtsp = True
        try:
            parts = parse_rtsp_url(url)
            self.rtsp_host.setText(parts.host)
            self.rtsp_port.setValue(parts.port)
            self.rtsp_user.setText(parts.user or 'admin')
            self.rtsp_password.setText(parts.password)
            self.rtsp_path.setText(parts.path or '/')
            preset_idx = self.rtsp_preset.findData(parts.path)
            self.rtsp_preset.setCurrentIndex(preset_idx if preset_idx >= 0 else self.rtsp_preset.count() - 1)
            self.rtsp_url.setText(url)
        finally:
            self._syncing_rtsp = False

    def _on_toggle_password(self, visible: bool) -> None:
        self.rtsp_password.setEchoMode(QLineEdit.EchoMode.Normal if visible else QLineEdit.EchoMode.Password)
        self.toggle_pwd_button.setText('隐藏' if visible else '显示')

    def _on_rtsp_preset_changed(self, _index: int) -> None:
        if self._syncing_rtsp:
            return
        preset_path = self.rtsp_preset.currentData()
        if preset_path:
            self.rtsp_path.setText(preset_path)
            self._sync_fields_to_url()

    def _sync_fields_to_url(self) -> None:
        if self._syncing_rtsp:
            return
        host = self.rtsp_host.text().strip()
        if not host:
            return
        self._syncing_rtsp = True
        try:
            url = build_rtsp_url(
                host,
                port=self.rtsp_port.value(),
                path=self.rtsp_path.text().strip() or '/',
                user=self.rtsp_user.text().strip(),
                password=self.rtsp_password.text(),
            )
            self.rtsp_url.setText(url)
        except SourceError:
            pass
        finally:
            self._syncing_rtsp = False

    def _sync_url_to_fields(self, text: str) -> None:
        if self._syncing_rtsp:
            return
        if not text.strip().lower().startswith(('rtsp://', 'rtsps://')):
            return
        self._syncing_rtsp = True
        try:
            parts = parse_rtsp_url(text.strip())
            self.rtsp_host.setText(parts.host)
            self.rtsp_port.setValue(parts.port)
            self.rtsp_user.setText(parts.user)
            self.rtsp_password.setText(parts.password)
            self.rtsp_path.setText(parts.path)
            preset_idx = self.rtsp_preset.findData(parts.path)
            self.rtsp_preset.setCurrentIndex(preset_idx if preset_idx >= 0 else self.rtsp_preset.count() - 1)
        finally:
            self._syncing_rtsp = False

    def _current_rtsp_url(self) -> str:
        raw = self.rtsp_url.text().strip()
        host = self.rtsp_host.text().strip()
        if host:
            try:
                return build_rtsp_url(
                    host,
                    port=self.rtsp_port.value(),
                    path=self.rtsp_path.text().strip() or '/',
                    user=self.rtsp_user.text().strip(),
                    password=self.rtsp_password.text(),
                )
            except SourceError:
                pass
        return raw

    def _current_rtsp_options(self) -> RtspOptions:
        transport = str(self.rtsp_transport.currentData() or 'tcp')
        return replace(self._rtsp_options, transport=transport)

    def start_probe(self) -> None:
        if self._probing:
            return
        url = self._current_rtsp_url()
        if not url.lower().startswith(('rtsp://', 'rtsps://', 'http://', 'https://')):
            set_chip(self.probe_chip, '地址无效', 'warn')
            self.probe_detail.setText('请先填写摄像机 IP 或完整的 rtsp:// 地址')
            return
        self._probing = True
        self.test_rtsp_button.setEnabled(False)
        self.test_rtsp_button.setText('测试中…')
        set_chip(self.probe_chip, '测试中', 'accent')
        self.probe_detail.setText(f'正在连接 {mask_url(url)} …')
        options = self._current_rtsp_options()

        def work() -> None:
            result = self._probe(url, options)
            gui_thread.post(lambda: self._probe_done(result))

        threading.Thread(target=work, name='live-rtsp-probe', daemon=True).start()

    def _probe_done(self, result: RtspProbeResult) -> None:
        if self._closed:
            return
        try:
            self._probing = False
            self.test_rtsp_button.setEnabled(True)
            self.test_rtsp_button.setText('测试连接')
        except RuntimeError:
            return
        set_chip(self.probe_chip, '连接正常' if result.ok else '连接失败', 'ok' if result.ok else 'ng')
        self.probe_detail.setText(result.message)
        self.probe_finished.emit()

    # ------------------------------------------------------------------ 相机搜索与其他

    def start_search(self) -> None:
        if self._searching:
            return
        self._searching = True
        self.search_button.setEnabled(False)
        self.search_button.setText('搜索中…')
        self.search_summary.setText('正在搜索海康面阵相机和局域网网络摄像机……')

        def work() -> None:
            try:
                report = self._search()
            except Exception as error:  # noqa: BLE001
                report = DiscoveryReport(notes=[f'搜索出错：{error}'])
            gui_thread.post(lambda: self._search_done(report))

        threading.Thread(target=work, name='live-discover', daemon=True).start()

    def _search_done(self, report: DiscoveryReport) -> None:
        if self._closed:
            return
        try:
            self._searching = False
            self.search_button.setEnabled(True)
            self.search_button.setText('搜索相机')
        except RuntimeError:
            return
        merged = {camera.spec: camera for camera in self._found}
        merged.update({camera.spec: camera for camera in report.cameras})
        self._found = list(merged.values())
        self._populate_found()
        self.search_summary.setText(report.summary())
        self.search_finished.emit()

    def _on_found_activated(self, item: QListWidgetItem) -> None:
        camera: FoundCamera | None = item.data(Qt.ItemDataRole.UserRole)
        if camera is None:
            return
        if camera.needs_credentials or CREDENTIALS_PLACEHOLDER in camera.spec:
            cleaned = camera.spec.replace(f'{CREDENTIALS_PLACEHOLDER}@', 'admin:@')
            self._load_rtsp_url(cleaned)
            self.tabs.setCurrentIndex(1)
            self.rtsp_password.setFocus()
            self.probe_detail.setText(f'已填入 {camera.address}，请输入密码后点击「测试连接」或「切换视频源」')
            return
        self.selected_spec = camera.spec
        self.accept()

    def _on_other_kind_changed(self, _index: int) -> None:
        kind = self.other_kind.currentData()
        if kind == 'usb':
            self.other_input.setPlaceholderText('输入相机序号，如 0 或 0,width=1280,height=720')
            if not self.other_input.text().strip():
                self.other_input.setText('0')
        elif kind == 'hik':
            self.other_input.setPlaceholderText('输入海康相机序列号，如 DA1234567')
            self.other_input.clear()
        elif kind == 'synthetic':
            self.other_input.setPlaceholderText('留空默认 synthetic:，或填 seed=1,fps=30')
            self.other_input.clear()
        else:
            self.other_input.setPlaceholderText('输入完整写法，如 usb:0 · hik:DA1234567 · file:samples/demo.mp4')

    # ------------------------------------------------------------------ 确认选择

    def _on_browse_file(self) -> None:
        start_dir = ''
        if self._base_dir is not None:
            videos_dir = self._base_dir / 'data' / 'videos'
            start_dir = str(videos_dir if videos_dir.is_dir() else self._base_dir)
        chosen = self._browse_file(self, start_dir)
        if chosen:
            self.file_path_edit.setText(chosen)

    def _accept_preset(self) -> None:
        item = self.preset_list.currentItem()
        if item is None:
            return
        spec = item.data(Qt.ItemDataRole.UserRole)
        if not spec:
            return
        if CREDENTIALS_PLACEHOLDER in spec:
            cleaned = spec.replace(f'{CREDENTIALS_PLACEHOLDER}@', 'admin:@')
            self._load_rtsp_url(cleaned)
            self.tabs.setCurrentIndex(1)
            self.rtsp_password.setFocus()
            return
        self.selected_spec = spec
        self.accept()

    def _accept_local_file(self) -> None:
        path = self.file_path_edit.text().strip()
        if not path:
            self._on_browse_file()
            path = self.file_path_edit.text().strip()
            if not path:
                return
        self.selected_spec = path if path.lower().startswith('file:') else f'file:{path}'
        self.accept()

    def _on_apply(self) -> None:
        tab = self.tabs.currentIndex()
        if tab == 0:
            if self.file_path_edit.text().strip():
                self._accept_local_file()
            else:
                self._accept_preset()
            return
        if tab == 1:
            url = self._current_rtsp_url()
            if not url.lower().startswith(('rtsp://', 'rtsps://', 'http://', 'https://')):
                QMessageBox.warning(self, 'RTSP 地址不完整', '请先填写摄像机 IP 或完整的 rtsp:// 地址。')
                return
            self.selected_spec = url
            new_opts = self._current_rtsp_options()
            if new_opts != self._rtsp_options:
                self.selected_rtsp_options = new_opts
            self.accept()
            return
        # Tab 2: 优先取输入框，其次取选中的搜索结果
        text = self.other_input.text().strip()
        kind = self.other_kind.currentData()
        if kind == 'synthetic':
            self.selected_spec = f'synthetic:{text}' if text else 'synthetic:'
            self.accept()
            return
        if text:
            if kind == 'usb' and not text.lower().startswith('usb:'):
                self.selected_spec = f'usb:{text}'
            elif kind == 'hik' and not text.lower().startswith('hik:'):
                self.selected_spec = f'hik:{text}'
            else:
                self.selected_spec = text
            self.accept()
            return
        found_item = self.found_list.currentItem()
        if found_item is not None:
            self._on_found_activated(found_item)
            return
        QMessageBox.information(self, '未选择视频源', '请从搜索结果里选择一台相机，或在下方填写视频源。')

    def discovered_cameras(self) -> list[FoundCamera]:
        return list(self._found)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._closed = True
        super().closeEvent(event)


class SourcePicker(QWidget):
    """顶栏的视频源入口：一个紧凑按钮，显示当前视频源并点击弹出 ``SourcePickerDialog``。"""

    switch_source = Signal(str)
    rtsp_options_changed = Signal(object)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        base_dir: Path | None = None,
        rtsp_options_provider: Callable[[], RtspOptions] = RtspOptions,
        search: Callable[[], DiscoveryReport] = discover_all,
        probe: Callable[[str, RtspOptions], RtspProbeResult] = lambda url, opts: probe_rtsp(url, options=opts),
        browse_file: Callable[[QWidget, str], str] = _browse_video_file,
    ) -> None:
        super().__init__(parent)
        self._base_dir = base_dir
        self._rtsp_options_provider = rtsp_options_provider
        self._search = search
        self._probe = probe
        self._browse_file = browse_file

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.pick_button = QPushButton('选择视频源 ▾')
        self.pick_button.setToolTip('点击打开视频源选择弹窗（预设、本地视频、RTSP 摄像机、搜索相机）')
        self.pick_button.clicked.connect(self.open_dialog)
        layout.addWidget(self.pick_button)

        self._channel: str | None = None
        self._channel_label: str = ''
        self._config_sources: list[tuple[str, str]] = []
        self._found: list[FoundCamera] = []
        self._recent: list[tuple[str, str]] = []
        self._current: str = ''
        self._wanted: str | None = None

    def show_channel(self, channel: dict[str, Any]) -> None:
        if channel['name'] != self._channel:
            self._channel = channel['name']
            self._wanted = None
        self._channel_label = channel.get('label') or channel['name']
        self._config_sources = list(channel['sources'])
        self._current = channel['spec']
        if self._wanted == self._current:
            self._wanted = None
        self._refresh_button()

    def _label_for(self, spec: str) -> str:
        for item_spec, label in self._config_sources:
            if item_spec == spec:
                return label
        for item_spec, label in self._recent:
            if item_spec == spec:
                return label
        return menu_label(spec) if spec else '未选择'

    def _refresh_button(self) -> None:
        active = self._wanted or self._current
        label = self._label_for(active)
        metrics = QFontMetrics(self.pick_button.font())
        shown = metrics.elidedText(f'视频源：{label}', Qt.TextElideMode.ElideRight, BUTTON_MAX_WIDTH)
        text = f'{shown} ▾'
        if self.pick_button.text() != text:
            self.pick_button.setText(text)
        tip = f'当前：{mask_url(active)}\n点击打开视频源选择弹窗' if active else '点击打开视频源选择弹窗'
        if self.pick_button.toolTip() != tip:
            self.pick_button.setToolTip(tip)

    def create_dialog(self) -> SourcePickerDialog:
        return SourcePickerDialog(
            channel_label=self._channel_label or (self._channel or '主通道'),
            current_spec=self._wanted or self._current,
            config_sources=self._config_sources,
            found_cameras=self._found,
            recent_sources=self._recent,
            rtsp_options=self._rtsp_options_provider(),
            base_dir=self._base_dir,
            search=self._search,
            probe=self._probe,
            browse_file=self._browse_file,
            parent=self.window(),
        )

    def apply_dialog_result(self, dialog: SourcePickerDialog) -> str | None:
        self._found = dialog.discovered_cameras()
        if dialog.selected_rtsp_options is not None:
            self.rtsp_options_changed.emit(dialog.selected_rtsp_options)
        chosen = dialog.selected_spec
        if chosen:
            self._wanted = chosen
            if all(spec != chosen for spec, _ in self._config_sources) and all(
                spec != chosen for spec, _ in self._recent
            ):
                self._recent.insert(0, (chosen, menu_label(chosen)))
                self._recent = self._recent[:10]
            self._refresh_button()
            self.switch_source.emit(chosen)
        return chosen

    def open_dialog(self) -> str | None:
        dialog = self.create_dialog()
        if dialog.exec() == QDialog.DialogCode.Accepted:
            return self.apply_dialog_result(dialog)
        self._found = dialog.discovered_cameras()
        return None


__all__ = ['CredentialsDialog', 'SourcePicker', 'SourcePickerDialog', 'TRANSPORT_ITEMS']

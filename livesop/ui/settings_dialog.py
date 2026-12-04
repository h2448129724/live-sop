"""设置弹窗：录像设置（原始视频 / 预测后视频独立开关、保存目录、分段时长、帧率与实时状态）与 RTSP 拉流参数。"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from livesop.core.host import LiveHost
from livesop.core.recorder import RecordingSettings
from livesop.core.sources import RtspOptions

from .panels import card, chip, muted, set_chip
from .source_picker import TRANSPORT_ITEMS


def _browse_directory(parent: QWidget, start_dir: str) -> str:
    return QFileDialog.getExistingDirectory(parent, '选择录像保存目录', start_dir)


class SettingsDialog(QDialog):
    """工位设置界面：录像开关与 RTSP 拉流优化参数，支持即时热更新与写入本机默认配置。"""

    def __init__(
        self,
        host: LiveHost,
        *,
        focus_channel: str | None = None,
        initial_tab: int = 0,
        browse_dir: Callable[[QWidget, str], str] = _browse_directory,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.host = host
        self._focus_channel = focus_channel or next(iter(host.channels))
        self._browse_dir = browse_dir
        self.setWindowTitle(f'设置 · {host.config.title}')
        self.resize(620, 520)

        self._build()
        self._load_current()
        self.tabs.setCurrentIndex(max(0, min(self.tabs.count() - 1, initial_tab)))

        self._status_timer = QTimer(self)
        self._status_timer.timeout.connect(self.refresh_status)
        self._status_timer.start(500)
        self.refresh_status()

    # ------------------------------------------------------------------ 构建

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel('系统设置')
        title.setObjectName('title')
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(muted(f'本机覆盖：{self.host.local_config_path().name}'))
        root.addLayout(header)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_recording_tab(), '录像设置')
        self.tabs.addTab(self._build_rtsp_tab(), 'RTSP 与拉流')
        root.addWidget(self.tabs, 1)

        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.save_local_checkbox = QCheckBox(f'保存为本机默认（写入 {self.host.local_config_path().name}）')
        self.save_local_checkbox.setToolTip('勾选后下次启动仍沿用这里的录像与 RTSP 设置；不勾选仅本次运行生效')
        footer.addWidget(self.save_local_checkbox)
        footer.addStretch(1)
        self.apply_button = QPushButton('应用')
        self.apply_button.clicked.connect(self.apply_settings)
        self.ok_button = QPushButton('确定')
        self.ok_button.setObjectName('primary')
        self.ok_button.clicked.connect(self._on_ok)
        self.cancel_button = QPushButton('取消')
        self.cancel_button.clicked.connect(self.reject)
        footer.addWidget(self.cancel_button)
        footer.addWidget(self.apply_button)
        footer.addWidget(self.ok_button)
        root.addLayout(footer)

    def _build_recording_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 10, 8, 8)
        layout.setSpacing(10)

        # 双路开关卡片
        mode_card, mode_layout, _mode_header = card('录像内容（可选，支持单独或同时录制）')
        self.raw_checkbox = QCheckBox('录制原始视频（相机原始画面，无检测框叠加）')
        self.raw_checkbox.setToolTip('后台异步写盘，记录完整原始帧，可用于后续标注和模型训练')
        self.predicted_checkbox = QCheckBox('录制预测后视频（叠加检测框、时间戳与状态灯条）')
        self.predicted_checkbox.setToolTip('记录带推理检测框与 PASS/NG 结果的视频，用于现场复盘与问题追溯')
        mode_layout.addWidget(self.raw_checkbox)
        mode_layout.addWidget(self.predicted_checkbox)
        layout.addWidget(mode_card)

        # 保存路径与分段参数
        param_card, param_layout, _param_header = card('存储与分段参数')
        form = QFormLayout()
        form.setSpacing(8)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        dir_row = QHBoxLayout()
        dir_row.setSpacing(6)
        self.dir_edit = QLineEdit()
        self.browse_dir_button = QPushButton('浏览…')
        self.browse_dir_button.clicked.connect(self._on_browse_dir)
        self.open_dir_button = QPushButton('打开目录')
        self.open_dir_button.clicked.connect(self._on_open_dir)
        dir_row.addWidget(self.dir_edit, 1)
        dir_row.addWidget(self.browse_dir_button)
        dir_row.addWidget(self.open_dir_button)
        form.addRow('保存目录', dir_row)

        opts_row = QHBoxLayout()
        opts_row.setSpacing(10)
        self.segment_spin = QSpinBox()
        self.segment_spin.setRange(0, 240)
        self.segment_spin.setSuffix(' 分钟')
        self.segment_spin.setSpecialValueText('不分段')
        self.segment_spin.setToolTip('每隔指定分钟自动切分新文件，防止异常断电损坏整段长视频（0 = 不分段）')
        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(0, 120)
        self.fps_spin.setSuffix(' FPS')
        self.fps_spin.setSpecialValueText('自动')
        self.fps_spin.setToolTip('0 表示自动跟随当前视频流帧率（拿不到时默认 25 FPS）')
        opts_row.addWidget(self.segment_spin)
        opts_row.addWidget(muted('录制帧率'))
        opts_row.addWidget(self.fps_spin)
        opts_row.addStretch(1)
        form.addRow('自动分段', opts_row)

        param_layout.addLayout(form)
        layout.addWidget(param_card)

        # 实时状态卡片
        status_card, status_layout, status_header = card('当前通道录像状态')
        self.status_channel_label = muted(self._focus_channel)
        status_header.addWidget(self.status_channel_label)
        raw_row = QHBoxLayout()
        self.raw_status_chip = chip('未开启', 'neutral')
        self.raw_status_text = muted('—')
        self.raw_status_text.setWordWrap(True)
        raw_row.addWidget(QLabel('原始视频'))
        raw_row.addWidget(self.raw_status_chip)
        raw_row.addWidget(self.raw_status_text, 1)
        status_layout.addLayout(raw_row)

        pred_row = QHBoxLayout()
        self.pred_status_chip = chip('未开启', 'neutral')
        self.pred_status_text = muted('—')
        self.pred_status_text.setWordWrap(True)
        pred_row.addWidget(QLabel('预测视频'))
        pred_row.addWidget(self.pred_status_chip)
        pred_row.addWidget(self.pred_status_text, 1)
        status_layout.addLayout(pred_row)

        layout.addWidget(status_card)
        layout.addStretch(1)
        return page

    def _build_rtsp_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(8, 10, 8, 8)
        layout.setSpacing(10)

        rtsp_card, rtsp_layout, _header = card('RTSP 网络摄像机拉流优化')
        form = QFormLayout()
        form.setSpacing(8)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.transport_combo = QComboBox()
        for label, value in TRANSPORT_ITEMS:
            self.transport_combo.addItem(label, value)
        form.addRow('传输协议', self.transport_combo)

        self.low_latency_checkbox = QCheckBox('低延迟模式（关闭 FFmpeg 缓存队列，减少端到端延迟）')
        form.addRow('延迟优化', self.low_latency_checkbox)

        self.open_timeout_spin = QSpinBox()
        self.open_timeout_spin.setRange(500, 30000)
        self.open_timeout_spin.setSingleStep(500)
        self.open_timeout_spin.setSuffix(' ms')
        form.addRow('连接超时', self.open_timeout_spin)

        self.read_timeout_spin = QSpinBox()
        self.read_timeout_spin.setRange(500, 30000)
        self.read_timeout_spin.setSingleStep(500)
        self.read_timeout_spin.setSuffix(' ms')
        form.addRow('读帧超时', self.read_timeout_spin)

        self.buffer_size_spin = QSpinBox()
        self.buffer_size_spin.setRange(1, 10)
        self.buffer_size_spin.setSuffix(' 帧')
        self.buffer_size_spin.setToolTip('设为 1 帧延迟最低；网络抖动严重时可适当调大到 2–3 帧')
        form.addRow('解码缓冲', self.buffer_size_spin)

        rtsp_layout.addLayout(form)
        tip = muted('说明：调整 RTSP 参数并点击「应用」后，正在播放 RTSP 的通道会自动按新参数重新连接。')
        tip.setWordWrap(True)
        rtsp_layout.addWidget(tip)
        layout.addWidget(rtsp_card)
        layout.addStretch(1)
        return page

    # ------------------------------------------------------------------ 数据与操作

    def _load_current(self) -> None:
        rec = self.host.recording_settings()
        self.raw_checkbox.setChecked(rec.record_raw)
        self.predicted_checkbox.setChecked(rec.record_predicted)
        self.dir_edit.setText(str(rec.directory))
        self.segment_spin.setValue(round(rec.segment_minutes))
        self.fps_spin.setValue(round(rec.fps))

        rtsp = self.host.rtsp_options()
        idx = self.transport_combo.findData(rtsp.transport)
        if idx >= 0:
            self.transport_combo.setCurrentIndex(idx)
        self.low_latency_checkbox.setChecked(rtsp.low_latency)
        self.open_timeout_spin.setValue(rtsp.open_timeout_ms)
        self.read_timeout_spin.setValue(rtsp.read_timeout_ms)
        self.buffer_size_spin.setValue(rtsp.buffer_size)

    def build_recording_settings(self) -> RecordingSettings:
        text = self.dir_edit.text().strip()
        directory = Path(text).expanduser() if text else self.host.config.data_dir / 'recordings'
        return RecordingSettings(
            directory=directory,
            record_raw=self.raw_checkbox.isChecked(),
            record_predicted=self.predicted_checkbox.isChecked(),
            fps=float(self.fps_spin.value()),
            segment_minutes=float(self.segment_spin.value()),
        )

    def build_rtsp_options(self) -> RtspOptions:
        return RtspOptions(
            transport=str(self.transport_combo.currentData() or 'tcp'),
            open_timeout_ms=self.open_timeout_spin.value(),
            read_timeout_ms=self.read_timeout_spin.value(),
            low_latency=self.low_latency_checkbox.isChecked(),
            buffer_size=self.buffer_size_spin.value(),
        )

    def apply_settings(self) -> bool:
        rec = self.build_recording_settings()
        rtsp = self.build_rtsp_options()
        self.host.update_recording(rec)
        self.host.update_rtsp_options(rtsp, reconnect=True)
        if self.save_local_checkbox.isChecked():
            try:
                self.host.save_settings_override(recording=rec, rtsp=rtsp)
            except Exception as error:  # noqa: BLE001
                QMessageBox.warning(self, '保存本机配置失败', str(error))
                return False
        self.refresh_status()
        return True

    def _on_ok(self) -> None:
        if self.apply_settings():
            self.accept()

    def _on_browse_dir(self) -> None:
        current = self.dir_edit.text().strip() or str(self.host.config.data_dir)
        chosen = self._browse_dir(self, current)
        if chosen:
            self.dir_edit.setText(chosen)

    def _on_open_dir(self) -> None:
        target = Path(self.dir_edit.text().strip() or (self.host.config.data_dir / 'recordings')).expanduser()
        target.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target.resolve())))

    def refresh_status(self) -> None:
        if self._focus_channel not in self.host.channels:
            return
        ch = self.host.channels[self._focus_channel]
        self.status_channel_label.setText(ch.config.label)
        rec = ch.recording_status()
        self._show_track(self.raw_status_chip, self.raw_status_text, rec['raw'])
        self._show_track(self.pred_status_chip, self.pred_status_text, rec['predicted'])

    @staticmethod
    def _show_track(badge: QLabel, detail: QLabel, track: dict) -> None:
        if track['error']:
            set_chip(badge, '写入异常', 'ng')
            detail.setText(track['error'])
            return
        if not track['enabled']:
            set_chip(badge, '未开启', 'neutral')
            summary = f'累计 {track["frames"]} 帧 · {track["segments"]} 段' if track['frames'] else '—'
            detail.setText(summary)
            return
        if track['active']:
            set_chip(badge, '录制中', 'ng')
            name = Path(track['current_path']).name if track['current_path'] else ''
            dropped = f' · 丢 {track["dropped"]} 帧' if track['dropped'] else ''
            detail.setText(f'已录 {track["frames"]} 帧{dropped} · {name}')
        else:
            set_chip(badge, '等待画面', 'warn')
            detail.setText('已开启，收到画面后自动创建文件')

    def closeEvent(self, event) -> None:  # noqa: N802
        self._status_timer.stop()
        super().closeEvent(event)


__all__ = ['SettingsDialog']

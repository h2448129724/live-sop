"""画面下方的状态条：当前步骤、分格进度、用时条、计数；节拍完成 / 停住 / 没画面时换成一条横幅。

* 分格进度：引擎给的一排灯（出片检查是 8 个槽口，左右顺序和画面一致），有片绿、拿不准黄、空的灰色虚线框。
  工程调试里格子下沿显示引擎给的小字（有片概率）。
* 用时条：本节拍用时和“标准”比（最近 PASS 节拍用时的中位数）。满格 = 标准的两倍（不超过超时），标准线在中间；
  没到标准蓝，过了标准黄，到超时的八成红。还没有标准时按超时画，不画标准线。
* 两个节拍之间（空闲，例如出片检查等出片）：照常显示格子，步骤处写“等出片”，用时条空着、不计时。
* 横幅：停住（NG / 超时，带“消音放行”“复位”）、没有画面。
* 看板用大号（``set_large``）：格子、字都放大，给远处看。

只摆宿主视图里现成的数据，不做判断。
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QLineF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from .theme import TEXT_MUTED, tone_color


def time_bar_scale(elapsed: float, standard: float | None, timeout: float | None) -> tuple[float | None, float | None]:
    """``(满格对应的秒数, 标准线位置 0–1)``；都给不出时返回 ``(None, None)``。"""

    if standard:
        full = standard * 2
        if timeout:
            full = min(full, timeout)
        full = max(full, standard)
        return full, min(1.0, standard / full)
    if timeout:
        return timeout, None
    return None, None


def time_tone(elapsed: float, standard: float | None, timeout: float | None) -> str:
    if timeout and elapsed >= 0.8 * timeout:
        return 'ng'
    if standard and elapsed > standard:
        return 'warn'
    return 'accent'


class SegmentBar(QWidget):
    """一排格子：``[(字, 色调, 小字)]``。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.items: list[tuple[str, str, str]] = []
        self.detail = True
        self.large = False
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._apply_height()

    def _apply_height(self) -> None:
        self.setFixedHeight(72 if self.large else 36)

    def set_items(self, items: list[tuple[str, str, str]], *, detail: bool, large: bool) -> None:
        if (items, detail, large) == (self.items, self.detail, self.large):
            return
        self.items, self.detail = list(items), detail
        if large != self.large:
            self.large = large
            self._apply_height()
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        if not self.items:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        gap = 8 if self.large else 5
        count = len(self.items)
        width = (self.width() - gap * (count - 1)) / count
        height = self.height() - 1
        label_font = QFont(self.font())
        label_font.setPixelSize(30 if self.large else 15)
        label_font.setBold(True)
        small_font = QFont(self.font())
        small_font.setPixelSize(10)
        for index, (label, tone, value) in enumerate(self.items):
            rect = QRectF(index * (width + gap) + 0.5, 0.5, width - 1, height)
            color = tone_color(tone)
            if tone in ('ok', 'ng'):
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(color)
                text_color = QColor('#0e1115')
            elif tone == 'warn':
                painter.setPen(QPen(color, 1.5))
                painter.setBrush(tone_color(tone, 70))
                text_color = color
            else:
                painter.setPen(QPen(QColor('#4a5260'), 1.2, Qt.PenStyle.DashLine))
                painter.setBrush(QColor(255, 255, 255, 8))
                text_color = QColor(TEXT_MUTED)
            painter.drawRoundedRect(rect, 5, 5)
            painter.setPen(text_color)
            painter.setFont(label_font)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)
            if self.detail and value and not self.large:
                painter.setFont(small_font)
                painter.drawText(
                    rect.adjusted(0, 0, -4, -1), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom, value
                )
        painter.end()


class TimeBar(QWidget):
    """细条：用时、标准线。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.elapsed = 0.0
        self.standard: float | None = None
        self.timeout: float | None = None
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(12)

    def set_time(self, elapsed: float, standard: float | None, timeout: float | None, *, large: bool) -> None:
        self.elapsed, self.standard, self.timeout = elapsed, standard, timeout
        self.setFixedHeight(16 if large else 12)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        full, marker = time_bar_scale(self.elapsed, self.standard, self.timeout)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        bar_height = self.height() / 2
        top = (self.height() - bar_height) / 2
        track = QRectF(0, top, self.width(), bar_height)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor('#2a2f38'))
        painter.drawRoundedRect(track, bar_height / 2, bar_height / 2)
        if full:
            share = max(0.0, min(1.0, self.elapsed / full))
            painter.setBrush(tone_color(time_tone(self.elapsed, self.standard, self.timeout)))
            painter.drawRoundedRect(QRectF(0, top, self.width() * share, bar_height), bar_height / 2, bar_height / 2)
        if marker is not None:
            x = self.width() * marker
            painter.setPen(QPen(QColor('#c9d1d9'), 2))
            painter.drawLine(QLineF(x, 0, x, self.height()))
        painter.end()


class SopStrip(QFrame):
    reset_clicked = Signal()
    release_clicked = Signal()
    reconnect_clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName('card')
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        row = QHBoxLayout(self)
        row.setContentsMargins(14, 10, 14, 10)
        row.setSpacing(18)

        step = QVBoxLayout()
        step.setSpacing(0)
        self.step_hint = self._label(muted=True)
        self.step_name = self._label()
        step.addWidget(self.step_hint)
        step.addWidget(self.step_name)
        step.addStretch(1)
        row.addLayout(step)

        # 正常时：分格进度 + 用时条 | 计数
        self.normal = QWidget()
        self.normal.setObjectName('plain')
        normal = QHBoxLayout(self.normal)
        normal.setContentsMargins(0, 0, 0, 0)
        normal.setSpacing(18)
        middle = QVBoxLayout()
        middle.setSpacing(6)
        self.segments = SegmentBar()
        self.time_bar = TimeBar()
        times = QHBoxLayout()
        self.time_left = self._label(muted=True)
        self.time_right = self._label(muted=True)
        times.addWidget(self.time_left)
        times.addStretch(1)
        times.addWidget(self.time_right)
        middle.addWidget(self.segments)
        middle.addWidget(self.time_bar)
        middle.addLayout(times)
        normal.addLayout(middle, 1)
        counts = QVBoxLayout()
        counts.setSpacing(0)
        self.big = self._label(align=Qt.AlignmentFlag.AlignRight)
        self.small = self._label(muted=True, align=Qt.AlignmentFlag.AlignRight)
        self.tally = self._label(muted=True, align=Qt.AlignmentFlag.AlignRight)
        counts.addWidget(self.big)
        counts.addWidget(self.small)
        counts.addWidget(self.tally)
        counts.addStretch(1)
        normal.addLayout(counts)
        row.addWidget(self.normal, 1)

        # 横幅：本轮完成 / 停住 / 没有画面
        self.banner = QFrame()
        self.banner.setObjectName('banner')
        banner = QHBoxLayout(self.banner)
        banner.setContentsMargins(16, 8, 12, 8)
        banner.setSpacing(14)
        self.banner_title = self._label()
        self.banner_note = self._label()
        self.release_button = QPushButton('消音放行')
        self.release_button.setToolTip('这一步记为人工放行，继续下一步')
        self.reset_button = QPushButton('复位')
        self.reset_button.setToolTip('放弃这个节拍，从第一步重来（不计入 PASS / NG）')
        self.reconnect_button = QPushButton('立即重连')
        self.reconnect_button.setToolTip('立即尝试重新连接当前视频源，无需等待退避倒计时')
        self.release_button.clicked.connect(self.release_clicked)
        self.reset_button.clicked.connect(self.reset_clicked)
        self.reconnect_button.clicked.connect(self.reconnect_clicked)
        banner.addWidget(self.banner_title)
        banner.addWidget(self.banner_note, 1)
        banner.addWidget(self.reconnect_button)
        banner.addWidget(self.release_button)
        banner.addWidget(self.reset_button)
        self.reconnect_button.hide()
        row.addWidget(self.banner, 1)
        self.banner.hide()

        self._large = False
        self._detail = True
        self._fonts_for: bool | None = None
        self._banner_style: tuple | None = None
        self.mode = 'normal'

    @staticmethod
    def _label(*, muted: bool = False, align: Qt.AlignmentFlag | None = None) -> QLabel:
        label = QLabel()
        if muted:
            label.setObjectName('muted')
        if align is not None:
            label.setAlignment(align | Qt.AlignmentFlag.AlignVCenter)
        return label

    def set_large(self, large: bool) -> None:
        self._large = large

    def set_detail(self, detail: bool) -> None:
        self._detail = detail

    # ------------------------------------------------------------------ 样式

    def _apply_fonts(self) -> None:
        if self._fonts_for == self._large:
            return
        self._fonts_for = self._large
        large = self._large
        self.step_name.setStyleSheet(f'font-size: {40 if large else 22}px; font-weight: 600;')
        self.step_hint.setStyleSheet(f'font-size: {16 if large else 12}px;')
        self.big.setStyleSheet(f'font-size: {48 if large else 24}px; font-weight: 600;')
        for label in (self.small, self.tally, self.time_left, self.time_right):
            label.setStyleSheet(f'font-size: {17 if large else 12}px;')
        self.banner_title.setStyleSheet(f'font-size: {40 if large else 22}px; font-weight: 700;')
        self.banner_note.setStyleSheet(f'font-size: {18 if large else 13}px;')

    def _banner_tone(self, tone: str) -> None:
        color = tone_color(tone)
        self.banner.setStyleSheet(
            f'QFrame#banner {{ background: rgba({color.red()}, {color.green()}, {color.blue()}, 40);'
            f' border: 1px solid {color.name()}; border-radius: 8px; }}'
            f' QFrame#banner QLabel {{ color: {color.name()}; background: transparent; }}'
        )

    # ------------------------------------------------------------------ 数据

    def show_channel(self, channel: dict[str, Any]) -> None:
        self._apply_fonts()
        sop = channel['sop']
        steps = sop['steps']
        index = sop['step_index']
        if index is None:
            index = 0
        label = steps[index]['label'] if steps else '—'
        calibrating = bool(channel.get('calibrating'))
        if calibrating:
            self.step_hint.setText('标定模式')
            self.step_name.setText('槽口标定')
        elif sop['idle']:
            self.step_hint.setText('等下一轮')
            self.step_name.setText(f'等{label}')
        else:
            self.step_hint.setText(f'第 {index + 1} / {len(steps)} 步' if len(steps) > 1 else '第 1 步')
            self.step_name.setText(label)

        if channel['state'] != 'connected':
            self._show_banner(
                '没有画面',
                f'{channel["detail"] or channel["state_text"]}'
                + (f' · 计时暂停 {sop["cycle_elapsed"]:.1f} s' if sop['paused'] else ''),
                'ng',
                buttons=False,
                reconnect=True,
            )
        elif calibrating:
            self._show_normal(channel)
        elif sop['halted']:
            self._show_banner(sop['halt_text'], sop['halt_reason'], sop['halt_tone'], buttons=True)
        else:
            self._show_normal(channel)

    def _show_banner(self, title: str, note: str, tone: str, *, buttons: bool, reconnect: bool = False) -> None:
        self.mode = 'banner'
        self.normal.hide()
        self.banner.show()
        self.banner_title.setText(title)
        self.banner_note.setText(note)
        if self._banner_style != tone:
            self._banner_style = tone
            self._banner_tone(tone)
        self.reconnect_button.setVisible(reconnect)
        self.release_button.setVisible(buttons)
        self.reset_button.setVisible(buttons)

    def _show_normal(self, channel: dict[str, Any]) -> None:
        self.mode = 'normal'
        self.banner.hide()
        self.normal.show()
        sop = channel['sop']
        self.segments.setVisible(bool(channel['indicators']))
        self.segments.set_items(channel['indicators'], detail=self._detail, large=self._large)
        calibrating = bool(channel.get('calibrating'))
        elapsed, standard, timeout = sop['cycle_elapsed'], sop['standard'], sop['timeout']
        if sop['idle'] or calibrating:  # 两轮之间或标定中：不计时
            elapsed = 0.0
        self.time_bar.set_time(elapsed, standard, timeout, large=self._large)
        if calibrating:
            self.time_left.setText('标定中暂停检测（实时预览各槽概率）')
        else:
            self.time_left.setText('两轮之间不计时' if sop['idle'] else f'用时 {elapsed:.1f} s')
        right = []
        if standard:
            right.append(f'标准 {standard:.1f} s')
        if timeout and not sop['idle']:
            right.append(f'超时 {timeout:g} s')
        self.time_right.setText(' · '.join(right))
        hud = channel['hud']
        self.big.setText(hud[0][1] if hud else '')
        self.small.setText('  '.join(f'{name} {value}' for name, value in hud[1:]))
        last = f'上轮 {sop["last_verdict"]} {sop["last_duration"]:.1f} s · ' if sop['last_verdict'] else ''
        self.tally.setText(f'{last}PASS {sop["passed"]} · NG {sop["failed"]}')


__all__ = ['SegmentBar', 'SopStrip', 'TimeBar', 'time_bar_scale', 'time_tone']

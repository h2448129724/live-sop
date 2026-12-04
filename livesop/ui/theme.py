"""深色主题：色调 → 颜色、徽标样式、全局样式表。色调只在这里映射成颜色，别处只认色调名。"""

from __future__ import annotations

import sys

from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import QApplication

TONE_COLOR = {
    'ok': '#3fb950',
    'ng': '#f85149',
    'warn': '#d29922',
    'neutral': '#8b949e',
    'roi': '#58a6ff',
    'accent': '#58a6ff',
}

BACKGROUND = '#14171c'
CARD = '#1b1f26'
BORDER = '#2b313b'
TEXT = '#d6dae0'
TEXT_MUTED = '#8b949e'
CANVAS = '#0e1115'


def tone_color(tone: str, alpha: int = 255) -> QColor:
    color = QColor(TONE_COLOR.get(tone, TONE_COLOR['neutral']))
    color.setAlpha(alpha)
    return color


def chip_style(tone: str) -> str:
    color = tone_color(tone)
    return (
        f'QLabel {{ color: {color.name()}; background: rgba({color.red()}, {color.green()}, {color.blue()}, 38);'
        ' border-radius: 4px; padding: 2px 8px; }'
    )


STYLESHEET = f"""
QWidget {{ background: {BACKGROUND}; color: {TEXT}; font-size: 13px; }}
QFrame#card {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 8px; }}
QFrame#card QLabel, QFrame#card QWidget#plain {{ background: transparent; }}
QLabel#cardTitle {{ font-weight: 600; }}
QLabel#muted {{ color: {TEXT_MUTED}; }}
QLabel#title {{ font-size: 15px; font-weight: 600; }}
QPushButton {{ background: #232833; border: 1px solid #353c48; border-radius: 6px; padding: 4px 12px; }}
QPushButton:hover {{ background: #2b3240; }}
QPushButton:pressed {{ background: #1f242d; }}
QPushButton:checked {{ background: #2f3a4c; border-color: #58a6ff; }}
QComboBox {{ background: #232833; border: 1px solid #353c48; border-radius: 6px; padding: 3px 8px; }}
QComboBox QAbstractItemView {{ background: #232833; selection-background-color: #2f3a4c; }}
QSpinBox {{ background: #232833; border: 1px solid #353c48; border-radius: 5px; padding: 2px 6px; }}
QSpinBox:focus {{ border-color: #58a6ff; }}
QSpinBox::up-button, QSpinBox::down-button {{ width: 16px; background: #2b3240; border: none; }}
QSpinBox::up-button:hover, QSpinBox::down-button:hover {{ background: #364052; }}
QPushButton#primary {{ background: #1f6feb; border-color: #388bfd; color: #ffffff; font-weight: 600; }}
QPushButton#primary:hover {{ background: #388bfd; }}
QPushButton#primary:disabled {{ background: #232833; border-color: #353c48; color: {TEXT_MUTED}; font-weight: normal; }}
QListWidget {{ background: transparent; border: none; }}
QListWidget::item {{ border-bottom: 1px solid {BORDER}; }}
QListWidget::item:selected {{ background: #222833; }}
QProgressBar {{ background: #2a2f38; border: none; border-radius: 2px; max-height: 4px; }}
QProgressBar::chunk {{ background: {TONE_COLOR['accent']}; border-radius: 2px; }}
QStatusBar {{ color: {TEXT_MUTED}; }}
QFrame#drawer {{ background: {BACKGROUND}; border-left: 1px solid {BORDER}; }}
QScrollBar:vertical {{ background: transparent; width: 8px; }}
QScrollBar::handle:vertical {{ background: #353c48; border-radius: 4px; min-height: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
"""


def alarm_button_style(tone: str) -> str:
    """顶栏告警按钮：有待确认告警时红色。"""

    if not tone:
        return ''
    color = tone_color(tone)
    return (
        f'QPushButton {{ color: {color.name()}; border-color: {color.name()};'
        f' background: rgba({color.red()}, {color.green()}, {color.blue()}, 40); }}'
    )


def apply_theme(app: QApplication) -> None:
    family = {'win32': 'Microsoft YaHei', 'darwin': 'PingFang SC'}.get(sys.platform)
    if family:
        font = QFont(family)
        font.setPointSizeF(max(app.font().pointSizeF(), 10.0))
        app.setFont(font)
    app.setStyleSheet(STYLESHEET)


__all__ = [
    'BACKGROUND',
    'CANVAS',
    'STYLESHEET',
    'TEXT_MUTED',
    'TONE_COLOR',
    'alarm_button_style',
    'apply_theme',
    'chip_style',
    'tone_color',
]

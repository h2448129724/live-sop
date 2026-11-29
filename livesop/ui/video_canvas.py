"""视频画布：等比缩放 + 黑边，按归一化坐标画叠层（框、ROI、标签）和四角 HUD；鼠标位置换算成归一化坐标。

叠层不烧进图里：每次重画时按当前图像实际占的矩形换算，缩放窗口时线条照样清楚。结果比画面落后太多帧时叠层变淡，
提醒“这些框是之前那一帧的”。预留了画 ROI 的钩子：``pointer_moved`` / ``clicked`` 发出的就是归一化坐标。
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from livesop.core.overlay import Box, Label, Overlay, Polygon, fit_rect, to_normalized

from .theme import CANVAS, TEXT_MUTED, tone_color

#: 结果比画面落后超过这么多帧，叠层变淡。
STALE_FRAMES = 15


class VideoCanvas(QWidget):
    pointer_moved = Signal(float, float)
    clicked = Signal(float, float)
    resized = Signal()

    def __init__(self, *, compact: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.compact = compact
        self.setMouseTracking(True)
        self.setMinimumSize(160, 90)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._image: QImage | None = None
        self._source_size = (0, 0)
        self._frame_seq = 0
        self._overlays: tuple[Overlay, ...] = ()
        self._result_seq = 0
        self._hud: dict[str, str] = {}
        self._placeholder = '等待视频…'
        self._pointer: tuple[float, float] | None = None
        self.shown_seq = 0

    # ------------------------------------------------------------------ 数据

    def set_image(self, image: QImage, source_size: tuple[int, int], frame_seq: int) -> None:
        self._image, self._source_size, self._frame_seq = image, source_size, frame_seq
        self.shown_seq = frame_seq

    def set_result(self, overlays: tuple[Overlay, ...], frame_seq: int) -> None:
        self._overlays, self._result_seq = overlays, frame_seq

    def set_hud(self, **corners: str) -> None:
        """``top_left`` / ``top_right`` / ``bottom_left`` / ``bottom_right``；空字符串不画。"""

        self._hud.update(corners)

    def set_placeholder(self, text: str) -> None:
        self._placeholder = text

    def clear_image(self) -> None:
        self._image = None
        self.shown_seq = 0

    def image_rect(self) -> tuple[float, float, float, float]:
        width, height = self._source_size
        return fit_rect(width, height, 0, 0, self.width(), self.height())

    # ------------------------------------------------------------------ 绘制

    def paintEvent(self, event) -> None:  # noqa: N802 —— Qt 命名
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(CANVAS))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if self._image is None:
            painter.setPen(QColor(TEXT_MUTED))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._placeholder)
        else:
            rect = self.image_rect()
            painter.drawImage(QRectF(*rect), self._image)
            stale = self._frame_seq - self._result_seq > STALE_FRAMES
            painter.setOpacity(0.4 if stale else 1.0)
            self._paint_overlays(painter, rect)
            painter.setOpacity(1.0)
        self._paint_hud(painter)
        painter.end()

    def _font(self, size: float, bold: bool = False) -> QFont:
        font = QFont(self.font())
        font.setPointSizeF(size)
        font.setBold(bold)
        return font

    def _paint_label(self, painter: QPainter, x: float, y: float, text: str, tone: str) -> None:
        if not text:
            return
        font = self._font(8.5 if self.compact else 10)
        painter.setFont(font)
        metrics = QFontMetrics(font)
        width, height = metrics.horizontalAdvance(text) + 8, metrics.height() + 2
        top = max(0.0, y - height)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(tone_color(tone, 200))
        painter.drawRoundedRect(QRectF(x, top, width, height), 3, 3)
        painter.setPen(QColor('#0d1117'))
        painter.drawText(QRectF(x, top, width, height), Qt.AlignmentFlag.AlignCenter, text)

    def _paint_overlays(self, painter: QPainter, rect: tuple[float, float, float, float]) -> None:
        x, y, w, h = rect
        line = 1.5 if self.compact else 2.0
        for item in self._overlays:
            pen = QPen(tone_color(item.tone), line)
            if isinstance(item, Label):
                self._paint_label(painter, x + item.x * w, y + item.y * h, item.text, item.tone)
                continue
            if getattr(item, 'dashed', False):
                pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            if isinstance(item, Box):
                box = QRectF(x + item.x0 * w, y + item.y0 * h, (item.x1 - item.x0) * w, (item.y1 - item.y0) * h)
                painter.drawRect(box)
                self._paint_label(painter, box.left(), box.top(), item.label, item.tone)
            elif isinstance(item, Polygon):
                points = [QPointF(x + px * w, y + py * h) for px, py in item.points]
                painter.drawPolygon(QPolygonF(points))
                left = min(point.x() for point in points)
                top = min(point.y() for point in points)
                self._paint_label(painter, left, top, item.label, item.tone)

    def _paint_hud(self, painter: QPainter) -> None:
        font = self._font(8.5 if self.compact else 9.5)
        painter.setFont(font)
        metrics = QFontMetrics(font)
        margin = 6
        hud = dict(self._hud)
        if self._pointer is not None and not self.compact:
            hud['bottom_right'] = f'光标 ({self._pointer[0]:.2f}, {self._pointer[1]:.2f})'
        for corner, text in hud.items():
            if not text:
                continue
            width, height = metrics.horizontalAdvance(text) + 12, metrics.height() + 6
            left = margin if corner.endswith('left') else self.width() - width - margin
            top = margin if corner.startswith('top') else self.height() - height - margin
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(20, 23, 28, 200))
            painter.drawRoundedRect(QRectF(left, top, width, height), 4, 4)
            painter.setPen(QColor('#c9d1d9'))
            painter.drawText(QRectF(left, top, width, height), Qt.AlignmentFlag.AlignCenter, text)

    # ------------------------------------------------------------------ 交互（预留画 ROI）

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        point = to_normalized(event.position().x(), event.position().y(), self.image_rect())
        if point != self._pointer:
            self._pointer = point
            if point is not None:
                self.pointer_moved.emit(*point)
            self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._pointer = None
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            point = to_normalized(event.position().x(), event.position().y(), self.image_rect())
            if point is not None:
                self.clicked.emit(*point)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.resized.emit()


__all__ = ['STALE_FRAMES', 'VideoCanvas']

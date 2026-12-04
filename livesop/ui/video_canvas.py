"""视频画布：等比缩放 + 黑边，按归一化坐标画叠层（框、ROI、标签）和四角 HUD；鼠标位置换算成归一化坐标。

叠层不烧进图里：每次重画时按当前图像实际占的矩形换算，缩放窗口时线条照样清楚。结果比画面落后太多帧时叠层变淡，
提醒“这些框是之前那一帧的”。预留了画 ROI 的钩子：``pointer_moved`` / ``clicked`` 发出的就是归一化坐标。
"""

from __future__ import annotations

from PySide6.QtCore import QLineF, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from livesop.core.overlay import Box, Label, Overlay, Polygon, fit_rect, to_normalized
from livesop.core.wafer_slots import SlotLayout

from .theme import CANVAS, TEXT_MUTED, tone_color

#: 结果比画面落后超过这么多帧，叠层变淡。
STALE_FRAMES = 15


class VideoCanvas(QWidget):
    pointer_moved = Signal(float, float)
    clicked = Signal(float, float)
    resized = Signal()
    layout_changed = Signal(object)
    slot_selected = Signal(int)

    def __init__(self, *, compact: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.compact = compact
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setMinimumSize(160, 90)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._image: QImage | None = None
        self._source_size = (0, 0)
        self._frame_seq = 0
        self._overlays: tuple[Overlay, ...] = ()
        self._result_seq = 0
        self._hud: dict[str, str] = {}
        self._placeholder = '等待视频…'
        self._notice = ''
        self._pointer: tuple[float, float] | None = None
        self.shown_seq = 0
        # 槽口标定状态（仅非 compact 画布开启）
        self._calib_layout: SlotLayout | None = None
        self._calib_selected = 0
        self._calib_move_all = False
        self._calib_hover: int | None = None
        self._calib_drag_mode: str | None = None
        self._calib_drag_start: tuple[float, float] | None = None
        self._calib_drag_origin: SlotLayout | None = None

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

    def set_connection_notice(self, text: str) -> None:
        """断流或正在连接但画布还留着旧帧时，在中央叠加一层半透明提示；已连接时传空字符串。"""

        self._notice = text

    def clear_image(self) -> None:
        self._image = None
        self.shown_seq = 0

    def set_calibration(
        self,
        layout: SlotLayout | None,
        *,
        selected: int | None = None,
        move_all: bool | None = None,
    ) -> None:
        """进入 / 更新 / 退出槽口标定模式。传 ``None`` 退出标定。"""

        self._calib_layout = layout
        if layout is None:
            self._calib_hover = None
            self._calib_drag_mode = None
            self._calib_drag_start = None
            self._calib_drag_origin = None
            self.unsetCursor()
        else:
            if selected is not None:
                self._calib_selected = max(0, min(len(layout.anchors) - 1, selected))
            if move_all is not None:
                self._calib_move_all = bool(move_all)
        self.update()

    def set_calibration_selected(self, index: int) -> None:
        if self._calib_layout is None:
            return
        clamped = max(0, min(len(self._calib_layout.anchors) - 1, index))
        if clamped != self._calib_selected:
            self._calib_selected = clamped
            self.update()

    def set_calibration_move_all(self, move_all: bool) -> None:
        if self._calib_move_all != bool(move_all):
            self._calib_move_all = bool(move_all)
            self._update_calib_cursor()
            self.update()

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
            if self._calib_layout is not None:
                self._paint_calibration(painter, rect)
            else:
                painter.setOpacity(0.4 if stale else 1.0)
                self._paint_overlays(painter, rect)
                painter.setOpacity(1.0)
            if self._notice:
                painter.fillRect(QRectF(*rect), QColor(14, 17, 21, 145))
                font = self._font(10 if self.compact else 13, bold=True)
                painter.setFont(font)
                painter.setPen(QColor('#f0f3f6'))
                painter.drawText(QRectF(*rect), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._notice)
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

    def _paint_calibration(self, painter: QPainter, rect: tuple[float, float, float, float]) -> None:
        layout = self._calib_layout
        if layout is None:
            return
        x, y, w, h = rect
        live_tones = [item.tone for item in self._overlays if isinstance(item, Box)]
        boxes = layout.normalized()
        for index, ((cx, top), (x0, y0, x1, y1)) in enumerate(zip(layout.anchors, boxes)):
            live_tone = live_tones[index] if index < len(live_tones) else 'neutral'
            active = self._calib_move_all or index == self._calib_selected
            hovered = index == self._calib_hover and not active
            box = QRectF(x + x0 * w, y + y0 * h, (x1 - x0) * w, (y1 - y0) * h)
            if active:
                border = tone_color('accent')
                painter.setPen(QPen(border, 2.4))
                painter.setBrush(tone_color('accent', 42))
            elif hovered:
                border = QColor('#79c0ff')
                painter.setPen(QPen(border, 2.0))
                painter.setBrush(QColor(121, 192, 255, 24))
            else:
                border = tone_color(live_tone)
                painter.setPen(QPen(border, 1.8))
                painter.setBrush(tone_color(live_tone, 18) if live_tone == 'ok' else Qt.BrushStyle.NoBrush)
            painter.drawRect(box)

            # 槽顶中心锚点十字准星
            ax = x + (cx / layout.frame_w) * w
            ay = y + (top / layout.frame_h) * h
            arm = 7.0 if active else 5.0
            cross_color = QColor('#ffd33d') if active else border
            painter.setPen(QPen(cross_color, 1.8 if active else 1.3))
            painter.drawLine(QLineF(ax - arm, ay, ax + arm, ay))
            painter.drawLine(QLineF(ax, ay - arm, ax, ay + arm))
            painter.setBrush(cross_color)
            painter.setPen(Qt.PenStyle.NoPen)
            radius = 2.6 if active else 2.0
            painter.drawEllipse(QPointF(ax, ay), radius, radius)

            badge_tone = 'accent' if active else live_tone
            self._paint_label(painter, box.left(), box.top(), str(index + 1), badge_tone)

    def _paint_hud(self, painter: QPainter) -> None:
        font = self._font(8.5 if self.compact else 9.5)
        painter.setFont(font)
        metrics = QFontMetrics(font)
        margin = 6
        hud = dict(self._hud)
        if self._calib_layout is not None and not self.compact:
            mode = '整体平移' if self._calib_move_all else f'槽 {self._calib_selected + 1}'
            hud['bottom_left'] = f'标定 · {mode} · 拖动调整 · Alt+拖动整体平移 · 方向键 ±1px（Shift ±5px）'
        if self._pointer is not None and not self.compact:
            if self._calib_layout is not None:
                px = round(self._pointer[0] * self._calib_layout.frame_w)
                py = round(self._pointer[1] * self._calib_layout.frame_h)
                hud['bottom_right'] = f'坐标 ({px}, {py})'
            else:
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

    # ------------------------------------------------------------------ 交互（标定 / 预留画 ROI）

    def _event_frame_point(self, x: float, y: float) -> tuple[float, float] | None:
        layout = self._calib_layout
        if layout is None:
            return None
        rx, ry, rw, rh = self.image_rect()
        if rw <= 0 or rh <= 0:
            return None
        return ((x - rx) / rw) * layout.frame_w, ((y - ry) / rh) * layout.frame_h

    def _hit_slot(self, fx: float, fy: float) -> int | None:
        layout = self._calib_layout
        if layout is None:
            return None
        pad = 8.0
        best_index: int | None = None
        best_dist = float('inf')
        for index, (cx, top) in enumerate(layout.anchors):
            in_box = (
                cx - layout.half_w - pad <= fx <= cx + layout.half_w + pad
                and top - layout.above - pad <= fy <= top + layout.below + pad
            )
            near_anchor = (fx - cx) ** 2 + (fy - top) ** 2 <= 14.0**2
            if not (in_box or near_anchor):
                continue
            mid_y = top + (layout.below - layout.above) * 0.5
            dist = (fx - cx) ** 2 + (fy - mid_y) ** 2
            if dist < best_dist:
                best_dist = dist
                best_index = index
        return best_index

    def _update_calib_cursor(self) -> None:
        if self._calib_layout is None:
            self.unsetCursor()
            return
        if self._calib_drag_mode is not None:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif self._calib_move_all:
            self.setCursor(Qt.CursorShape.SizeAllCursor)
        elif self._calib_hover is not None:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.unsetCursor()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        ex, ey = event.position().x(), event.position().y()
        point = to_normalized(ex, ey, self.image_rect())
        needs_update = False
        if point != self._pointer:
            self._pointer = point
            if point is not None:
                self.pointer_moved.emit(*point)
            needs_update = True

        if self._calib_layout is not None:
            frame_pt = self._event_frame_point(ex, ey)
            if self._calib_drag_mode is not None and frame_pt is not None and self._calib_drag_start is not None:
                origin = self._calib_drag_origin
                if origin is not None:
                    dx = round(frame_pt[0] - self._calib_drag_start[0])
                    dy = round(frame_pt[1] - self._calib_drag_start[1])
                    if self._calib_drag_mode == 'all':
                        updated = origin.shift(dx, dy)
                    else:
                        ox, oy = origin.anchors[self._calib_selected]
                        updated = origin.with_anchor(self._calib_selected, ox + dx, oy + dy)
                    if updated != self._calib_layout:
                        self._calib_layout = updated
                        self.layout_changed.emit(updated)
                        needs_update = True
            else:
                hovered = self._hit_slot(*frame_pt) if (frame_pt is not None and point is not None) else None
                if hovered != self._calib_hover:
                    self._calib_hover = hovered
                    needs_update = True
                self._update_calib_cursor()
        if needs_update:
            self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._pointer = None
        if self._calib_drag_mode is None and self._calib_hover is not None:
            self._calib_hover = None
            self._update_calib_cursor()
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        ex, ey = event.position().x(), event.position().y()
        point = to_normalized(ex, ey, self.image_rect())
        if self._calib_layout is not None:
            self.setFocus()
            frame_pt = self._event_frame_point(ex, ey)
            if frame_pt is not None and point is not None:
                move_all = self._calib_move_all or bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
                if move_all:
                    self._calib_drag_mode = 'all'
                    self._calib_drag_start = frame_pt
                    self._calib_drag_origin = self._calib_layout
                    self._update_calib_cursor()
                    self.update()
                    return
                hit = self._hit_slot(*frame_pt)
                if hit is not None:
                    if hit != self._calib_selected:
                        self._calib_selected = hit
                        self.slot_selected.emit(hit)
                    self._calib_drag_mode = 'single'
                    self._calib_drag_start = frame_pt
                    self._calib_drag_origin = self._calib_layout
                    self._update_calib_cursor()
                    self.update()
                    return
            return
        if point is not None:
            self.clicked.emit(*point)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._calib_drag_mode is not None:
            self._calib_drag_mode = None
            self._calib_drag_start = None
            self._calib_drag_origin = None
            self._update_calib_cursor()
            self.update()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        layout = self._calib_layout
        if layout is None:
            super().keyPressEvent(event)
            return
        key = event.key()
        if Qt.Key.Key_1 <= key <= Qt.Key.Key_8:
            index = key - Qt.Key.Key_1
            if index < len(layout.anchors):
                self._calib_selected = index
                self.slot_selected.emit(index)
                self.update()
                return
        deltas = {
            Qt.Key.Key_Left: (-1, 0),
            Qt.Key.Key_Right: (1, 0),
            Qt.Key.Key_Up: (0, -1),
            Qt.Key.Key_Down: (0, 1),
        }
        if key in deltas:
            step = 5 if (event.modifiers() & Qt.KeyboardModifier.ShiftModifier) else 1
            dx, dy = deltas[key]
            dx *= step
            dy *= step
            if self._calib_move_all:
                updated = layout.shift(dx, dy)
            else:
                cx, top = layout.anchors[self._calib_selected]
                updated = layout.with_anchor(self._calib_selected, cx + dx, top + dy)
            if updated != layout:
                self._calib_layout = updated
                self.layout_changed.emit(updated)
                self.update()
            return
        super().keyPressEvent(event)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.resized.emit()


__all__ = ['STALE_FRAMES', 'VideoCanvas']

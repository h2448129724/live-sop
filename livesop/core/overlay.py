"""画面叠层：全部用归一化坐标 ``[0, 1]``（相对整幅源图，左上角为原点），界面按当前缩放换算后画在画布上。

存告警抓拍时再用 ``paint_overlays`` 换成像素坐标画进图里。色调（``tone``）只表达语义，具体颜色由界面 / 这里的表决定。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

TONES = ('ok', 'ng', 'warn', 'neutral', 'roi', 'accent')

#: 抓拍图上用的颜色（BGR），与界面的色调一致。
TONE_BGR = {
    'ok': (80, 185, 63),
    'ng': (73, 81, 248),
    'warn': (34, 153, 210),
    'neutral': (158, 148, 139),
    'roi': (255, 166, 88),
    'accent': (255, 166, 88),
}


def _unit(value: float, what: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f'{what} 不是有限数：{value!r}')
    return min(1.0, max(0.0, value))


def _tone(tone: str) -> str:
    if tone not in TONES:
        raise ValueError(f'色调应为 {TONES} 之一，实际为 {tone!r}')
    return tone


@dataclass(frozen=True, slots=True)
class Box:
    x0: float
    y0: float
    x1: float
    y1: float
    label: str = ''
    tone: str = 'neutral'
    dashed: bool = False

    def __post_init__(self) -> None:
        x0, x1 = sorted((_unit(self.x0, 'x0'), _unit(self.x1, 'x1')))
        y0, y1 = sorted((_unit(self.y0, 'y0'), _unit(self.y1, 'y1')))
        object.__setattr__(self, 'x0', x0)
        object.__setattr__(self, 'x1', x1)
        object.__setattr__(self, 'y0', y0)
        object.__setattr__(self, 'y1', y1)
        _tone(self.tone)

    @property
    def center(self) -> tuple[float, float]:
        return (self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2


@dataclass(frozen=True, slots=True)
class Polygon:
    points: tuple[tuple[float, float], ...]
    label: str = ''
    tone: str = 'roi'
    dashed: bool = True

    def __post_init__(self) -> None:
        if len(self.points) < 3:
            raise ValueError(f'多边形至少要 3 个点，实际 {len(self.points)} 个')
        points = tuple((_unit(x, 'x'), _unit(y, 'y')) for x, y in self.points)
        object.__setattr__(self, 'points', points)
        _tone(self.tone)


@dataclass(frozen=True, slots=True)
class Label:
    x: float
    y: float
    text: str
    tone: str = 'neutral'

    def __post_init__(self) -> None:
        object.__setattr__(self, 'x', _unit(self.x, 'x'))
        object.__setattr__(self, 'y', _unit(self.y, 'y'))
        _tone(self.tone)


Overlay = Box | Polygon | Label


def point_in_polygon(x: float, y: float, points: tuple[tuple[float, float], ...]) -> bool:
    """射线法：点在多边形内（含边界附近）返回 ``True``。"""

    inside = False
    count = len(points)
    for index in range(count):
        x1, y1 = points[index]
        x2, y2 = points[(index + 1) % count]
        if (y1 > y) != (y2 > y):
            cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < cross:
                inside = not inside
    return inside


def rect_polygon(x0: float, y0: float, x1: float, y1: float) -> tuple[tuple[float, float], ...]:
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def polygon_center(points: tuple[tuple[float, float], ...]) -> tuple[float, float]:
    return sum(x for x, _ in points) / len(points), sum(y for _, y in points) / len(points)


def fit_rect(source_w: float, source_h: float, area_x: float, area_y: float, area_w: float, area_h: float):
    """等比缩放后居中放进区域：返回图像实际占的矩形 ``(x, y, w, h)``（两侧或上下留黑边）。"""

    if source_w <= 0 or source_h <= 0 or area_w <= 0 or area_h <= 0:
        return area_x, area_y, 0.0, 0.0
    scale = min(area_w / source_w, area_h / source_h)
    width, height = source_w * scale, source_h * scale
    return area_x + (area_w - width) / 2, area_y + (area_h - height) / 2, width, height


def to_normalized(px: float, py: float, rect: tuple[float, float, float, float]) -> tuple[float, float] | None:
    """画布上的点 → 归一化坐标；在图像外（黑边上）返回 ``None``。"""

    x, y, w, h = rect
    if w <= 0 or h <= 0:
        return None
    nx, ny = (px - x) / w, (py - y) / h
    if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
        return None
    return nx, ny


def paint_overlays(image: np.ndarray, overlays: tuple[Overlay, ...]) -> np.ndarray:
    """把叠层画进一张 BGR 图的副本（告警抓拍用）。OpenCV 画不了中文，标签只画其中的 ASCII 部分。"""

    canvas = image.copy()
    height, width = canvas.shape[:2]
    thickness = max(2, round(min(width, height) / 300))
    for item in overlays:
        color = TONE_BGR[item.tone]
        if isinstance(item, Box):
            p0 = (round(item.x0 * width), round(item.y0 * height))
            p1 = (round(item.x1 * width), round(item.y1 * height))
            cv2.rectangle(canvas, p0, p1, color, thickness, cv2.LINE_AA)
            text_at = (p0[0], max(14, p0[1] - 6))
        elif isinstance(item, Polygon):
            points = np.array([[round(x * width), round(y * height)] for x, y in item.points], np.int32)
            cv2.polylines(canvas, [points], True, color, thickness, cv2.LINE_AA)
            text_at = (int(points[:, 0].min()), max(14, int(points[:, 1].min()) - 6))
        else:
            text_at = (round(item.x * width), round(item.y * height))
        text = item.text if isinstance(item, Label) else item.label
        ascii_text = text.encode('ascii', 'ignore').decode().strip()
        if ascii_text:
            cv2.putText(canvas, ascii_text, text_at, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return canvas


__all__ = [
    'Box',
    'Label',
    'Overlay',
    'Polygon',
    'TONES',
    'TONE_BGR',
    'fit_rect',
    'paint_overlays',
    'point_in_polygon',
    'polygon_center',
    'rect_polygon',
    'to_normalized',
]

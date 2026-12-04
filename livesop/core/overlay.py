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


def _draw_dashed_line(
    canvas: np.ndarray,
    p0: tuple[int, int],
    p1: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int,
    dash: int = 10,
    gap: int = 6,
) -> None:
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length < 1.0:
        return
    ux, uy = dx / length, dy / length
    step = max(2, dash + gap)
    pos = 0.0
    while pos < length:
        end = min(length, pos + dash)
        s = (round(p0[0] + ux * pos), round(p0[1] + uy * pos))
        e = (round(p0[0] + ux * end), round(p0[1] + uy * end))
        cv2.line(canvas, s, e, color, thickness, cv2.LINE_AA)
        pos += step


def _draw_label_badge(
    canvas: np.ndarray,
    origin: tuple[int, int],
    text: str,
    color: tuple[int, int, int],
    font_scale: float = 0.55,
) -> None:
    ascii_text = text.encode('ascii', 'ignore').decode().strip()
    if not ascii_text:
        return
    (tw, th), baseline = cv2.getTextSize(ascii_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
    h, w = canvas.shape[:2]
    pad_x, pad_y = 5, 3
    x0 = max(0, min(w - tw - 2 * pad_x, origin[0]))
    y1 = max(th + 2 * pad_y, min(h - 1, origin[1]))
    y0 = max(0, y1 - th - 2 * pad_y)
    x1 = min(w - 1, x0 + tw + 2 * pad_x)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), color, -1)
    cv2.putText(
        canvas,
        ascii_text,
        (x0 + pad_x, y1 - pad_y - max(0, baseline // 2)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (17, 17, 13),
        2,
        cv2.LINE_AA,
    )


def paint_overlays(image: np.ndarray, overlays: tuple[Overlay, ...]) -> np.ndarray:
    """把叠层画进一张 BGR 图的副本（告警抓拍与预测录像用）。OpenCV 画不了中文，标签只画其中的 ASCII 部分。"""

    canvas = image.copy()
    height, width = canvas.shape[:2]
    thickness = max(2, round(min(width, height) / 320))
    font_scale = max(0.45, min(0.75, min(width, height) / 1100.0))
    for item in overlays:
        color = TONE_BGR[item.tone]
        if isinstance(item, Box):
            p0 = (round(item.x0 * width), round(item.y0 * height))
            p1 = (round(item.x1 * width), round(item.y1 * height))
            if item.dashed:
                corners = [p0, (p1[0], p0[1]), p1, (p0[0], p1[1])]
                for idx in range(4):
                    _draw_dashed_line(canvas, corners[idx], corners[(idx + 1) % 4], color, thickness)
            else:
                cv2.rectangle(canvas, p0, p1, color, thickness, cv2.LINE_AA)
            text_at = (p0[0], max(18, p0[1] - 2))
        elif isinstance(item, Polygon):
            pts = [(round(x * width), round(y * height)) for x, y in item.points]
            if item.dashed:
                for idx in range(len(pts)):
                    _draw_dashed_line(canvas, pts[idx], pts[(idx + 1) % len(pts)], color, thickness)
            else:
                points = np.array(pts, np.int32)
                cv2.polylines(canvas, [points], True, color, thickness, cv2.LINE_AA)
            text_at = (min(p[0] for p in pts), max(18, min(p[1] for p in pts) - 2))
        else:
            text_at = (round(item.x * width), round(item.y * height))
        text = item.text if isinstance(item, Label) else item.label
        _draw_label_badge(canvas, text_at, text, color, font_scale=font_scale)
    return canvas


def paint_predicted_frame(
    image: np.ndarray,
    overlays: tuple[Overlay, ...],
    *,
    stamp: str = '',
    status_text: str = '',
    indicators: tuple[tuple[str, str, str], ...] = (),
) -> np.ndarray:
    """生成用于「预测后视频」录像的标注帧：叠层 + 左上角时间戳/计数栏 + 可选槽口灯条。"""

    canvas = paint_overlays(image, overlays)
    height, width = canvas.shape[:2]
    info_parts = [part for part in (stamp, status_text) if part]
    banner = ' | '.join(info_parts).encode('ascii', 'ignore').decode().strip()
    if banner:
        scale = max(0.45, min(0.65, width / 1800.0))
        (tw, th), _base = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        box_w = min(width - 12, tw + 18)
        box_h = th + 14
        roi = canvas[6 : 6 + box_h, 6 : 6 + box_w]
        if roi.size:
            dark = np.full_like(roi, (20, 23, 28))
            cv2.addWeighted(dark, 0.72, roi, 0.28, 0.0, roi)
        cv2.putText(
            canvas,
            banner,
            (14, 6 + th + 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (220, 224, 230),
            1,
            cv2.LINE_AA,
        )
    if indicators and height >= 120 and width >= 200:
        count = len(indicators)
        bar_h = max(18, min(28, round(height * 0.04)))
        margin = 8
        gap = 4
        cell_w = max(16, min(42, (width - 2 * margin - gap * (count - 1)) // max(1, count)))
        y0 = height - bar_h - margin
        x = margin
        for label, tone, value in indicators:
            color = TONE_BGR.get(tone, TONE_BGR['neutral'])
            x1 = min(width - margin, x + cell_w)
            if x1 <= x:
                break
            if tone in ('ok', 'ng', 'warn'):
                cv2.rectangle(canvas, (x, y0), (x1, y0 + bar_h), color, -1)
                fg = (17, 17, 13)
            else:
                cv2.rectangle(canvas, (x, y0), (x1, y0 + bar_h), (28, 32, 38), -1)
                cv2.rectangle(canvas, (x, y0), (x1, y0 + bar_h), color, 1)
                fg = (190, 195, 200)
            txt = f'{label}' if not value else f'{label}:{value}'
            ascii_txt = txt.encode('ascii', 'ignore').decode().strip()
            if len(ascii_txt) > 5:
                ascii_txt = label.encode('ascii', 'ignore').decode().strip()
            if ascii_txt:
                cv2.putText(
                    canvas,
                    ascii_txt,
                    (x + 4, y0 + bar_h - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    fg,
                    1,
                    cv2.LINE_AA,
                )
            x = x1 + gap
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
    'paint_predicted_frame',
    'point_in_polygon',
    'polygon_center',
    'rect_polygon',
    'to_normalized',
]

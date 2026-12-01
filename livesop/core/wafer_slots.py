"""8 个槽口的裁剪窗口。训练和实时推理用同一块区域。

锚点写在 ``configs/wafer.yaml`` 的 ``engine.params`` 里。这里的常数只是配置缺了时的备用。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

#: 1280×720 画面上每个槽口的 ``(中心 x, 槽顶 y)``。
ANCHORS: tuple[tuple[int, int], ...] = (
    (303, 494),
    (390, 494),
    (479, 498),
    (578, 500),
    (676, 498),
    (772, 498),
    (863, 500),
    (948, 496),
)

#: 网络输入高、宽。
INPUT_H = 64
INPUT_W = 48
FRAME_W = 1280
FRAME_H = 720
BOX_HALF_W = 18
BOX_ABOVE = 4
BOX_BELOW = 48


@dataclass(frozen=True)
class SlotLayout:
    """参考画面上的锚点和框。真正裁图时再按当前画面的宽高缩放。"""

    anchors: tuple[tuple[int, int], ...]
    frame_w: int = FRAME_W
    frame_h: int = FRAME_H
    half_w: int = BOX_HALF_W
    above: int = BOX_ABOVE
    below: int = BOX_BELOW

    def normalized(self) -> tuple[tuple[float, float, float, float], ...]:
        """归一化矩形 ``(x0, y0, x1, y1)``。"""

        slots = []
        for center_x, top in self.anchors:
            slots.append(
                (
                    (center_x - self.half_w) / self.frame_w,
                    (top - self.above) / self.frame_h,
                    (center_x + self.half_w) / self.frame_w,
                    (top + self.below) / self.frame_h,
                )
            )
        return tuple(slots)


def default_layout() -> SlotLayout:
    return SlotLayout(ANCHORS)


def default_slots() -> tuple[tuple[float, float, float, float], ...]:
    """没有配置时的 8 个归一化矩形。"""

    return default_layout().normalized()


def layout_from_params(params: Mapping | None) -> SlotLayout:
    """读 ``anchors`` / ``frame`` / ``box``。没写锚点就用代码里的备用值。"""

    if not params or params.get('anchors') is None:
        return default_layout()
    anchors = _anchors(params['anchors'])
    frame_w, frame_h = _pair(params.get('frame') or (FRAME_W, FRAME_H), 'frame')
    half_w, above, below = _triple(params.get('box') or (BOX_HALF_W, BOX_ABOVE, BOX_BELOW), 'box')
    if frame_w < 2 or frame_h < 2:
        raise ValueError(f'frame 的宽高要大于 1，实际 {[frame_w, frame_h]}')
    return SlotLayout(anchors, frame_w, frame_h, half_w, above, below)


def load_layout(path: Path | None = None) -> SlotLayout:
    """训练和复核直接读 ``configs/wafer.yaml``，和界面用同一组锚点。"""

    file = path or Path(__file__).resolve().parents[2] / 'configs' / 'wafer.yaml'
    if not file.is_file():
        return default_layout()
    raw = yaml.safe_load(file.read_text(encoding='utf-8')) or {}
    engine = raw.get('engine') or {}
    params = engine.get('params') or {}
    if not isinstance(params, Mapping):
        raise ValueError('engine.params 应为映射')
    return layout_from_params(params)


def _anchors(value: Sequence) -> tuple[tuple[int, int], ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError('anchors 应为 8 个 [中心 x, 槽顶 y]')
    anchors = []
    for index, item in enumerate(value):
        if not isinstance(item, Sequence) or isinstance(item, (str, bytes)) or len(item) != 2:
            raise ValueError(f'第 {index + 1} 个锚点应为 [中心 x, 槽顶 y]')
        anchors.append((int(item[0]), int(item[1])))
    if len(anchors) != 8:
        raise ValueError(f'出片检查要 8 个锚点，实际 {len(anchors)} 个')
    return tuple(anchors)


def _pair(value: Sequence, name: str) -> tuple[int, int]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 2:
        raise ValueError(f'{name} 应为两个数')
    return int(value[0]), int(value[1])


def _triple(value: Sequence, name: str) -> tuple[int, int, int]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 3:
        raise ValueError(f'{name} 应为三个数')
    return int(value[0]), int(value[1]), int(value[2])


def crop_slots(image: np.ndarray, slots: tuple[tuple[float, float, float, float], ...] | None = None) -> np.ndarray:
    """切出 8 块槽口并缩到网络输入。返回 ``uint8 (8, 高, 宽, 3)`` BGR。"""

    boxes = slots or default_slots()
    height, width = image.shape[:2]
    crops = np.empty((len(boxes), INPUT_H, INPUT_W, 3), np.uint8)
    for index, (x0, y0, x1, y1) in enumerate(boxes):
        left, right = int(x0 * width), max(int(x0 * width) + 2, int(x1 * width))
        top, bottom = int(y0 * height), max(int(y0 * height) + 2, int(y1 * height))
        left, top = max(0, left), max(0, top)
        right, bottom = min(width, right), min(height, bottom)
        patch = image[top:bottom, left:right]
        if patch.size == 0:
            patch = np.zeros((INPUT_H, INPUT_W, 3), np.uint8)
        crops[index] = cv2.resize(patch, (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA)
    return crops


__all__ = [
    'ANCHORS',
    'INPUT_H',
    'INPUT_W',
    'SlotLayout',
    'crop_slots',
    'default_layout',
    'default_slots',
    'layout_from_params',
    'load_layout',
]

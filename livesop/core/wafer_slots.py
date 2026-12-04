"""8 个槽口的裁剪窗口。训练和实时推理用同一块区域。

锚点写在 ``configs/wafer.yaml`` 的 ``engine.params`` 里。这里的常数只是配置缺了时的备用。
"""

from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from .config import deep_merge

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

    def _clamp_point(self, x: int, y: int) -> tuple[int, int]:
        return (
            max(0, min(self.frame_w - 1, int(x))),
            max(0, min(self.frame_h - 1, int(y))),
        )

    def with_anchor(self, index: int, x: int, y: int) -> SlotLayout:
        """移动单个槽口锚点（限制在参考画面范围内）。"""

        anchors = list(self.anchors)
        anchors[index] = self._clamp_point(x, y)
        return replace(self, anchors=tuple(anchors))

    def shift(self, dx: int, dy: int) -> SlotLayout:
        """整体平移全部 8 个槽口锚点。"""

        anchors = tuple(self._clamp_point(cx + dx, top + dy) for cx, top in self.anchors)
        return replace(self, anchors=anchors)

    def interpolate_between_ends(self) -> SlotLayout:
        """按 1 号和 8 号槽口的首尾位置，线性等分重排中间 2–7 号槽口。"""

        count = len(self.anchors)
        if count < 3:
            return self
        x0, y0 = self.anchors[0]
        x1, y1 = self.anchors[-1]
        anchors = []
        for index in range(count):
            ratio = index / (count - 1)
            anchors.append(self._clamp_point(round(x0 + (x1 - x0) * ratio), round(y0 + (y1 - y0) * ratio)))
        return replace(self, anchors=tuple(anchors))

    def with_box(self, half_w: int, above: int, below: int) -> SlotLayout:
        """修改裁剪框尺寸（左右半宽、槽顶往上、槽顶往下）。"""

        max_w = max(2, self.frame_w // 2)
        max_h = max(2, self.frame_h // 2)
        return replace(
            self,
            half_w=max(2, min(max_w, int(half_w))),
            above=max(0, min(max_h, int(above))),
            below=max(2, min(max_h, int(below))),
        )

    def to_params(self) -> dict[str, Any]:
        """转为写入 ``engine.params`` 的纯数据类型。"""

        return {
            'frame': [self.frame_w, self.frame_h],
            'box': [self.half_w, self.above, self.below],
            'anchors': [[x, y] for x, y in self.anchors],
        }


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


def local_config_path(config_path: Path) -> Path:
    """本机覆盖配置路径：同目录下的 ``<名字>.local.yaml``（不进仓库）。"""

    resolved = Path(config_path).expanduser().resolve()
    return resolved.with_name(f'{resolved.stem}.local.yaml')


def load_layout(path: Path | None = None) -> SlotLayout:
    """训练和复核直接读 ``configs/wafer.yaml``（并合并同目录 ``.local.yaml``），和界面用同一组锚点。"""

    file = path or Path(__file__).resolve().parents[2] / 'configs' / 'wafer.yaml'
    if not file.is_file():
        return default_layout()
    raw = yaml.safe_load(file.read_text(encoding='utf-8')) or {}
    local = local_config_path(file)
    if local.is_file():
        override = yaml.safe_load(local.read_text(encoding='utf-8')) or {}
        if isinstance(raw, Mapping) and isinstance(override, Mapping):
            raw = deep_merge(raw, override)
    engine = raw.get('engine') or {}
    params = engine.get('params') or {}
    if not isinstance(params, Mapping):
        raise ValueError('engine.params 应为映射')
    return layout_from_params(params)


class _FlowList(list):
    """写 YAML 时按单行流式列表输出，如 ``[303, 494]``。"""


class _SlotYamlDumper(yaml.SafeDumper):
    def increase_indent(self, flow: bool = False, indentless: bool = False) -> Any:
        return super().increase_indent(flow, False)


_SlotYamlDumper.add_representer(
    _FlowList,
    lambda dumper, data: dumper.represent_sequence('tag:yaml.org,2002:seq', data, flow_style=True),
)

_ANCHOR_ITEM_RE = re.compile(r'^(\s*-\s*\[.*\])$')


def _format_local_yaml(data: Mapping[str, Any], layout: SlotLayout) -> str:
    merged: dict[str, Any] = dict(data)
    engine = dict(merged.get('engine') or {})
    params = dict(engine.get('params') or {})
    params['frame'] = _FlowList([layout.frame_w, layout.frame_h])
    params['box'] = _FlowList([layout.half_w, layout.above, layout.below])
    params['anchors'] = [_FlowList([x, y]) for x, y in layout.anchors]
    engine['params'] = params
    merged['engine'] = engine

    dumped = yaml.dump(merged, Dumper=_SlotYamlDumper, allow_unicode=True, sort_keys=False)
    lines = dumped.splitlines()
    out: list[str] = []
    slot_index = 0
    in_anchors = False
    for line in lines:
        if line.strip() == 'anchors:':
            in_anchors = True
            slot_index = 0
            out.append(line)
            continue
        if in_anchors:
            match = _ANCHOR_ITEM_RE.match(line)
            if match and slot_index < len(layout.anchors):
                slot_index += 1
                out.append(f'{match.group(1)}   # 槽{slot_index}')
                continue
            in_anchors = False
        out.append(line)
    header = '# 本机覆盖配置（不进仓库），与同名配置文件深合并；可由界面「标定槽口」保存。\n'
    return header + '\n'.join(out) + '\n'


def save_layout_override(config_path: Path, layout: SlotLayout) -> Path:
    """将槽口锚点与框尺寸写入同目录 ``<名字>.local.yaml``（保留已有其他配置，原子替换）。"""

    target = local_config_path(config_path)
    existing: dict[str, Any] = {}
    if target.is_file():
        loaded = yaml.safe_load(target.read_text(encoding='utf-8')) or {}
        if not isinstance(loaded, Mapping):
            raise ValueError(f'{target.name} 应为映射（键: 值）')
        existing = dict(loaded)
    text = _format_local_yaml(existing, layout)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f'.{target.name}.', suffix='.tmp', dir=target.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            handle.write(text)
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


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
    'local_config_path',
    'save_layout_override',
]

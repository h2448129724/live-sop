"""8 个槽口的裁剪窗口。训练和实时推理用同一块区域。

锚点写在 ``configs/wafer.yaml`` 的 ``engine.params`` 里，每个锚点是槽口中心 ``[中心 x, 中心 y]``，
ROI 尺寸用 ``box: [宽, 高]`` 两个参数控制（同时向后兼容旧配置里的 3 参数 ``[半宽, 上延, 下延]``）。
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

#: 1280×720 画面上每个槽口的 ``(中心 x, 中心 y)``。
ANCHORS: tuple[tuple[int, int], ...] = (
    (303, 516),
    (390, 516),
    (479, 520),
    (578, 522),
    (676, 520),
    (772, 520),
    (863, 522),
    (948, 518),
)

#: 网络输入高、宽。
INPUT_H = 64
INPUT_W = 48
FRAME_W = 1280
FRAME_H = 720
BOX_W = 36
BOX_H = 52


@dataclass(frozen=True)
class SlotLayout:
    """参考画面上的锚点（槽口中心）和 ROI 宽高。真正裁图时再按当前画面的宽高缩放。"""

    anchors: tuple[tuple[int, int], ...]
    frame_w: int = FRAME_W
    frame_h: int = FRAME_H
    box_w: int = BOX_W
    box_h: int = BOX_H

    def box_rect(self, cx: float, cy: float) -> tuple[float, float, float, float]:
        """参考坐标系下的单个槽口像素矩形 ``(left, top, right, bottom)``。"""

        half_w = self.box_w / 2.0
        half_h = self.box_h / 2.0
        return (cx - half_w, cy - half_h, cx + half_w, cy + half_h)

    def normalized(self) -> tuple[tuple[float, float, float, float], ...]:
        """归一化矩形 ``(x0, y0, x1, y1)``。"""

        slots = []
        for cx, cy in self.anchors:
            left, top, right, bottom = self.box_rect(cx, cy)
            slots.append((left / self.frame_w, top / self.frame_h, right / self.frame_w, bottom / self.frame_h))
        return tuple(slots)

    def _clamp_point(self, x: int, y: int) -> tuple[int, int]:
        return (
            max(0, min(self.frame_w - 1, int(x))),
            max(0, min(self.frame_h - 1, int(y))),
        )

    def with_anchor(self, index: int, x: int, y: int) -> SlotLayout:
        """移动单个槽口中心锚点（限制在参考画面范围内）。"""

        anchors = list(self.anchors)
        anchors[index] = self._clamp_point(x, y)
        return replace(self, anchors=tuple(anchors))

    def shift(self, dx: int, dy: int) -> SlotLayout:
        """整体平移全部 8 个槽口锚点。"""

        anchors = tuple(self._clamp_point(cx + dx, cy + dy) for cx, cy in self.anchors)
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

    def with_size(self, width: int, height: int) -> SlotLayout:
        """修改 ROI 尺寸（宽、高）。"""

        return replace(
            self,
            box_w=max(4, min(self.frame_w, int(width))),
            box_h=max(4, min(self.frame_h, int(height))),
        )

    def to_params(self) -> dict[str, Any]:
        """转为写入 ``engine.params`` 的纯数据类型。"""

        return {
            'frame': [self.frame_w, self.frame_h],
            'box': [self.box_w, self.box_h],
            'anchors': [[x, y] for x, y in self.anchors],
        }


def default_layout() -> SlotLayout:
    return SlotLayout(ANCHORS)


def default_slots() -> tuple[tuple[float, float, float, float], ...]:
    """没有配置时的 8 个归一化矩形。"""

    return default_layout().normalized()


def layout_from_params(params: Mapping | None) -> SlotLayout:
    """读 ``anchors`` / ``frame`` / ``box``。

    ``box`` 支持新写法 ``[宽, 高]``（以锚点为中心），也自动兼容旧写法 ``[半宽, 上延, 下延]``
    （会将旧的槽顶锚点换算为像素等价的中心锚点与宽高）。
    """

    if not params or params.get('anchors') is None:
        return default_layout()
    anchors = _anchors(params['anchors'])
    frame_w, frame_h = _pair(params.get('frame') or (FRAME_W, FRAME_H), 'frame')
    if frame_w < 2 or frame_h < 2:
        raise ValueError(f'frame 的宽高要大于 1，实际 {[frame_w, frame_h]}')

    raw_box = params.get('box')
    if raw_box is None:
        box_w, box_h = BOX_W, BOX_H
    elif not isinstance(raw_box, Sequence) or isinstance(raw_box, (str, bytes)):
        raise ValueError('box 应为 [宽, 高]（也兼容旧格式 [半宽, 上延, 下延]）')
    elif len(raw_box) == 2:
        box_w, box_h = int(raw_box[0]), int(raw_box[1])
    elif len(raw_box) == 3:
        half_w, above, below = int(raw_box[0]), int(raw_box[1]), int(raw_box[2])
        box_w = max(4, 2 * half_w)
        box_h = max(4, above + below)
        offset_y = round((below - above) / 2.0)
        anchors = tuple((max(0, min(frame_w - 1, cx)), max(0, min(frame_h - 1, top + offset_y))) for cx, top in anchors)
    else:
        raise ValueError(f'box 应为 2 个数 [宽, 高]（或旧格式 3 个数），实际 {len(raw_box)} 个')

    return SlotLayout(
        anchors,
        frame_w,
        frame_h,
        max(4, min(frame_w, box_w)),
        max(4, min(frame_h, box_h)),
    )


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
    """写 YAML 时按单行流式列表输出，如 ``[303, 516]``。"""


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
    params['box'] = _FlowList([layout.box_w, layout.box_h])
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
    """将槽口锚点与 ROI 宽高写入同目录 ``<名字>.local.yaml``（保留已有其他配置，原子替换）。"""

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
        raise ValueError('anchors 应为 8 个 [中心 x, 中心 y]')
    anchors = []
    for index, item in enumerate(value):
        if not isinstance(item, Sequence) or isinstance(item, (str, bytes)) or len(item) != 2:
            raise ValueError(f'第 {index + 1} 个锚点应为 [中心 x, 中心 y]')
        anchors.append((int(item[0]), int(item[1])))
    if len(anchors) != 8:
        raise ValueError(f'出片检查要 8 个锚点，实际 {len(anchors)} 个')
    return tuple(anchors)


def _pair(value: Sequence, name: str) -> tuple[int, int]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 2:
        raise ValueError(f'{name} 应为两个数')
    return int(value[0]), int(value[1])


def crop_slots(image: np.ndarray, slots: tuple[tuple[float, float, float, float], ...] | None = None) -> np.ndarray:
    """切出 8 块槽口并缩到网络输入。返回 ``uint8 (8, 高, 宽, 3)`` BGR。"""

    boxes = slots or default_slots()
    height, width = image.shape[:2]
    crops = np.empty((len(boxes), INPUT_H, INPUT_W, 3), np.uint8)
    for index, (x0, y0, x1, y1) in enumerate(boxes):
        left, right = int(round(x0 * width)), max(int(round(x0 * width)) + 2, int(round(x1 * width)))
        top, bottom = int(round(y0 * height)), max(int(round(y0 * height)) + 2, int(round(y1 * height)))
        left, top = max(0, left), max(0, top)
        right, bottom = min(width, right), min(height, bottom)
        patch = image[top:bottom, left:right]
        if patch.size == 0:
            patch = np.zeros((INPUT_H, INPUT_W, 3), np.uint8)
        crops[index] = cv2.resize(patch, (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA)
    return crops


def parse_roi_sizes(text: str) -> tuple[tuple[int, int], ...]:
    """解析多 ROI 尺寸写法，如 ``'28x40,36x52,48x68'`` → ``((28, 40), (36, 52), (48, 68))``。"""

    sizes: list[tuple[int, int]] = []
    for raw in text.split(','):
        token = raw.strip().lower().replace('×', 'x')
        if not token:
            continue
        if 'x' not in token:
            raise ValueError(f'ROI 尺寸格式应为 宽x高（如 36x52），实际为 {raw!r}')
        w_str, h_str = token.split('x', 1)
        w, h = int(w_str.strip()), int(h_str.strip())
        if w < 4 or h < 4:
            raise ValueError(f'ROI 尺寸不能小于 4×4，实际为 {raw!r}')
        sizes.append((w, h))
    if not sizes:
        raise ValueError('至少要提供一个有效的 ROI 尺寸')
    return tuple(sizes)


def crop_slot_contexts(
    image: np.ndarray,
    layout: SlotLayout,
    *,
    context_scale: float = 2.0,
    out_w: int = 96,
    out_h: int = 128,
) -> np.ndarray:
    """以每个槽口锚点为中心切出放大 ``context_scale`` 倍的上下文图，用于多 ROI 尺寸在线随机裁剪训练。

    超出画面边缘时用边缘像素补齐，保证槽口中心始终位于上下文图的正中央。返回 ``uint8 (8, out_h, out_w, 3)`` BGR。
    """

    scale = max(1.0, float(context_scale))
    height, width = image.shape[:2]
    sx = width / layout.frame_w
    sy = height / layout.frame_h
    ctx_w = max(4.0, layout.box_w * scale * sx)
    ctx_h = max(4.0, layout.box_h * scale * sy)
    contexts = np.empty((len(layout.anchors), out_h, out_w, 3), np.uint8)
    for index, (cx, cy) in enumerate(layout.anchors):
        px = cx * sx
        py = cy * sy
        x0 = int(round(px - ctx_w / 2.0))
        y0 = int(round(py - ctx_h / 2.0))
        x1 = max(x0 + 2, int(round(px + ctx_w / 2.0)))
        y1 = max(y0 + 2, int(round(py + ctx_h / 2.0)))
        pad_l = max(0, -x0)
        pad_t = max(0, -y0)
        pad_r = max(0, x1 - width)
        pad_b = max(0, y1 - height)
        patch = image[max(0, y0) : min(height, y1), max(0, x0) : min(width, x1)]
        if patch.size == 0:
            patch = np.zeros((out_h, out_w, 3), np.uint8)
        elif pad_l or pad_t or pad_r or pad_b:
            patch = cv2.copyMakeBorder(patch, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
        contexts[index] = cv2.resize(patch, (out_w, out_h), interpolation=cv2.INTER_AREA)
    return contexts


def sample_roi_from_context(
    context: np.ndarray,
    *,
    context_scale: float = 2.0,
    scale_w: float = 1.0,
    scale_h: float = 1.0,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
) -> np.ndarray:
    """从上下文图里按指定宽/高倍率与中心偏移切出单个 ROI，并缩放到网络输入 ``(INPUT_W, INPUT_H)``。

    ``scale_w`` / ``scale_h`` 相对基准 ROI 宽高（``1.0`` 为基准尺寸）；``shift_x`` / ``shift_y`` 为相对基准宽高的偏移比例。
    """

    ch, cw = context.shape[:2]
    ctx = max(1.0, float(context_scale))
    frac_w = min(1.0, max(0.05, float(scale_w) / ctx))
    frac_h = min(1.0, max(0.05, float(scale_h) / ctx))
    cx = (0.5 + float(shift_x) / ctx) * cw
    cy = (0.5 + float(shift_y) / ctx) * ch
    half_w = frac_w * cw / 2.0
    half_h = frac_h * ch / 2.0
    x0 = int(round(cx - half_w))
    x1 = int(round(cx + half_w))
    y0 = int(round(cy - half_h))
    y1 = int(round(cy + half_h))
    # 保持目标裁切尺寸，仅在越界时向内微调
    w_px = max(2, min(cw, x1 - x0))
    h_px = max(2, min(ch, y1 - y0))
    x0 = max(0, min(cw - w_px, x0))
    y0 = max(0, min(ch - h_px, y0))
    patch = context[y0 : y0 + h_px, x0 : x0 + w_px]
    interp = cv2.INTER_AREA if (w_px > INPUT_W or h_px > INPUT_H) else cv2.INTER_LINEAR
    return cv2.resize(patch, (INPUT_W, INPUT_H), interpolation=interp)


__all__ = [
    'ANCHORS',
    'BOX_H',
    'BOX_W',
    'FRAME_H',
    'FRAME_W',
    'INPUT_H',
    'INPUT_W',
    'SlotLayout',
    'crop_slot_contexts',
    'crop_slots',
    'default_layout',
    'default_slots',
    'layout_from_params',
    'load_layout',
    'local_config_path',
    'parse_roi_sizes',
    'sample_roi_from_context',
    'save_layout_override',
]

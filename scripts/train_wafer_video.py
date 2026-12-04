"""从一段录像按最新槽口裁图，训练「有片 / 没片」（默认支持多 ROI 尺寸与多宽高比自适应）。

拿得准的进训练，拿不准的写到 ``data/wafer_review/待定`` 留给人工复核。
模型写到 ``models/wafer_slot.onnx``，和实时推理用的是同一个网络。

    python scripts/train_wafer_video.py /path/to/video.mp4
    python scripts/train_wafer_video.py /path/to/video.mp4 --roi-sizes 28x40,36x52,48x68
    python scripts/train_wafer_video.py /path/to/video.mp4 --roi-scale 0.65:1.5
    python scripts/train_wafer_video.py /path/to/video.mp4 --preview
    python scripts/train_wafer_video.py --reviewed 已标注.mp4 --present-video 全是有片.mp4
"""

from __future__ import annotations

import argparse
import random
import re
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from livesop.core.wafer_slots import (  # noqa: E402
    INPUT_H,
    INPUT_W,
    SlotLayout,
    crop_slot_contexts,
    crop_slots,
    load_layout,
    parse_roi_sizes,
    sample_roi_from_context,
)

REVIEW = ROOT / 'data' / 'wafer_review'
MODEL = ROOT / 'models' / 'wafer_slot.onnx'
EMPTY, PRESENT = 0, 1
NAMES = ('没片', '有片')
DEFAULT_ROI_SCALE = (0.7, 1.45)


def parse_scale_range(text: str) -> tuple[float, float]:
    parts = text.split(':')
    if len(parts) != 2:
        raise ValueError(f'--roi-scale 格式应为 最小:最大（如 0.7:1.45），实际为 {text!r}')
    low, high = float(parts[0]), float(parts[1])
    if not (0.25 <= low <= high <= 3.0):
        raise ValueError(f'--roi-scale 范围需在 0.25 到 3.0 之间且最小 ≤ 最大，实际为 {text!r}')
    return low, high


def resolve_roi_plan(
    layout: SlotLayout,
    *,
    roi_sizes: str | None = None,
    roi_scale: str | None = None,
) -> tuple[list[tuple[float, float]], tuple[float, float], float]:
    """返回 ``(候选 (w倍率, h倍率) 列表, 连续缩放范围, 所需上下文倍数)``。"""

    scale_range = parse_scale_range(roi_scale) if roi_scale else DEFAULT_ROI_SCALE
    size_ratios: list[tuple[float, float]] = []
    if roi_sizes:
        for w, h in parse_roi_sizes(roi_sizes):
            size_ratios.append((w / layout.box_w, h / layout.box_h))
        max_w = max(r[0] for r in size_ratios) * 1.15
        max_h = max(r[1] for r in size_ratios) * 1.15
    else:
        max_w = scale_range[1]
        max_h = scale_range[1]
    context_scale = max(2.0, max_w + 0.3, max_h + 0.3)
    return size_ratios, scale_range, context_scale


def read_crops(video: Path, *, context_scale: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """每隔一帧切一次 8 个槽口。返回基准图 ``(N, 8, H, W, 3)``、扩边上下文 ``(N, 8, 128, 96, 3)`` 和时间（秒）。"""

    layout = load_layout()
    slots = layout.normalized()
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise FileNotFoundError(f'打不开录像：{video}')
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    crops: list[np.ndarray] = []
    contexts: list[np.ndarray] = []
    times: list[float] = []
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % 2 == 0:
            crops.append(crop_slots(frame, slots))
            contexts.append(crop_slot_contexts(frame, layout, context_scale=context_scale))
            times.append(index / fps)
        index += 1
    capture.release()
    if not crops:
        raise RuntimeError(f'录像里没有画面：{video}')
    return np.stack(crops), np.stack(contexts), np.array(times, np.float32)


def _dark_window(median: np.ndarray) -> tuple[int, np.ndarray]:
    """顺着最暗的一条竖缝看。片是缝里多出来的一条亮边，不是整块金属变亮。"""

    column = median.mean(axis=0)
    best_x, best = 0, 1e9
    for x in range(0, median.shape[1] - 7):
        value = float(column[x : x + 8].mean())
        if value < best:
            best_x, best = x, value
    return best_x, median[:, best_x : best_x + 8].mean(axis=1)


def _runs(indexes: list[int]) -> list[list[int]]:
    groups: list[list[int]] = []
    current: list[int] = []
    for index in indexes:
        if current and index != current[-1] + 1:
            groups.append(current)
            current = []
        current.append(index)
    if current:
        groups.append(current)
    return groups


def _judge(profile: np.ndarray, base: np.ndarray) -> tuple[int, float]:
    """有片：暗缝中段亮起来，而且亮边下面还看得到暗缝。手从底下伸进来的不算。"""

    excess = profile - base
    cavity = np.flatnonzero(base < 85)
    if len(cavity) < 8:
        cavity = np.flatnonzero(base <= np.percentile(base, 55))
    usable = cavity[3:] if len(cavity) > 6 else cavity
    bright = [int(row) for row in usable if excess[row] > 55 and profile[row] > 105]
    present = False
    for group in _runs(bright):
        if len(group) < 2:
            continue
        tail = excess[group[-1] + 1 : group[-1] + 8]
        if len(tail) >= 3 and float(tail.min()) < 18:
            present = True
            break
    hand = float(excess[-8:].mean()) > 45
    score = float(excess[usable].max()) if len(usable) else 0.0
    if present and not hand:
        return PRESENT, score
    calm = float(excess[-8:].mean()) < 28 and (len(usable) == 0 or float(excess[usable].max()) < 22)
    if calm:
        return EMPTY, score
    return -1, score


def score_slots(crops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gray = crops.mean(axis=-1)
    median = np.median(gray, axis=0)
    labels = np.full((len(crops), 8), -1, np.int8)
    scores = np.zeros((len(crops), 8), np.float32)
    for slot in range(8):
        _x, base = _dark_window(median[slot])
        x, _base = _dark_window(median[slot])
        for index in range(len(crops)):
            profile = gray[index, slot][:, x : x + 8].mean(axis=1)
            labels[index, slot], scores[index, slot] = _judge(profile, base)
        present = _trim_edges(_long_enough(labels[:, slot] == PRESENT, 3), 1)
        empty = _trim_edges(_long_enough(labels[:, slot] == EMPTY, 8), 2)
        column = np.full(len(crops), -1, np.int8)
        column[empty] = EMPTY
        column[present] = PRESENT
        labels[:, slot] = column
    return labels, scores


def _long_enough(mask: np.ndarray, need: int) -> np.ndarray:
    kept = np.zeros(len(mask), dtype=bool)
    start = None
    for index, flag in enumerate(mask):
        if flag and start is None:
            start = index
        if not flag and start is not None:
            if index - start >= need:
                kept[start:index] = True
            start = None
    if start is not None and len(mask) - start >= need:
        kept[start:] = True
    return kept


def _trim_edges(mask: np.ndarray, margin: int) -> np.ndarray:
    kept = mask.copy()
    start = None
    for index, flag in enumerate(list(mask) + [False]):
        if flag and start is None:
            start = index
        if not flag and start is not None:
            kept[start : start + margin] = False
            kept[max(start, index - margin) : index] = False
            start = None
    return kept


def _spread(indexes: np.ndarray, limit: int) -> np.ndarray:
    if len(indexes) <= limit:
        return indexes
    choice = np.linspace(0, len(indexes) - 1, limit).astype(int)
    return indexes[choice]


def pick_samples(times: np.ndarray, labels: np.ndarray, bright: np.ndarray) -> dict[str, list[tuple[int, int]]]:
    """每类按时间拉开，避免同一瞬间的 8 张图把训练集塞满。"""

    chosen: dict[str, list[tuple[int, int]]] = {'没片': [], '有片': [], '待定': []}
    for slot in range(8):
        column = labels[:, slot]
        for kind, folder, limit in ((EMPTY, '没片', 48), (PRESENT, '有片', 64)):
            chosen[folder].extend((int(i), slot) for i in _spread(np.flatnonzero(column == kind), limit))
        unsure = np.flatnonzero(column < 0)
        if len(unsure) == 0:
            continue
        score = bright[unsure, slot]
        # 靠近分界、又隔开一段时间的，优先拿给人看
        rank = np.argsort(np.abs(score - np.median(score)))
        spaced: list[int] = []
        for index in unsure[rank]:
            if all(abs(times[index] - times[previous]) > 0.6 for previous, _slot in ((i, slot) for i in spaced)):
                spaced.append(int(index))
            if len(spaced) >= 10:
                break
        chosen['待定'].extend((index, slot) for index in spaced)
    return chosen


def _paint(crop: np.ndarray, text: str) -> np.ndarray:
    image = cv2.resize(crop, (144, 192), interpolation=cv2.INTER_NEAREST)
    cv2.putText(image, text, (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    return image


def save_review(crops: np.ndarray, times: np.ndarray, picked: dict[str, list[tuple[int, int]]]) -> None:
    if REVIEW.exists():
        shutil.rmtree(REVIEW)
    for folder, pairs in picked.items():
        directory = REVIEW / folder
        directory.mkdir(parents=True, exist_ok=True)
        tiles = []
        for frame, slot in pairs:
            name = f'槽{slot + 1}_{times[frame]:05.1f}秒.jpg'
            image = _paint(crops[frame, slot], f'{slot + 1} {times[frame]:.1f}s')
            cv2.imwrite(str(directory / name), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
            tiles.append(image)
        if not tiles:
            continue
        width = 12
        rows = []
        for start in range(0, len(tiles), width):
            chunk = tiles[start : start + width]
            if len(chunk) < width:
                pad = np.zeros_like(chunk[0])
                chunk = chunk + [pad] * (width - len(chunk))
            rows.append(np.concatenate(chunk, axis=1))
        sheet = np.vstack(rows)
        cv2.imwrite(str(REVIEW / f'预览_{folder}.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


def contexts_from(
    contexts: np.ndarray, pairs: list[tuple[int, int]], label: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    patches = [contexts[frame, slot] for frame, slot in pairs]
    times = [frame for frame, _slot in pairs]
    if not patches:
        empty = np.zeros((0, 128, 96, 3), np.uint8)
        return empty, np.zeros(0, np.int64), np.zeros(0, np.int64)
    return (
        np.stack(patches).astype(np.uint8),
        np.full(len(patches), label, np.int64),
        np.array(times, np.int64),
    )


def _bgr_to_tensor(crop: np.ndarray) -> np.ndarray:
    rgb = crop[..., ::-1].astype(np.float32) / 255.0
    return np.transpose(rgb, (2, 0, 1))


class Crops(Dataset):
    """基于扩边上下文图的多 ROI 尺寸数据集：训练时动态采样真实不同宽/高/长宽比与微小平移。"""

    def __init__(
        self,
        contexts: np.ndarray,
        labels: np.ndarray,
        *,
        augment: bool,
        context_scale: float = 2.0,
        size_ratios: list[tuple[float, float]] | None = None,
        scale_range: tuple[float, float] = DEFAULT_ROI_SCALE,
        eval_ratio: tuple[float, float] = (1.0, 1.0),
    ) -> None:
        self.contexts = contexts
        self.labels = labels
        self.augment = augment
        self.context_scale = context_scale
        self.size_ratios = list(size_ratios or [])
        self.scale_range = scale_range
        self.eval_ratio = eval_ratio

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        context = self.contexts[index]
        if self.augment:
            if self.size_ratios:
                base_w, base_h = random.choice(self.size_ratios)
                scale_w = base_w * random.uniform(0.9, 1.1)
                scale_h = base_h * random.uniform(0.9, 1.1)
            elif random.random() < 0.2:
                # 保留一定比例的基准尺寸，保证当前标定 ROI 精度拉满
                scale_w, scale_h = 1.0, 1.0
            else:
                low, high = self.scale_range
                scale_w = random.uniform(low, high)
                scale_h = random.uniform(low, high)
            shift_x = random.uniform(-0.10, 0.10)
            shift_y = random.uniform(-0.10, 0.10)
            crop = sample_roi_from_context(
                context,
                context_scale=self.context_scale,
                scale_w=scale_w,
                scale_h=scale_h,
                shift_x=shift_x,
                shift_y=shift_y,
            )
            image = _bgr_to_tensor(crop)
            image = image * random.uniform(0.8, 1.2) + random.uniform(-0.06, 0.06)
            if random.random() < 0.5:
                image = image + np.random.normal(0, 0.02, image.shape).astype(np.float32)
            image = np.clip(image, 0, 1)
        else:
            crop = sample_roi_from_context(
                context,
                context_scale=self.context_scale,
                scale_w=self.eval_ratio[0],
                scale_h=self.eval_ratio[1],
            )
            image = _bgr_to_tensor(crop)
        return torch.from_numpy(np.ascontiguousarray(image)), int(self.labels[index])


class SlotNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 3)),
        )
        self.fc = nn.Linear(64 * 4 * 3, 2)

    def forward(self, crop: torch.Tensor) -> torch.Tensor:
        return self.fc(self.features(crop).flatten(1))


def run_epoch(model, loader, criterion, device, optimizer=None) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    correct = 0
    total = 0
    loss_sum = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if training:
            optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        if training:
            loss.backward()
            optimizer.step()
        loss_sum += float(loss.detach()) * len(labels)
        correct += int((logits.argmax(1) == labels).sum())
        total += len(labels)
    return loss_sum / max(total, 1), correct / max(total, 1)


def holdout_mask(frames: np.ndarray) -> np.ndarray:
    """按取样序号隔段留出验收，避免相邻帧同时出现在训练和验收里。"""

    return (frames % 23) < 4


def _eval_at_ratio(
    model: nn.Module,
    val_contexts: np.ndarray,
    val_labels: np.ndarray,
    *,
    context_scale: float,
    ratio: tuple[float, float],
    device: torch.device,
) -> list[float]:
    batch = np.stack(
        [
            _bgr_to_tensor(
                sample_roi_from_context(ctx, context_scale=context_scale, scale_w=ratio[0], scale_h=ratio[1])
            )
            for ctx in val_contexts
        ]
    ).astype(np.float32)
    with torch.no_grad():
        guessed = model(torch.from_numpy(batch).to(device)).argmax(1).cpu().numpy()
    recalls = []
    for kind in (EMPTY, PRESENT):
        picked = val_labels == kind
        recalls.append(float((guessed[picked] == kind).mean()) if picked.any() else 0.0)
    return recalls


def train(
    contexts: np.ndarray,
    labels: np.ndarray,
    frames: np.ndarray,
    *,
    layout: SlotLayout,
    context_scale: float = 2.0,
    size_ratios: list[tuple[float, float]] | None = None,
    scale_range: tuple[float, float] = DEFAULT_ROI_SCALE,
) -> None:
    hold = holdout_mask(frames)
    # 某一类验收为空时就随机留一点，保证两类都能看召回
    for kind in (EMPTY, PRESENT):
        chosen = np.flatnonzero(labels == kind)
        if chosen.size and not np.any(hold[chosen]):
            rng = np.random.default_rng(0)
            hold[rng.choice(chosen, size=max(1, len(chosen) // 5), replace=False)] = True
    train_x, train_y = contexts[~hold], labels[~hold]
    val_x, val_y = contexts[hold], labels[hold]
    print(
        f'训练 {len(train_y)}（没片 {int((train_y == 0).sum())}，有片 {int((train_y == 1).sum())}），'
        f'验收 {len(val_y)}（没片 {int((val_y == 0).sum())}，有片 {int((val_y == 1).sum())}）'
    )
    if size_ratios:
        sizes_text = ', '.join(f'{round(rw * layout.box_w)}×{round(rh * layout.box_h)}' for rw, rh in size_ratios)
        print(f'多 ROI 训练模式：指定尺寸 [{sizes_text}]（±10% 微调）')
        eval_ratios = list(size_ratios)
    else:
        low, high = scale_range
        print(
            f'多 ROI 训练模式：基准 {layout.box_w}×{layout.box_h}，宽/高独立随机缩放 {low:.2f}×–{high:.2f}×（含不同宽高比与中心微移）'
        )
        eval_ratios = [(low, low), (1.0, 1.0), (high, high), (min(high, 1.25), max(low, 0.85))]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('设备', device)
    model = SlotNet().to(device)
    counts = np.bincount(train_y, minlength=2).astype(np.float32)
    weights = torch.tensor(counts.sum() / np.maximum(counts, 1), device=device)
    criterion = nn.CrossEntropyLoss(weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_loader = DataLoader(
        Crops(
            train_x,
            train_y,
            augment=True,
            context_scale=context_scale,
            size_ratios=size_ratios,
            scale_range=scale_range,
        ),
        batch_size=64,
        shuffle=True,
    )
    val_loader = DataLoader(
        Crops(val_x, val_y, augment=False, context_scale=context_scale, eval_ratio=(1.0, 1.0)),
        batch_size=128,
    )
    best_score = -1.0
    best_state = None
    for epoch in range(1, 29):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        model.eval()
        base_recalls = _eval_at_ratio(model, val_x, val_y, context_scale=context_scale, ratio=(1.0, 1.0), device=device)
        all_weakest = [
            min(_eval_at_ratio(model, val_x, val_y, context_scale=context_scale, ratio=r, device=device))
            for r in eval_ratios
        ]
        # 综合基准尺寸与多尺度最差召回，挑泛化最稳的权重
        score = 0.5 * min(base_recalls) + 0.5 * (sum(all_weakest) / len(all_weakest))
        print(
            f'第 {epoch:02d} 轮  训练 {train_acc:.3f}  验收 {val_acc:.3f}  '
            f'基准(没片 {base_recalls[0]:.3f} / 有片 {base_recalls[1]:.3f})  '
            f'多尺寸均最差 {sum(all_weakest) / len(all_weakest):.3f}  损失 {train_loss:.3f}/{val_loss:.3f}'
        )
        if score > best_score:
            best_score = score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    print('多 ROI 尺寸验收召回：')
    for rw, rh in eval_ratios:
        rec = _eval_at_ratio(model, val_x, val_y, context_scale=context_scale, ratio=(rw, rh), device=device)
        w_px, h_px = round(rw * layout.box_w), round(rh * layout.box_h)
        print(f'  ROI {w_px:3d}×{h_px:<3d} ({rw:.2f}×, {rh:.2f}×) → 没片 {rec[0]:.3f}  有片 {rec[1]:.3f}')
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    if MODEL.is_file():
        backup = MODEL.with_name('wafer_slot.before-video.onnx')
        if not backup.exists():
            shutil.copy2(MODEL, backup)
    torch.onnx.export(
        model.cpu(),
        torch.zeros(1, 3, INPUT_H, INPUT_W),
        str(MODEL),
        input_names=['crop'],
        output_names=['logits'],
        dynamic_axes={'crop': {0: 'n'}, 'logits': {0: 'n'}},
        opset_version=17,
        dynamo=False,
    )
    print(f'模型已写入 {MODEL}，综合多尺度得分 {best_score:.3f}')


_LABELED = re.compile(r'槽(\d+)_(\d+(?:\.\d+)?)秒\.jpg$')


def from_reviewed(video: Path, *, context_scale: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按文件夹里的文件名，回到原录像切出没被字压过的扩边槽口上下文图。"""

    _crops, contexts, times = read_crops(video, context_scale=context_scale)
    patches: list[np.ndarray] = []
    labels: list[int] = []
    frames: list[int] = []
    for folder, label in (('没片', EMPTY), ('有片', PRESENT)):
        directory = REVIEW / folder
        if not directory.is_dir():
            continue
        kept = 0
        for path in sorted(directory.glob('*.jpg')):
            match = _LABELED.fullmatch(path.name)
            if match is None:
                continue
            slot = int(match.group(1)) - 1
            moment = float(match.group(2))
            index = int(np.argmin(np.abs(times - moment)))
            if abs(float(times[index]) - moment) > 0.2 or not 0 <= slot < 8:
                continue
            patches.append(contexts[index, slot])
            labels.append(label)
            frames.append(index)
            kept += 1
        print(f'{folder} 从录像对上 {kept} 张')
    if not patches:
        raise FileNotFoundError(f'{REVIEW} 里没有能对上录像的图')
    return np.stack(patches).astype(np.uint8), np.array(labels, np.int64), np.array(frames, np.int64)


def all_present(video: Path, *, context_scale: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """整段都是有片。每隔几帧把 8 个槽口都收进来，并留一份图在有片文件夹。"""

    crops, contexts, times = read_crops(video, context_scale=context_scale)
    directory = REVIEW / '有片'
    directory.mkdir(parents=True, exist_ok=True)
    patches: list[np.ndarray] = []
    frames: list[int] = []
    for index in range(0, len(times), 2):
        for slot in range(8):
            patches.append(contexts[index, slot])
            frames.append(10000 + index)
            view = cv2.resize(crops[index, slot], (144, 192), interpolation=cv2.INTER_NEAREST)
            cv2.putText(
                view,
                f'{slot + 1} {times[index]:.1f}s',
                (4, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imwrite(str(directory / f'槽{slot + 1}_1649_{times[index]:04.1f}秒.jpg'), view)
    print(f'有片录像补了 {len(patches)} 张（8 槽 × {len(times) // 2} 帧）')
    return (
        np.stack(patches).astype(np.uint8),
        np.full(len(patches), PRESENT, np.int64),
        np.array(frames, np.int64),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description='按最新槽口裁录像，训练多 ROI 尺寸自适应的有片/没片模型')
    parser.add_argument('video', nargs='?', type=Path)
    parser.add_argument('--preview', action='store_true', help='只裁图和分类，先不训练')
    parser.add_argument('--reviewed', type=Path, help='已经分好没片/有片的那一段录像，按文件夹文件名回切')
    parser.add_argument('--present-video', type=Path, help='整段都是有片的录像，8 个槽口全部当作有片')
    parser.add_argument(
        '--roi-sizes',
        type=str,
        default=None,
        help='显式指定多组 ROI 宽x高（逗号分隔，如 28x40,36x52,48x68），训练与验收同时覆盖这些尺寸',
    )
    parser.add_argument(
        '--roi-scale',
        type=str,
        default=None,
        help='宽/高独立随机缩放倍率范围（默认 0.7:1.45），未传 --roi-sizes 时生效',
    )
    args = parser.parse_args()
    layout = load_layout()
    size_ratios, scale_range, context_scale = resolve_roi_plan(
        layout, roi_sizes=args.roi_sizes, roi_scale=args.roi_scale
    )

    if args.present_video is not None:
        if args.reviewed is None:
            parser.error('补有片录像时要同时给 --reviewed，好把没片一起训上')
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        images_r, labels_r, frames_r = from_reviewed(args.reviewed.expanduser(), context_scale=context_scale)
        images_p, labels_p, frames_p = all_present(args.present_video.expanduser(), context_scale=context_scale)
        train(
            np.concatenate([images_r, images_p]),
            np.concatenate([labels_r, labels_p]),
            np.concatenate([frames_r, frames_p]),
            layout=layout,
            context_scale=context_scale,
            size_ratios=size_ratios,
            scale_range=scale_range,
        )
        return
    if args.video is None:
        parser.error('要给录像路径，或同时给 --reviewed 和 --present-video')
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    crops, contexts, times = read_crops(args.video.expanduser(), context_scale=context_scale)
    print(f'切了 {len(times)} 帧 × 8 槽（基准 ROI {layout.box_w}×{layout.box_h}，来自 wafer.yaml / wafer.local.yaml）')
    labels, bright = score_slots(crops)
    for slot in range(8):
        counts = [int((labels[:, slot] == kind).sum()) for kind in (EMPTY, -1, PRESENT)]
        print(f'槽{slot + 1}  没片 {counts[0]:4d}  待定 {counts[1]:4d}  有片 {counts[2]:4d}')
    picked = pick_samples(times, labels, bright)
    save_review(crops, times, picked)
    for name, pairs in picked.items():
        print(f'{name} 存了 {len(pairs)} 张 → {REVIEW / name}')
    present = picked['有片']
    empty = picked['没片']
    if args.preview:
        return
    if len(present) < 8 or len(empty) < 8:
        raise RuntimeError(f'清楚的样本不够（没片 {len(empty)}，有片 {len(present)}），先看 data/wafer_review')
    images_e, labels_e, frames_e = contexts_from(contexts, empty, EMPTY)
    images_p, labels_p, frames_p = contexts_from(contexts, present, PRESENT)
    train(
        np.concatenate([images_e, images_p]),
        np.concatenate([labels_e, labels_p]),
        np.concatenate([frames_e, frames_p]),
        layout=layout,
        context_scale=context_scale,
        size_ratios=size_ratios,
        scale_range=scale_range,
    )


if __name__ == '__main__':
    main()

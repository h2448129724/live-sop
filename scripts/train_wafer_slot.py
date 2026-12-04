"""用你确认过的样张训练「槽口有没有圆片」，写出 ``models/wafer_slot.onnx``（默认支持多 ROI 尺寸与多宽高比自适应）。

在 onnx-gpu 环境里运行：

    python scripts/train_wafer_slot.py
    python scripts/train_wafer_slot.py --roi-sizes 28x40,36x52,48x68
    python scripts/train_wafer_slot.py --roi-scale 0.65:1.5

``data/wafer_review`` 里两个文件夹是标准：空、有片。
文件名里的槽号、录像和时间会回到原视频切出干净的扩边槽口上下文图，训练时按多种 ROI 宽/高动态裁剪。
每个确认点前后最多 8 秒、并且更靠近同一类的帧也算这一类。
离开确认点 0.12 秒以后，还要和当前模型判成同一类才收下，避免把已经变了状态的画面标进去。
三段录像都参加训练。同一槽、同一类至少有 3 张确认图时，留出约四分之一做验收。
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from livesop.core.wafer_infer import CLASS_PRESENT, SlotPredictor  # noqa: E402
from livesop.core.wafer_slots import (  # noqa: E402
    INPUT_H,
    INPUT_W,
    SlotLayout,
    crop_slot_contexts,
    load_layout,
    parse_roi_sizes,
    sample_roi_from_context,
)

REVIEW = ROOT / 'data' / 'wafer_review'
VIDEOS = ROOT / 'data' / 'videos'
MODEL = ROOT / 'models' / 'wafer_slot.onnx'
EMPTY, PRESENT = 0, 1
NAMES = ('空', '有片')
CLASS_COUNT = 2
RADIUS_S = 8.0
NEAR_S = 0.5
AGREE_ON = 0.65
AGREE_OFF = 0.35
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


_NAME = re.compile(r'槽(\d+)_(48秒|68秒|89秒)_(\d+(?:\.\d+)?)秒\.jpg')


def video_of(tag: str) -> Path:
    prefix = {'48秒': '705', '68秒': 'd765', '89秒': '7713'}[tag]
    matches = sorted(VIDEOS.glob(f'{prefix}*.mp4'))
    if not matches:
        raise FileNotFoundError(f'找不到 {tag} 的录像')
    return matches[0]


def confirmed() -> list[dict]:
    """读你放进三个文件夹里的文件名。待定不参加训练。"""

    seeds = []
    for label, folder in ((EMPTY, '空'), (PRESENT, '有片')):
        for path in sorted((REVIEW / folder).glob('*.jpg')):
            match = _NAME.fullmatch(path.name)
            if match is None:
                raise ValueError(f'认不出文件名：{path.name}')
            slot, tag, stamp = match.groups()
            seeds.append({'slot': int(slot) - 1, 'tag': tag, 'time': float(stamp), 'label': label})
    if not seeds:
        raise FileNotFoundError(f'{REVIEW} 里没有确认过的图片')
    return seeds


def _nearest(seeds: list[dict], moment: float) -> tuple[dict, float]:
    chosen = min(seeds, key=lambda seed: abs(seed['time'] - moment))
    return chosen, abs(chosen['time'] - moment)


def validation_seeds(seeds: list[dict]) -> set[int]:
    """同一槽、同一类够多时才留出验收，避免某个槽的有片一张都没学到。"""

    rng = np.random.default_rng(0)
    grouped: dict[tuple[int, int], list[int]] = {}
    for index, seed in enumerate(seeds):
        grouped.setdefault((seed['label'], seed['slot']), []).append(index)
    held: set[int] = set()
    for indexes in grouped.values():
        if len(indexes) < 3:
            continue
        count = max(1, len(indexes) // 4)
        held.update(int(item) for item in rng.choice(indexes, size=count, replace=False))
    return held


def collect(
    seeds: list[dict], *, layout: SlotLayout, context_scale: float = 2.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """按确认点把附近帧切成扩边上下文图。返回上下文图 ``uint8``、标签、是否验收、槽号。"""

    held = validation_seeds(seeds)
    for index, seed in enumerate(seeds):
        seed['val'] = index in held
    contexts: list[np.ndarray] = []
    labels: list[int] = []
    val_flags: list[bool] = []
    slots: list[int] = []
    grouped: dict[tuple[str, int], list[dict]] = {}
    for seed in seeds:
        grouped.setdefault((seed['tag'], seed['slot']), []).append(seed)
    predictor = SlotPredictor(slots=layout.normalized())

    for tag in ('48秒', '68秒', '89秒'):
        capture = cv2.VideoCapture(str(video_of(tag)))
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        index = 0
        added = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % 2 == 0:
                moment = index / fps
                frame_contexts = crop_slot_contexts(frame, layout, context_scale=context_scale)
                probs = predictor(frame)
                for slot in range(8):
                    group = grouped.get((tag, slot))
                    if not group:
                        continue
                    seed, distance = _nearest(group, moment)
                    if distance > RADIUS_S:
                        continue
                    others = [item for item in group if item['label'] != seed['label']]
                    if others and min(abs(item['time'] - moment) for item in others) <= distance:
                        continue
                    if others and min(abs(item['time'] - seed['time']) for item in others) < NEAR_S and distance > 0.08:
                        continue
                    present_p = float(probs[slot, CLASS_PRESENT])
                    if distance > 0.12 and not _agrees(seed['label'], present_p):
                        continue
                    contexts.append(frame_contexts[slot])
                    labels.append(seed['label'])
                    val_flags.append(bool(seed['val']))
                    slots.append(slot)
                    added += 1
            index += 1
        capture.release()
        print(f'{tag} 补了 {added} 张')

    return (
        np.stack(contexts).astype(np.uint8),
        np.array(labels, np.int64),
        np.array(val_flags),
        np.array(slots, np.int64),
    )


def _agrees(label: int, present_p: float) -> bool:
    if label == PRESENT:
        return present_p >= AGREE_ON
    return present_p <= AGREE_OFF


def balance(images: np.ndarray, labels: np.ndarray, slots: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
    """两类数量拉齐，并且尽量每个槽口都有份。"""

    rng = np.random.default_rng(0)
    chosen: list[int] = []
    for kind in range(CLASS_COUNT):
        index = np.flatnonzero(labels == kind)
        if len(index) == 0:
            continue
        by_slot: dict[int, list[int]] = {}
        for item in index.tolist():
            by_slot.setdefault(int(slots[item]), []).append(item)
        share = max(1, target // len(by_slot))
        picked: list[int] = []
        for ids in by_slot.values():
            picked.extend(rng.choice(ids, size=share, replace=len(ids) < share).tolist())
        if len(picked) < target:
            picked.extend(rng.choice(index, size=target - len(picked), replace=True).tolist())
        chosen.extend(picked[:target])
    picked_index = np.array(chosen, dtype=int)
    return images[picked_index], labels[picked_index]


def _bgr_to_tensor(crop: np.ndarray) -> np.ndarray:
    rgb = crop[..., ::-1].astype(np.float32) / 255.0
    return np.transpose(rgb, (2, 0, 1))


class Crops(Dataset):
    """基于扩边上下文图的多 ROI 尺寸数据集：训练时动态采样真实不同宽/高/长宽比与微小平移。"""

    def __init__(
        self,
        contexts: np.ndarray,
        labels: np.ndarray,
        augment: bool,
        *,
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
                scale_w, scale_h = 1.0, 1.0
            else:
                low, high = self.scale_range
                scale_w = random.uniform(low, high)
                scale_h = random.uniform(low, high)
            crop = sample_roi_from_context(
                context,
                context_scale=self.context_scale,
                scale_w=scale_w,
                scale_h=scale_h,
                shift_x=random.uniform(-0.10, 0.10),
                shift_y=random.uniform(-0.10, 0.10),
            )
            image = _bgr_to_tensor(crop)
            image = image * random.uniform(0.75, 1.25) + random.uniform(-0.08, 0.08)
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
        self.fc = nn.Linear(64 * 4 * 3, CLASS_COUNT)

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


def recalls(guessed: np.ndarray, truth: np.ndarray) -> list[float]:
    scores = []
    for kind in range(CLASS_COUNT):
        chosen = truth == kind
        scores.append(float((guessed[chosen] == kind).mean()) if chosen.any() else 0.0)
    return scores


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
    return recalls(guessed, val_labels)


def main() -> None:
    parser = argparse.ArgumentParser(description='用确认过的样张训练多 ROI 尺寸自适应的槽口模型')
    parser.add_argument(
        '--roi-sizes',
        type=str,
        default=None,
        help='显式指定多组 ROI 宽x高（逗号分隔，如 28x40,36x52,48x68）',
    )
    parser.add_argument(
        '--roi-scale',
        type=str,
        default=None,
        help='宽/高独立随机缩放倍率范围（默认 0.7:1.45），未传 --roi-sizes 时生效',
    )
    args = parser.parse_args()

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    layout = load_layout()
    size_ratios, scale_range, context_scale = resolve_roi_plan(
        layout, roi_sizes=args.roi_sizes, roi_scale=args.roi_scale
    )

    seeds = confirmed()
    counts = [sum(seed['label'] == kind for seed in seeds) for kind in range(CLASS_COUNT)]
    print('确认', dict(zip(NAMES, counts, strict=True)))
    contexts, labels, hold, slots = collect(seeds, layout=layout, context_scale=context_scale)
    print('切图', len(labels), dict(zip(NAMES, np.bincount(labels, minlength=CLASS_COUNT).tolist(), strict=True)))

    train_labels_all = labels[~hold]
    class_size = np.bincount(train_labels_all, minlength=CLASS_COUNT)
    target = int(min(1500, class_size.min() if class_size.min() else 0))
    train_contexts, train_labels = balance(contexts[~hold], train_labels_all, slots[~hold], target)
    val_contexts, val_labels = contexts[hold], labels[hold]
    print(f'训练 {len(train_labels)}，验收 {len(val_labels)}')

    if size_ratios:
        sizes_text = ', '.join(f'{round(rw * layout.box_w)}×{round(rh * layout.box_h)}' for rw, rh in size_ratios)
        print(f'多 ROI 训练模式：指定尺寸 [{sizes_text}]（±10% 微调）')
        eval_ratios = list(size_ratios)
    else:
        low, high = scale_range
        print(f'多 ROI 训练模式：基准 {layout.box_w}×{layout.box_h}，宽/高独立随机缩放 {low:.2f}×–{high:.2f}×')
        eval_ratios = [(low, low), (1.0, 1.0), (high, high), (min(high, 1.25), max(low, 0.85))]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('设备', device)
    model = SlotNet().to(device)
    class_counts = np.bincount(train_labels, minlength=CLASS_COUNT).astype(np.float32)
    weights = torch.tensor(class_counts.sum() / np.maximum(class_counts, 1), device=device)
    criterion = nn.CrossEntropyLoss(weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_loader = DataLoader(
        Crops(
            train_contexts,
            train_labels,
            True,
            context_scale=context_scale,
            size_ratios=size_ratios,
            scale_range=scale_range,
        ),
        batch_size=64,
        shuffle=True,
    )
    val_loader = DataLoader(
        Crops(val_contexts, val_labels, False, context_scale=context_scale, eval_ratio=(1.0, 1.0)),
        batch_size=128,
    )

    best_score = -1.0
    best_state = None
    for epoch in range(1, 25):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        model.eval()
        base_score = _eval_at_ratio(
            model, val_contexts, val_labels, context_scale=context_scale, ratio=(1.0, 1.0), device=device
        )
        all_weakest = [
            min(_eval_at_ratio(model, val_contexts, val_labels, context_scale=context_scale, ratio=r, device=device))
            for r in eval_ratios
        ]
        score = 0.5 * min(base_score) + 0.5 * (sum(all_weakest) / len(all_weakest))
        print(
            f'第 {epoch:02d} 轮  训练 {train_acc:.3f}  验收 {val_acc:.3f}  '
            f'空 {base_score[0]:.3f}  有片 {base_score[1]:.3f}  '
            f'多尺寸均最差 {sum(all_weakest) / len(all_weakest):.3f}  '
            f'损失 {train_loss:.3f}/{val_loss:.3f}'
        )
        if score > best_score:
            best_score = score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    print('多 ROI 尺寸验收召回：')
    for rw, rh in eval_ratios:
        rec = _eval_at_ratio(
            model, val_contexts, val_labels, context_scale=context_scale, ratio=(rw, rh), device=device
        )
        w_px, h_px = round(rw * layout.box_w), round(rh * layout.box_h)
        print(f'  ROI {w_px:3d}×{h_px:<3d} ({rw:.2f}×, {rh:.2f}×) → 空 {rec[0]:.3f}  有片 {rec[1]:.3f}')
    MODEL.parent.mkdir(parents=True, exist_ok=True)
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


if __name__ == '__main__':
    main()

"""抽出一批槽口图，用按键分成空、有片。

在 onnx-gpu 环境里运行：

    python scripts/review_wafer.py

1 空，2 有片，右方向键先跳过，退格键撤销。
分好的图会进 data/wafer_review 里对应的文件夹，训练脚本直接读那里。

复查已经拿去训练的图：

    python scripts/review_wafer.py 有片
    python scripts/review_wafer.py 空

按槽口、录像、时间排。1 和 2 会改文件夹，和当前标签一样就只是确认并下一张。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent, QPixmap
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel, QMainWindow, QPushButton, QVBoxLayout, QWidget

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from livesop.core.wafer_slots import SlotLayout, load_layout  # noqa: E402

REVIEW = ROOT / 'data' / 'wafer_review'
VIDEOS = ROOT / 'data' / 'videos'
QUEUE = REVIEW / '待看'
FOLDERS = ('空', '有片')
_NAME = re.compile(r'槽(\d+)_(48秒|68秒|89秒)_(\d+(?:\.\d+)?)秒\.jpg')
LAYOUT = load_layout()


def video_of(tag: str) -> Path:
    prefix = {'48秒': '705', '68秒': 'd765', '89秒': '7713'}[tag]
    matches = sorted(VIDEOS.glob(f'{prefix}*.mp4'))
    if not matches:
        raise FileNotFoundError(f'找不到 {tag} 的录像')
    return matches[0]


def tag_of(name: str) -> str:
    if name.startswith('705'):
        return '48秒'
    if name.startswith('d765'):
        return '68秒'
    return '89秒'


def taken() -> set[tuple[str, int, int]]:
    """已经分过类的时刻，精确到 0.2 秒，避免同一张再抽出来。"""

    seen: set[tuple[str, int, int]] = set()
    for folder in (*FOLDERS, '待定', '待看'):
        directory = REVIEW / folder
        if not directory.is_dir():
            continue
        for path in directory.glob('*.jpg'):
            match = _NAME.fullmatch(path.name)
            if match is None:
                continue
            slot, tag, stamp = match.groups()
            seen.add((tag, int(slot) - 1, int(round(float(stamp) * 5))))
    return seen


def _busy(seen: set[tuple[str, int, int]], tag: str, slot: int, moment: float) -> bool:
    tick = int(round(moment * 5))
    return any((tag, slot, tick + offset) in seen for offset in range(-4, 5))


def export_queue() -> int:
    """每个槽口再抽暗、亮、棒子附近三类画面，写到待看。"""

    font = ImageFont.truetype(r'C:\Windows\Fonts\msyh.ttc', 28)
    QUEUE.mkdir(parents=True, exist_ok=True)
    for folder in (*FOLDERS, '待定'):
        (REVIEW / folder).mkdir(parents=True, exist_ok=True)
    seen = taken()
    pools: dict[tuple[int, str], list[tuple[float, float, np.ndarray]]] = {}
    for path in sorted(VIDEOS.glob('*.mp4')):
        tag = tag_of(path.name)
        capture = cv2.VideoCapture(str(path))
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % 5 == 0:
                moment = index / fps
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                for slot, (center_x, center_y) in enumerate(LAYOUT.anchors):
                    if _busy(seen, tag, slot, moment):
                        continue
                    top = int(round(center_y - LAYOUT.box_h / 2.0))
                    bottom = gray[top + 20 : top + 34, center_x - 5 : center_x + 6]
                    below = hsv[top + 44 : top + 86, center_x - 36 : center_x + 37]
                    if bottom.size == 0 or below.size == 0:
                        continue
                    bright = float(bottom.mean())
                    rod = float(((below[:, :, 1] < 40) & (below[:, :, 2] >= 200)).mean())
                    crop = frame[max(0, center_y - 42) : center_y + 52, max(0, center_x - 40) : center_x + 40].copy()
                    kind = '棒' if rod >= 0.12 else '亮' if bright >= 90 else '暗'
                    pools.setdefault((slot, kind), []).append((moment, bright, crop, tag, center_x, center_y))
            index += 1
        capture.release()

    written = 0
    for slot in range(8):
        for kind in ('暗', '亮', '棒'):
            items = pools.get((slot, kind), [])
            items.sort(key=lambda item: (item[3], item[0]))
            chosen: list[tuple] = []
            if items:
                step = max(1, len(items) // 6)
                for item in items[::step]:
                    if all(abs(item[0] - previous[0]) > 1.5 or item[3] != previous[3] for previous in chosen):
                        chosen.append(item)
                    if len(chosen) >= 6:
                        break
            for moment, _bright, crop, tag, center_x, top in chosen:
                image = _paint(crop, font, slot, tag, moment, center_x, top)
                name = f'槽{slot + 1}_{tag}_{moment:06.1f}秒.jpg'
                image.save(QUEUE / name, quality=90)
                written += 1
    return written


def _paint(
    crop: np.ndarray,
    font: ImageFont.FreeTypeFont,
    slot: int,
    tag: str,
    moment: float,
    center_x: int,
    top: int,
    layout: SlotLayout = LAYOUT,
) -> Image.Image:
    scale = 4
    view = cv2.resize(crop, (crop.shape[1] * scale, crop.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
    origin_x = max(0, center_x - 40)
    origin_y = max(0, top - 42)
    rect_l, rect_t, rect_r, rect_b = layout.box_rect(center_x, top)
    left = int((rect_l - origin_x) * scale)
    right = int((rect_r - origin_x) * scale)
    box_top = int((rect_t - origin_y) * scale)
    box_bottom = int((rect_b - origin_y) * scale)
    cv2.rectangle(view, (left, box_top), (right, box_bottom), (0, 0, 255), 2)
    rgb = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 40), fill=(0, 0, 0))
    draw.text((8, 6), f'槽{slot + 1}  {tag}  {moment:.1f}秒', font=font, fill=(255, 220, 0))
    return image


def labeled_queue(folder: str) -> list[Path]:
    """某一类训练图，按槽口、录像、时间排。"""

    def sort_key(path: Path) -> tuple[int, int, float]:
        match = _NAME.fullmatch(path.name)
        if match is None:
            return (99, 9, 0.0)
        slot, tag, stamp = match.groups()
        video_order = {'48秒': 0, '68秒': 1, '89秒': 2}[tag]
        return (int(slot), video_order, float(stamp))

    return sorted((REVIEW / folder).glob('*.jpg'), key=sort_key)


def training_queue() -> list[Path]:
    """已经参与训练的空、有片，按槽口排，同一槽先看有片。"""

    paths = [path for folder in FOLDERS for path in (REVIEW / folder).glob('*.jpg')]

    def sort_key(path: Path) -> tuple[int, int, int, float]:
        match = _NAME.fullmatch(path.name)
        if match is None:
            return (99, 9, 9, 0.0)
        slot, tag, stamp = match.groups()
        label_order = 0 if path.parent.name == '有片' else 1
        video_order = {'48秒': 0, '68秒': 1, '89秒': 2}[tag]
        return (int(slot), label_order, video_order, float(stamp))

    return sorted(paths, key=sort_key)


class ReviewWindow(QMainWindow):
    def __init__(self, queue: list[Path] | None = None, recheck: bool = False) -> None:
        super().__init__()
        self.recheck = recheck
        self.setWindowTitle('复核训练数据' if recheck else '槽口复核')
        self.queue = sorted(QUEUE.glob('*.jpg')) if queue is None else queue
        self.index = 0
        self.undo: list[tuple[Path, Path, int]] = []
        self.picture = QLabel()
        self.picture.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status = QLabel()
        buttons = QHBoxLayout()
        for key, folder in (('1', '空'), ('2', '有片')):
            button = QPushButton(f'{key}  {folder}')
            button.clicked.connect(lambda _checked=False, name=folder: self._file(name))
            buttons.addWidget(button)
        if recheck:
            previous = QPushButton('←  上一张')
            previous.clicked.connect(self._previous)
            buttons.addWidget(previous)
        skip = QPushButton('→  下一张' if recheck else '→  跳过')
        skip.clicked.connect(self._skip)
        back = QPushButton('退格  撤销')
        back.clicked.connect(self._undo)
        buttons.addWidget(skip)
        buttons.addWidget(back)
        layout = QVBoxLayout()
        layout.addWidget(self.picture, stretch=1)
        layout.addLayout(buttons)
        layout.addWidget(self.status)
        body = QWidget()
        body.setLayout(layout)
        self.setCentralWidget(body)
        self.resize(860, 720)
        self._show()

    def _show(self) -> None:
        counts = [len(list((REVIEW / folder).glob('*.jpg'))) for folder in FOLDERS]
        summary = '  '.join(f'{name} {count}' for name, count in zip(FOLDERS, counts, strict=True))
        if self.index >= len(self.queue):
            self.picture.clear()
            self.status.setText(f'这一批看完了。{summary}')
            return
        path = self.queue[self.index]
        pixmap = QPixmap(str(path))
        self.picture.setPixmap(pixmap.scaledToWidth(780, Qt.TransformationMode.FastTransformation))
        current = f'当前标成 {path.parent.name}    ' if self.recheck else ''
        self.status.setText(f'{current}{self.index + 1} / {len(self.queue)}    {summary}    1 空  2 有片')

    def _file(self, folder: str) -> None:
        if self.index >= len(self.queue):
            return
        source = self.queue[self.index]
        if self.recheck and source.parent.name == folder:
            self.index += 1
            self._show()
            return
        target = REVIEW / folder / source.name
        source.replace(target)
        self.undo.append((target, source, self.index))
        if self.recheck:
            self.queue[self.index] = target
            self.index += 1
        else:
            del self.queue[self.index]
        self._show()

    def _previous(self) -> None:
        if self.index > 0:
            self.index -= 1
            self._show()

    def _skip(self) -> None:
        if self.index < len(self.queue):
            self.index += 1
            self._show()

    def _undo(self) -> None:
        if not self.undo:
            return
        target, source, index = self.undo.pop()
        if target.is_file():
            target.replace(source)
        if self.recheck:
            self.queue[index] = source
            self.index = index
        else:
            self.queue.insert(self.index, source)
        self._show()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        key = event.key()
        if key == Qt.Key.Key_1:
            self._file('空')
        elif key == Qt.Key.Key_2:
            self._file('有片')
        elif key == Qt.Key.Key_Right:
            self._skip()
        elif key == Qt.Key.Key_Left and self.recheck:
            self._previous()
        elif key == Qt.Key.Key_Backspace:
            self._undo()
        else:
            super().keyPressEvent(event)


def main() -> None:
    argument = sys.argv[1] if len(sys.argv) > 1 else ''
    recheck = argument in (*FOLDERS, 'recheck')
    if argument in FOLDERS:
        queue = labeled_queue(argument)
        print(f'复查{argument} {len(queue)} 张，目录 {REVIEW / argument}')
        window_queue: list[Path] | None = queue
    elif argument == 'recheck':
        queue = training_queue()
        print(f'复查训练图 {len(queue)} 张，来自 {REVIEW / "空"} 和 {REVIEW / "有片"}')
        window_queue = queue
    else:
        pending = list(QUEUE.glob('*.jpg')) if QUEUE.is_dir() else []
        if pending:
            print(f'待看还有 {len(pending)} 张，目录 {QUEUE}')
        else:
            added = export_queue()
            print(f'待看新增 {added} 张，目录 {QUEUE}')
        window_queue = None
    from livesop.ui.qt_plugins import use_pyside_qt_plugins

    use_pyside_qt_plugins()
    app = QApplication(sys.argv)
    window = ReviewWindow(window_queue, recheck=recheck)
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()

"""显示图准备线程：把每路最新一帧缩到画布的实际像素大小、转成 ``QImage``，界面线程只拿现成的小图。

``QImage`` 可以在任意线程建（``QPixmap`` 不行），所以缩放与颜色转换都在这里做；界面线程按显示帧率来取最新一张，
这里也只留最新一张（``LatestSlot``），界面卡顿时不会攒图。
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

import cv2
from PySide6.QtGui import QImage

from livesop.core.host import LiveHost
from livesop.core.latest import LatestSlot

logger = logging.getLogger('livesop.ui.display')


@dataclass(frozen=True, slots=True)
class DisplayImage:
    frame_seq: int
    image: QImage
    #: 源图的宽高（叠层按它的比例换算）。
    source_size: tuple[int, int]


class DisplayPrep:
    def __init__(self, host: LiveHost, *, max_fps: float = 30.0) -> None:
        self._host = host
        self._interval = 1.0 / max(1.0, max_fps)
        self._lock = threading.Lock()
        self._targets: dict[str, tuple[int, int]] = {}
        self._last_seq: dict[str, int] = {}
        self.images: dict[str, LatestSlot[DisplayImage]] = {name: LatestSlot() for name in host.channels}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name='live-display', daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop.set()
        self._thread.join(timeout_s)

    def set_targets(self, targets: dict[str, tuple[int, int]]) -> None:
        """当前可见的画布：``通道 → (宽, 高)``（物理像素）。不在里面的通道不准备显示图。"""

        with self._lock:
            changed = {name for name, size in targets.items() if self._targets.get(name) != size}
            self._targets = dict(targets)
            for name in changed:  # 尺寸变了：同一帧也要按新尺寸重做
                self._last_seq[name] = 0

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            with self._lock:
                targets = dict(self._targets)
            for name, (width, height) in targets.items():
                try:
                    self._prepare(name, width, height)
                except Exception:  # noqa: BLE001
                    logger.exception('准备通道 %s 的显示图出错', name)

    def _prepare(self, name: str, width: int, height: int) -> None:
        if width < 8 or height < 8:
            return
        latest = self._host.frame(name)
        if latest is None:
            return
        seq, packet = latest
        if seq <= self._last_seq.get(name, 0):
            return
        self._last_seq[name] = seq
        image = packet.image
        source_h, source_w = image.shape[:2]
        scale = min(width / source_w, height / source_h, 1.0)
        size = (max(1, round(source_w * scale)), max(1, round(source_h * scale)))
        if scale < 1.0:
            interp = cv2.INTER_AREA if scale < 0.5 else cv2.INTER_LINEAR
            small = cv2.resize(image, size, interpolation=interp)
        else:
            small = image
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        qimage = QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1], QImage.Format.Format_RGB888).copy()
        self.images[name].put(DisplayImage(packet.seq, qimage, (source_w, source_h)))


__all__ = ['DisplayImage', 'DisplayPrep']

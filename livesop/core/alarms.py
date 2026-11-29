"""告警簿：有上限的告警列表、确认异常 / 标记误报、抓拍落盘、处理留痕。

* 内存里最多留 ``max_entries`` 条（超出丢最旧的），每条只带元数据和一张缩略图；
* 同一通道、同一类、同一标题的告警 ``throttle_s`` 秒内只记一次（持续 NG 不会刷满列表）；
* 抓拍（带叠层的结果图）交给一个落盘线程写 JPEG，队列有上限，满了就跳过这一张并记警告，不阻塞推理；
* 新告警与每次处理都往 ``alarms.jsonl`` 追加一行（谁、何时、结论），重启后可以追溯。
"""

from __future__ import annotations

import itertools
import json
import logging
import queue
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .engine import AlarmEvent
from .overlay import Overlay, paint_overlays

logger = logging.getLogger('livesop.alarms')

STATUS_TEXT = {'new': '待确认', 'ack': '已确认', 'false_positive': '误报'}
STATUS_TONE = {'new': 'ng', 'ack': 'ok', 'false_positive': 'neutral'}
THUMBNAIL_SIDE = 240


@dataclass(frozen=True, slots=True)
class AlarmEntry:
    id: int
    channel: str
    kind: str
    title: str
    detail: str
    tone: str
    wall_time: datetime
    status: str = 'new'
    handled_at: datetime | None = None
    #: RGB 缩略图（长边 ≤ ``THUMBNAIL_SIDE``）；没有抓拍为 ``None``。
    thumbnail: np.ndarray | None = None
    snapshot_path: str | None = None

    @property
    def status_text(self) -> str:
        return STATUS_TEXT[self.status]

    @property
    def status_tone(self) -> str:
        return STATUS_TONE[self.status]


def _thumbnail(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    scale = THUMBNAIL_SIDE / max(height, width)
    small = cv2.resize(
        image, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA
    )
    return np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))


class AlarmBook:
    def __init__(
        self,
        directory: Path | None,
        *,
        max_entries: int = 200,
        throttle_s: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
        on_change: Callable[[], None] | None = None,
    ) -> None:
        self.directory = Path(directory) if directory is not None else None
        self.max_entries = max_entries
        self.throttle_s = throttle_s
        self._clock = clock
        self._on_change = on_change
        self._lock = threading.Lock()
        self._entries: OrderedDict[int, AlarmEntry] = OrderedDict()
        self._ids = itertools.count(1)
        self._last_seen: dict[tuple[str, str, str], float] = {}
        self._version = 0
        self._writes: queue.Queue = queue.Queue(maxsize=8)
        self._writer: threading.Thread | None = None
        self._stop = threading.Event()
        if self.directory is not None:
            self._writer = threading.Thread(target=self._write_loop, name='live-alarm-writer', daemon=True)
            self._writer.start()

    # ------------------------------------------------------------------ 查询

    @property
    def version(self) -> int:
        """每次增删改加一：界面据此判断要不要重画列表。"""

        with self._lock:
            return self._version

    def entries(self) -> list[AlarmEntry]:
        """最新在前。"""

        with self._lock:
            return list(reversed(self._entries.values()))

    def get(self, alarm_id: int) -> AlarmEntry | None:
        with self._lock:
            return self._entries.get(alarm_id)

    def counts(self) -> dict[str, int]:
        with self._lock:
            result = {'new': 0, 'ack': 0, 'false_positive': 0}
            for entry in self._entries.values():
                result[entry.status] += 1
            return result

    # ------------------------------------------------------------------ 记录与处理

    def add(
        self, channel: str, event: AlarmEvent, image: np.ndarray | None = None, overlays: tuple[Overlay, ...] = ()
    ) -> AlarmEntry | None:
        """记一条告警；被限流时返回 ``None``。``image`` 是 BGR 原图，抓拍时把 ``overlays`` 画进去。"""

        key = (channel, event.kind, event.title)
        now = self._clock()
        with self._lock:
            last = self._last_seen.get(key)
            if last is not None and now - last < self.throttle_s:
                return None
            self._last_seen[key] = now
        wall = datetime.now().astimezone()
        annotated = paint_overlays(image, overlays) if image is not None and event.snapshot else None
        entry = AlarmEntry(
            next(self._ids),
            channel,
            event.kind,
            event.title,
            event.detail,
            event.tone,
            wall,
            thumbnail=_thumbnail(annotated) if annotated is not None else None,
        )
        if annotated is not None and self.directory is not None:
            path = (
                self.directory
                / 'snapshots'
                / f'{wall:%Y%m%d}'
                / f'{wall:%H%M%S}_{entry.id:05d}_{channel}_{event.kind}.jpg'
            )
            entry = replace(entry, snapshot_path=str(path))
            try:
                self._writes.put_nowait(('image', path, annotated))
            except queue.Full:
                logger.warning('抓拍落盘排不上队（磁盘太慢？），跳过告警 %d 的抓拍', entry.id)
                entry = replace(entry, snapshot_path=None)
        with self._lock:
            self._entries[entry.id] = entry
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
            self._version += 1
        self._journal('raised', entry)
        logger.info('告警 %d [%s] %s %s', entry.id, channel, entry.title, entry.detail)
        self._changed()
        return entry

    def acknowledge(self, alarm_id: int, operator: str = '') -> AlarmEntry | None:
        return self._handle(alarm_id, 'ack', operator)

    def mark_false_positive(self, alarm_id: int, operator: str = '') -> AlarmEntry | None:
        return self._handle(alarm_id, 'false_positive', operator)

    def _handle(self, alarm_id: int, status: str, operator: str) -> AlarmEntry | None:
        with self._lock:
            entry = self._entries.get(alarm_id)
            if entry is None or entry.status == status:
                return entry
            entry = replace(entry, status=status, handled_at=datetime.now().astimezone())
            self._entries[alarm_id] = entry
            self._version += 1
        self._journal('handled', entry, operator=operator)
        self._changed()
        return entry

    def close(self, timeout_s: float = 3.0) -> None:
        """把排队中的抓拍写完再停（最多等 ``timeout_s``）。"""

        self._stop.set()
        if self._writer is not None:
            self._writer.join(timeout_s)

    # ------------------------------------------------------------------ 内部

    def _changed(self) -> None:
        if self._on_change is not None:
            try:
                self._on_change()
            except Exception:  # noqa: BLE001
                logger.exception('告警变化通知出错')

    def _journal(self, action: str, entry: AlarmEntry, operator: str = '') -> None:
        if self.directory is None:
            return
        record = {
            'action': action,
            'id': entry.id,
            'channel': entry.channel,
            'kind': entry.kind,
            'title': entry.title,
            'detail': entry.detail,
            'time': entry.wall_time.isoformat(timespec='milliseconds'),
            'status': entry.status,
            'snapshot': entry.snapshot_path,
        }
        if action == 'handled':
            record['handled_at'] = entry.handled_at.isoformat(timespec='milliseconds') if entry.handled_at else None
            record['operator'] = operator
        try:
            self._writes.put_nowait(('journal', self.directory / 'alarms.jsonl', record))
        except queue.Full:
            logger.warning('告警记录排不上队，直接写：%s', record)
            self._write_journal(self.directory / 'alarms.jsonl', record)

    @staticmethod
    def _write_journal(path: Path, record: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a', encoding='utf-8') as file:
            file.write(json.dumps(record, ensure_ascii=False) + '\n')

    def _write_loop(self) -> None:
        while True:
            try:
                kind, path, payload = self._writes.get(timeout=0.2)
            except queue.Empty:
                if self._stop.is_set():
                    return
                continue
            try:
                if kind == 'image':
                    path.parent.mkdir(parents=True, exist_ok=True)
                    ok, encoded = cv2.imencode('.jpg', payload, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    if not ok:
                        raise OSError('JPEG 编码失败')
                    path.write_bytes(encoded.tobytes())
                else:
                    self._write_journal(path, payload)
            except Exception:  # noqa: BLE001 —— 磁盘满等问题只记日志，不拖垮程序
                logger.exception('写入 %s 失败', path)


__all__ = ['AlarmBook', 'AlarmEntry', 'STATUS_TEXT', 'STATUS_TONE']

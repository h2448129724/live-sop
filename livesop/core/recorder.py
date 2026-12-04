"""双路异步录像：原始视频（raw）与预测后视频（predicted）各自独立开关、独立落盘，不阻塞拉流与推理。

设计要点：
* 两个开关都关闭时不创建任何后台线程、不做图像拷贝，零开销；
* 开启任一路后，在独立后台线程用有界队列（上限 64 帧）写盘；磁盘慢时跳过新帧并累计丢帧，绝不拖垮推理与显示；
* 原始视频直接写相机原始 BGR 帧；预测后视频在后台线程绘制叠层、时间戳、PASS/NG 与槽口灯条后再写盘；
* 自动按日期建子目录（``<目录>/<YYYYMMDD>/<通道>_<raw|pred>_<YYYYMMDD_HHMMSS>.mp4``）；
* 分辨率变化、切换视频源、或达到分段时长（默认 30 分钟）时自动平滑切新文件；
* 关闭开关或退出程序时刷完当前缓冲并安全 ``release()``，保证 MP4 文件完整可播。
"""

from __future__ import annotations

import logging
import queue
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .engine import EngineResult
from .overlay import Overlay, paint_predicted_frame
from .sources import FramePacket

logger = logging.getLogger('livesop.recorder')

#: 编码器回退顺序：(fourcc, 文件后缀)
CODEC_CANDIDATES: tuple[tuple[str, str], ...] = (
    ('mp4v', '.mp4'),
    ('avc1', '.mp4'),
    ('MJPG', '.avi'),
)

QUEUE_MAXSIZE = 64
DEFAULT_FPS = 25.0
ERROR_LOG_INTERVAL_S = 10.0


def _safe_name(text: str) -> str:
    cleaned = re.sub(r'[^0-9A-Za-z._-]+', '_', text.strip())
    return cleaned.strip('_') or 'channel'


@dataclass(frozen=True, slots=True)
class RecordingSettings:
    """录像设置（可热更新）。"""

    directory: Path
    record_raw: bool = False
    record_predicted: bool = False
    #: 录制帧率；``0`` 表示自动跟随当前视频流帧率（拿不到时回退 25 FPS）。
    fps: float = 0.0
    #: 自动分段时长（分钟）；``0`` 表示不分段。
    segment_minutes: float = 30.0

    def __post_init__(self) -> None:
        object.__setattr__(self, 'directory', Path(self.directory))
        object.__setattr__(self, 'record_raw', bool(self.record_raw))
        object.__setattr__(self, 'record_predicted', bool(self.record_predicted))
        fps = float(self.fps)
        object.__setattr__(self, 'fps', 0.0 if fps <= 0 else min(120.0, max(1.0, fps)))
        seg = float(self.segment_minutes)
        object.__setattr__(self, 'segment_minutes', 0.0 if seg <= 0 else max(0.5, seg))


@dataclass(frozen=True, slots=True)
class TrackStatus:
    enabled: bool
    active: bool
    frames: int
    dropped: int
    current_path: str
    segments: int
    error: str


@dataclass(frozen=True, slots=True)
class RecordingStatus:
    directory: str
    fps: float
    segment_minutes: float
    raw: TrackStatus
    predicted: TrackStatus

    @property
    def any_enabled(self) -> bool:
        return self.raw.enabled or self.predicted.enabled

    @property
    def any_active(self) -> bool:
        return self.raw.active or self.predicted.active


@dataclass(frozen=True, slots=True)
class _WriteItem:
    image: np.ndarray
    wall_time: datetime
    captured_at: float
    source: str
    fps_hint: float
    overlays: tuple[Overlay, ...] = ()
    status_text: str = ''
    indicators: tuple[tuple[str, str, str], ...] = ()


class _TrackWriter:
    """单路视频（raw 或 pred）的异步写盘器。"""

    def __init__(
        self,
        channel: str,
        kind: str,
        *,
        annotate: bool,
        clock: Callable[[], float] = time.monotonic,
        on_change: Callable[[], None] | None = None,
    ) -> None:
        self._channel = _safe_name(channel)
        self._kind = kind
        self._annotate = annotate
        self._clock = clock
        self._on_change = on_change
        self._lock = threading.Lock()
        self._enabled = False
        self._directory = Path('data/recordings')
        self._fps = 0.0
        self._segment_s = 1800.0
        self._queue: queue.Queue[_WriteItem | None] | None = None
        self._thread: threading.Thread | None = None
        self._writer: cv2.VideoWriter | None = None
        self._writer_size: tuple[int, int] | None = None
        self._writer_source: str = ''
        self._writer_started: float = 0.0
        self._writer_dir: Path | None = None
        self._current_path: str = ''
        self._frames = 0
        self._dropped = 0
        self._segments = 0
        self._error = ''
        self._last_error_log = 0.0
        self._rotate_requested = False

    @property
    def enabled(self) -> bool:
        return self._enabled

    def configure(
        self,
        *,
        enabled: bool,
        directory: Path,
        fps: float,
        segment_minutes: float,
    ) -> None:
        enabled = bool(enabled)
        directory = Path(directory)
        segment_s = float(segment_minutes) * 60.0 if segment_minutes > 0 else 0.0
        to_join: threading.Thread | None = None
        changed = False
        with self._lock:
            was_enabled = self._enabled
            dir_changed = directory != self._directory
            fps_changed = fps != self._fps
            self._directory = directory
            self._fps = fps
            self._segment_s = segment_s
            if enabled and not was_enabled:
                self._enabled = True
                self._error = ''
                self._queue = queue.Queue(maxsize=QUEUE_MAXSIZE)
                thread = threading.Thread(
                    target=self._run,
                    args=(self._queue,),
                    name=f'live-rec-{self._channel}-{self._kind}',
                    daemon=True,
                )
                self._thread = thread
                thread.start()
                changed = True
                logger.info(
                    '通道 %s：开启%s录像（目录 %s）', self._channel, '预测' if self._annotate else '原始', directory
                )
            elif not enabled and was_enabled:
                self._enabled = False
                q = self._queue
                self._queue = None
                to_join = self._thread
                self._thread = None
                if q is not None:
                    self._enqueue_stop(q)
                changed = True
                logger.info('通道 %s：停止%s录像', self._channel, '预测' if self._annotate else '原始')
            elif enabled and (dir_changed or fps_changed):
                self._rotate_requested = True
                changed = True
        if to_join is not None:
            to_join.join(timeout=3.0)
        if changed:
            self._notify()

    def submit(self, item: _WriteItem) -> None:
        if not self._enabled:
            return
        with self._lock:
            q = self._queue
        if q is None:
            return
        try:
            q.put_nowait(item)
        except queue.Full:
            with self._lock:
                self._dropped += 1
                dropped = self._dropped
            now = self._clock()
            if now - self._last_error_log > ERROR_LOG_INTERVAL_S:
                self._last_error_log = now
                logger.warning('通道 %s %s录像队列已满，跳过帧（累计丢 %d 帧）', self._channel, self._kind, dropped)

    def status(self) -> TrackStatus:
        with self._lock:
            return TrackStatus(
                enabled=self._enabled,
                active=self._writer is not None and self._enabled,
                frames=self._frames,
                dropped=self._dropped,
                current_path=self._current_path,
                segments=self._segments,
                error=self._error,
            )

    def close(self, timeout_s: float = 3.0) -> None:
        with self._lock:
            self._enabled = False
            q = self._queue
            self._queue = None
            thread = self._thread
            self._thread = None
        if q is not None:
            self._enqueue_stop(q)
        if thread is not None:
            thread.join(max(0.2, timeout_s))

    # ------------------------------------------------------------------ 内部

    @staticmethod
    def _enqueue_stop(q: queue.Queue[_WriteItem | None]) -> None:
        try:
            q.put_nowait(None)
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            try:
                q.put_nowait(None)
            except queue.Full:
                pass

    def _notify(self) -> None:
        if self._on_change is not None:
            try:
                self._on_change()
            except Exception:  # noqa: BLE001
                logger.exception('录像状态通知出错')

    def _open_writer(self, width: int, height: int, fps: float, wall: datetime, directory: Path) -> cv2.VideoWriter:
        day_dir = directory / f'{wall:%Y%m%d}'
        day_dir.mkdir(parents=True, exist_ok=True)
        stamp = f'{wall:%Y%m%d_%H%M%S}'
        last_error = ''
        for codec, ext in CODEC_CANDIDATES:
            candidate = day_dir / f'{self._channel}_{self._kind}_{stamp}{ext}'
            # 同秒重开时加后缀，避免覆盖刚写完的片段
            if candidate.exists():
                suffix = 1
                while (alt := day_dir / f'{self._channel}_{self._kind}_{stamp}_{suffix:02d}{ext}').exists():
                    suffix += 1
                candidate = alt
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(str(candidate), fourcc, fps, (width, height))
            if writer.isOpened():
                with self._lock:
                    self._writer = writer
                    self._writer_size = (width, height)
                    self._writer_started = self._clock()
                    self._writer_dir = directory
                    self._current_path = str(candidate)
                    self._segments += 1
                    self._error = ''
                logger.info(
                    '通道 %s：开始写入录像 %s（%d×%d @ %.1f FPS, %s）',
                    self._channel,
                    candidate,
                    width,
                    height,
                    fps,
                    codec,
                )
                self._notify()
                return writer
            writer.release()
            try:
                if candidate.exists() and candidate.stat().st_size == 0:
                    candidate.unlink()
            except OSError:
                pass
            last_error = f'编码器 {codec} 打开失败'
        raise OSError(f'无法创建录像文件（{last_error}）')

    def _close_writer(self) -> None:
        with self._lock:
            writer = self._writer
            path = self._current_path
            self._writer = None
            self._writer_size = None
            self._writer_source = ''
            self._current_path = ''
        if writer is not None:
            try:
                writer.release()
            except Exception:  # noqa: BLE001
                logger.exception('关闭录像文件 %s 失败', path)
            else:
                logger.info('通道 %s：已完成录像文件 %s', self._channel, path)
            self._notify()

    def _pick_fps(self, configured: float, hint: float) -> float:
        if configured > 0:
            return configured
        if 1.0 <= hint <= 120.0:
            return round(hint, 1)
        return DEFAULT_FPS

    def _run(self, q: queue.Queue[_WriteItem | None]) -> None:
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                try:
                    self._write_one(item)
                except Exception as error:  # noqa: BLE001
                    now = self._clock()
                    with self._lock:
                        self._error = str(error)
                    if now - self._last_error_log > ERROR_LOG_INTERVAL_S:
                        self._last_error_log = now
                        logger.exception('通道 %s：%s录像写入失败', self._channel, self._kind)
                        self._notify()
                    self._close_writer()
        finally:
            self._close_writer()

    def _write_one(self, item: _WriteItem) -> None:
        image = item.image
        if image is None or image.size == 0:
            return
        height, width = image.shape[:2]
        with self._lock:
            directory = self._directory
            configured_fps = self._fps
            segment_s = self._segment_s
            rotate = self._rotate_requested
            self._rotate_requested = False
            writer = self._writer
            writer_size = self._writer_size
            writer_source = self._writer_source
            writer_started = self._writer_started
            writer_dir = self._writer_dir

        need_rotate = (
            writer is None
            or rotate
            or writer_size != (width, height)
            or (writer_source and writer_source != item.source)
            or writer_dir != directory
            or (segment_s > 0 and self._clock() - writer_started >= segment_s)
        )
        if need_rotate:
            if writer is not None:
                self._close_writer()
            fps = self._pick_fps(configured_fps, item.fps_hint)
            writer = self._open_writer(width, height, fps, item.wall_time, directory)
            with self._lock:
                self._writer_source = item.source

        if self._annotate:
            stamp = f'{item.wall_time:%Y-%m-%d %H:%M:%S}.{item.wall_time.microsecond // 100000}'
            frame_to_write = paint_predicted_frame(
                image,
                item.overlays,
                stamp=stamp,
                status_text=item.status_text,
                indicators=item.indicators,
            )
        else:
            frame_to_write = image

        writer.write(frame_to_write)
        with self._lock:
            self._frames += 1


class ChannelRecorder:
    """一路通道的双路录像器：原始视频（raw）与预测后视频（predicted）各自独立控制。"""

    def __init__(
        self,
        channel: str,
        settings: RecordingSettings,
        *,
        clock: Callable[[], float] = time.monotonic,
        on_change: Callable[[], None] | None = None,
    ) -> None:
        self.channel = channel
        self._lock = threading.Lock()
        self._settings = settings
        self._raw = _TrackWriter(channel, 'raw', annotate=False, clock=clock, on_change=on_change)
        self._predicted = _TrackWriter(channel, 'pred', annotate=True, clock=clock, on_change=on_change)
        self.configure(settings)

    def settings(self) -> RecordingSettings:
        with self._lock:
            return self._settings

    def configure(self, settings: RecordingSettings) -> None:
        with self._lock:
            self._settings = settings
        self._raw.configure(
            enabled=settings.record_raw,
            directory=settings.directory,
            fps=settings.fps,
            segment_minutes=settings.segment_minutes,
        )
        self._predicted.configure(
            enabled=settings.record_predicted,
            directory=settings.directory,
            fps=settings.fps,
            segment_minutes=settings.segment_minutes,
        )

    def submit_raw(self, packet: FramePacket, *, fps_hint: float = 0.0) -> None:
        if not self._raw.enabled:
            return
        self._raw.submit(
            _WriteItem(
                image=packet.image,
                wall_time=packet.wall_time,
                captured_at=packet.captured_at,
                source=packet.source,
                fps_hint=fps_hint,
            )
        )

    def submit_predicted(self, packet: FramePacket, result: EngineResult, *, fps_hint: float = 0.0) -> None:
        if not self._predicted.enabled:
            return
        sop = result.sop
        status_text = f'PASS:{sop.passed} NG:{sop.failed}'
        if sop.halted:
            status_text += ' HALT'
        indicators = tuple((item.label, item.tone, item.value) for item in result.indicators)
        self._predicted.submit(
            _WriteItem(
                image=packet.image,
                wall_time=packet.wall_time,
                captured_at=packet.captured_at,
                source=packet.source,
                fps_hint=fps_hint,
                overlays=result.overlays,
                status_text=status_text,
                indicators=indicators,
            )
        )

    def status(self) -> RecordingStatus:
        with self._lock:
            s = self._settings
        return RecordingStatus(
            directory=str(s.directory),
            fps=s.fps,
            segment_minutes=s.segment_minutes,
            raw=self._raw.status(),
            predicted=self._predicted.status(),
        )

    def status_dict(self) -> dict[str, Any]:
        st = self.status()
        return {
            'directory': st.directory,
            'fps': st.fps,
            'segment_minutes': st.segment_minutes,
            'any_enabled': st.any_enabled,
            'any_active': st.any_active,
            'raw': {
                'enabled': st.raw.enabled,
                'active': st.raw.active,
                'frames': st.raw.frames,
                'dropped': st.raw.dropped,
                'current_path': st.raw.current_path,
                'segments': st.raw.segments,
                'error': st.raw.error,
            },
            'predicted': {
                'enabled': st.predicted.enabled,
                'active': st.predicted.active,
                'frames': st.predicted.frames,
                'dropped': st.predicted.dropped,
                'current_path': st.predicted.current_path,
                'segments': st.predicted.segments,
                'error': st.predicted.error,
            },
        }

    def close(self, timeout_s: float = 3.0) -> None:
        self._raw.close(timeout_s * 0.5)
        self._predicted.close(timeout_s * 0.5)


__all__ = ['CODEC_CANDIDATES', 'ChannelRecorder', 'RecordingSettings', 'RecordingStatus', 'TrackStatus']

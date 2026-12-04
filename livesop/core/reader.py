"""拉流：每路一个线程，读帧写进 ``LatestSlot``；断线自动重连（指数退避）、断流判断、看门狗、切换视频源。

状态：正在连接 → 已连接 →（断了）重连中 → 正在连接 …；``stop`` 之后是已停止。

两道断流判断：
* 读帧线程自己：``read`` 返回但 ``stall_s`` 秒都没有新帧 → 判断流、重连。
* 看门狗：``read`` 本身卡住不返回（少数 RTSP 摄像头不理会读超时）时读帧线程判断不了；看门狗发现 ``2 × stall_s``
  秒没有新帧，就放弃这个线程（它返回后自己退出、关掉自己的源），另起一个线程重连。
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path

from .latest import LatestSlot
from .meters import FpsMeter
from .sources import FramePacket, FrameSource, RtspOptions, SourceError, SourceLost, mask_url, parse_source

logger = logging.getLogger('livesop.reader')


class StreamState(str, Enum):
    CONNECTING = 'connecting'
    CONNECTED = 'connected'
    RECONNECTING = 'reconnecting'
    STOPPED = 'stopped'


STATE_TEXT = {
    StreamState.CONNECTING: '正在连接',
    StreamState.CONNECTED: '已连接',
    StreamState.RECONNECTING: '断开 · 重连中',
    StreamState.STOPPED: '已停止',
}


@dataclass(frozen=True, slots=True)
class StreamStatus:
    state: StreamState
    detail: str
    source_label: str
    spec: str
    since: float
    fps: float
    frames: int
    reconnects: int

    @property
    def text(self) -> str:
        return STATE_TEXT[self.state]


SourceFactory = Callable[..., FrameSource]


class StreamReader:
    def __init__(
        self,
        name: str,
        spec: str,
        slot: LatestSlot[FramePacket],
        *,
        base_dir: Path | None = None,
        stall_s: float = 5.0,
        reconnect_initial_s: float = 1.0,
        reconnect_max_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        on_state: Callable[[StreamStatus], None] | None = None,
        on_frame: Callable[[FramePacket], None] | None = None,
        rtsp_options: RtspOptions | None = None,
        source_factory: SourceFactory = parse_source,
        close_timeout_s: float = 2.0,
    ) -> None:
        self.name = name
        self.slot = slot
        self._base_dir = base_dir
        self.stall_s = stall_s
        self.reconnect_initial_s = reconnect_initial_s
        self.reconnect_max_s = reconnect_max_s
        self._clock = clock
        self._on_state = on_state
        self._on_frame = on_frame
        self._rtsp_options = rtsp_options or RtspOptions()
        self._factory = source_factory
        self._close_timeout_s = close_timeout_s
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._meter = FpsMeter(clock=clock)
        self._spec = spec
        self._pending_spec: str | None = None
        self._loss_until = 0.0
        self._loss_requested = False
        self._reconnect_requested = False
        self._generation = 0
        self._threads: list[threading.Thread] = []
        self._watchdog: threading.Thread | None = None
        self._frames = 0
        self._last_frame_at: float | None = None
        self._reconnects = 0
        self._state = StreamState.STOPPED
        self._detail = ''
        self._label = mask_url(spec)
        self._since = clock()

    # ------------------------------------------------------------------ 对外

    def start(self) -> None:
        with self._lock:
            if any(thread.is_alive() for thread in self._threads):
                return
            self._stop.clear()
        self._spawn()
        self._watchdog = threading.Thread(target=self._watch, name=f'live-watchdog-{self.name}', daemon=True)
        self._watchdog.start()

    def stop(self, timeout_s: float = 5.0) -> bool:
        """停下并关掉源；``timeout_s`` 内停下返回 ``True``。"""

        self._stop.set()
        self._wake.set()
        deadline = self._clock() + timeout_s
        threads = [*self._threads, *([self._watchdog] if self._watchdog else [])]
        for thread in threads:
            thread.join(max(0.0, deadline - self._clock()))
        stopped = not any(thread.is_alive() for thread in threads)
        self._set_state(StreamState.STOPPED, '' if stopped else '停止超时（读帧线程没有按时退出）')
        return stopped

    def switch_source(self, spec: str) -> None:
        """换一个视频源：断开当前的，马上连新的。当前若卡在连接中，直接另起线程不等旧连接超时。"""

        need_spawn = False
        with self._lock:
            self._pending_spec = spec
            self._loss_until = 0.0
            self._reconnect_requested = False
            if self._state == StreamState.CONNECTING and not self._stop.is_set():
                need_spawn = True
        self._wake.set()
        if need_spawn:
            self._spawn()

    def reconnect_now(self) -> None:
        """立即重连当前源（跳过退避等待；卡在连接中时直接放弃旧连接另起线程）。"""

        need_spawn = False
        with self._lock:
            self._loss_until = 0.0
            if self._state == StreamState.CONNECTED:
                self._reconnect_requested = True
            elif self._state == StreamState.CONNECTING and not self._stop.is_set():
                need_spawn = True
        self._wake.set()
        if need_spawn:
            self._spawn()

    def rtsp_options(self) -> RtspOptions:
        with self._lock:
            return self._rtsp_options

    def update_rtsp_options(self, options: RtspOptions, *, reconnect: bool = True) -> None:
        """热更新 RTSP 拉流参数；当前正在用 RTSP 源时可立即按新参数重连。"""

        should_reconnect = False
        with self._lock:
            changed = options != self._rtsp_options
            self._rtsp_options = options
            active_spec = (self._pending_spec or self._spec).lower()
            if changed and reconnect and active_spec.startswith(('rtsp://', 'rtsps://', 'http://', 'https://')):
                should_reconnect = True
        if should_reconnect and not self._stop.is_set():
            self.reconnect_now()

    def simulate_loss(self, down_s: float = 2.0) -> None:
        """调试用：断开当前源，``down_s`` 秒后再走正常的重连。"""

        with self._lock:
            # 只有正在读帧时才需要打断；没连上时只推迟下一次重连。
            self._loss_requested = self._state == StreamState.CONNECTED
            self._loss_until = self._clock() + down_s
        self._wake.set()

    def status(self) -> StreamStatus:
        with self._lock:
            return StreamStatus(
                self._state,
                self._detail,
                self._label,
                self._spec,
                self._since,
                self._meter.fps() if self._state == StreamState.CONNECTED else 0.0,
                self._frames,
                self._reconnects,
            )

    # ------------------------------------------------------------------ 线程

    def _spawn(self) -> None:
        with self._lock:
            self._generation += 1
            generation = self._generation
            self._last_frame_at = None
            thread = threading.Thread(
                target=self._run, args=(generation,), name=f'live-reader-{self.name}-{generation}', daemon=True
            )
            self._threads = [t for t in self._threads if t.is_alive()] + [thread]
        thread.start()

    def _current(self, generation: int) -> bool:
        return not self._stop.is_set() and self._generation == generation

    def _watch(self) -> None:
        while not self._stop.wait(0.5):
            now = self._clock()
            reason = ''
            with self._lock:
                connect_limit = max(15.0, 2 * self.stall_s, (self._rtsp_options.open_timeout_ms / 1000.0) * 2.5)
                if (
                    self._state == StreamState.CONNECTED
                    and self._last_frame_at is not None
                    and now - self._last_frame_at > 2 * self.stall_s
                ):
                    reason = '画面停住，重新连接'
                    logger.warning(
                        '通道 %s：%.0f 秒没有新帧且读帧不返回，放弃这个读帧线程并重连', self.name, 2 * self.stall_s
                    )
                elif self._state == StreamState.CONNECTING and now - self._since > connect_limit:
                    reason = '连接超时无响应，重新连接'
                    logger.warning('通道 %s：连接超过 %.0f 秒无响应，放弃旧线程并重连', self.name, connect_limit)
            if reason:
                with self._lock:
                    self._reconnects += 1
                self._set_state(StreamState.RECONNECTING, reason)
                self._spawn()

    def _set_state(
        self,
        state: StreamState,
        detail: str,
        label: str | None = None,
        *,
        generation: int | None = None,
    ) -> None:
        with self._lock:
            if generation is not None and not self._current(generation):
                return
            changed = state != self._state or detail != self._detail or (label is not None and label != self._label)
            if state != self._state:
                self._since = self._clock()
            self._state, self._detail = state, detail
            if label is not None:
                self._label = label
            if state != StreamState.CONNECTED:
                self._meter.reset()
        if changed and self._on_state is not None:
            try:
                self._on_state(self.status())
            except Exception:  # noqa: BLE001 —— 观察者出错不能拖垮读帧线程
                logger.exception('通道 %s：状态回调出错', self.name)

    def _sleep(self, seconds: float, generation: int) -> bool:
        """等 ``seconds`` 秒（切源、停止会提前叫醒）；需要退出时返回 ``True``。"""

        self._wake.clear()
        self._wake.wait(max(0.0, seconds))
        return not self._current(generation)

    def _close(self, source: FrameSource) -> None:
        """有期限地关闭：少数驱动的 release 会卡住，放到旁边的线程里关，最多等 ``close_timeout_s``。"""

        closer = threading.Thread(target=source.close, name=f'live-close-{self.name}', daemon=True)
        closer.start()
        closer.join(self._close_timeout_s)
        if closer.is_alive():
            logger.warning('通道 %s：关闭 %s 超过 %.0f 秒，不再等它', self.name, source.label, self._close_timeout_s)

    def _make_source(self, spec: str) -> FrameSource:
        if self._factory is parse_source:
            return parse_source(spec, base_dir=self._base_dir, rtsp_options=self.rtsp_options())
        return self._factory(spec, base_dir=self._base_dir)

    def _run(self, generation: int) -> None:
        backoff = self.reconnect_initial_s
        while self._current(generation):
            with self._lock:
                if self._pending_spec is not None:
                    self._spec, self._pending_spec = self._pending_spec, None
                    backoff = self.reconnect_initial_s
                spec = self._spec
                wait_loss = self._loss_until - self._clock()
            if wait_loss > 0:
                self._set_state(StreamState.RECONNECTING, f'模拟断流，{wait_loss:.0f} 秒后重连', generation=generation)
                if self._sleep(wait_loss, generation):
                    break
                continue
            try:
                source = self._make_source(spec)
            except SourceError as error:
                self._set_state(StreamState.RECONNECTING, f'{error}；{backoff:.0f} 秒后重试', generation=generation)
                if self._sleep(backoff, generation):
                    break
                backoff = min(backoff * 2, self.reconnect_max_s)
                continue
            self._set_state(StreamState.CONNECTING, f'正在连接 {source.label}', source.label, generation=generation)
            try:
                source.open()
            except Exception as error:  # noqa: BLE001 —— 驱动的各种异常都按“连不上”处理
                self._close(source)
                if not self._current(generation):
                    break
                reason = str(error) if isinstance(error, SourceError) else f'打开 {source.label} 出错：{error}'
                logger.warning('通道 %s：%s', self.name, reason)
                self._set_state(StreamState.RECONNECTING, f'{reason}；{backoff:.0f} 秒后重试', generation=generation)
                if self._sleep(backoff, generation):
                    break
                backoff = min(backoff * 2, self.reconnect_max_s)
                continue
            if not self._current(generation):
                self._close(source)
                break
            logger.info('通道 %s：已连接 %s', self.name, source.label)
            self._set_state(StreamState.CONNECTED, '', source.label, generation=generation)
            connected_at = self._clock()
            reason, read_frames = self._pump(source, generation)
            self._close(source)
            if not self._current(generation):
                break
            if reason is None:  # 切换了视频源或主动重连：马上连新的
                backoff = self.reconnect_initial_s
                continue
            # 只有稳定出帧过的连接才重置退避，避免“连上就秒断”形成 1 秒重连风暴
            stable = read_frames >= 5 or (self._clock() - connected_at >= min(self.stall_s, 3.0))
            if stable:
                backoff = self.reconnect_initial_s
            with self._lock:
                self._reconnects += 1
            logger.warning('通道 %s：%s，%.0f 秒后重连', self.name, reason, backoff)
            self._set_state(StreamState.RECONNECTING, f'{reason}；{backoff:.0f} 秒后重连', generation=generation)
            if self._sleep(backoff, generation):
                break
            if not stable:
                backoff = min(backoff * 2, self.reconnect_max_s)

    def _pump(self, source: FrameSource, generation: int) -> tuple[str | None, int]:
        """读帧直到出问题；返回 ``(断开原因, 本次连接读到的帧数)``，切源/主动重连时原因为 ``None``。"""

        interval = 1.0 / source.nominal_fps if source.nominal_fps else 0.0
        next_due = self._clock()
        last_frame = self._clock()
        read_frames = 0
        while self._current(generation):
            with self._lock:
                if self._pending_spec is not None:
                    return None, read_frames
                if self._reconnect_requested:
                    self._reconnect_requested = False
                    return None, read_frames
                if self._loss_requested:
                    self._loss_requested = False
                    return '模拟断流', read_frames
            try:
                image = source.read()
            except SourceLost as error:
                return str(error), read_frames
            except Exception as error:  # noqa: BLE001
                return f'读帧出错：{error}', read_frames
            now = self._clock()
            if not self._current(generation):
                return None, read_frames
            if image is None:
                if now - last_frame > self.stall_s:
                    return f'{self.stall_s:g} 秒没有新帧', read_frames
                self._stop.wait(0.005)
                continue
            last_frame = now
            read_frames += 1
            with self._lock:
                self._frames += 1
                seq = self._frames
                self._last_frame_at = now
            self._meter.tick(now)
            packet = FramePacket(seq, image, now, datetime.now().astimezone(), source.label)
            self.slot.put(packet)
            if self._on_frame is not None:
                try:
                    self._on_frame(packet)
                except Exception:  # noqa: BLE001 —— 录像等旁路回调出错不能影响读帧
                    logger.exception('通道 %s：帧回调出错', self.name)
            if interval:
                next_due += interval
                delay = next_due - self._clock()
                if delay > 0:
                    self._stop.wait(delay)
                elif delay < -5 * interval:  # 落后太多（机器卡顿）：重新对齐，不追帧
                    next_due = self._clock()
        return None, read_frames


__all__ = ['STATE_TEXT', 'StreamReader', 'StreamState', 'StreamStatus']

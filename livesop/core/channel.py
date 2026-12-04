"""一路通道 = 视频源 + 拉流线程 + 推理线程 + 两个最新槽位（帧、结果）。

推理线程只取比上次新的帧（跟不上就跳帧，跳过的数量就是 HUD 上的“丢帧”）；没有新帧时每 100 毫秒照样调一次引擎，
让超时与操作员指令按时生效。步骤状态变了、视频连接状态变了才通知宿主，计时类的变化由界面自己定时来读。
"""

from __future__ import annotations

import logging
import statistics
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .alarms import AlarmBook
from .config import ChannelConfig, EngineConfig
from .engine import AlarmEvent, EngineCommand, EngineContext, EngineResult
from .latest import LatestSlot
from .meters import FpsMeter
from .mock_engine import create_engine
from .reader import StreamReader, StreamState, StreamStatus
from .recorder import ChannelRecorder, RecordingSettings
from .sop import StepSpec
from .sources import FramePacket, RtspOptions
from .wafer_slots import SlotLayout

logger = logging.getLogger('livesop.channel')

ENGINE_ERROR_LOG_INTERVAL_S = 10.0
#: 标准节拍取最近多少个 PASS 节拍用时的中位数；至少要有几个才给。
STANDARD_WINDOW = 20
STANDARD_MIN_CYCLES = 5


@dataclass(frozen=True, slots=True)
class ChannelStatus:
    name: str
    label: str
    stream: StreamStatus
    infer_fps: float
    dropped: int
    engine_errors: int
    latency_ms: float | None
    engine: str
    #: 标准节拍用时（最近 PASS 节拍用时的中位数）；还不够数时为 ``None``。
    standard_s: float | None = None


class LiveChannel:
    def __init__(
        self,
        config: ChannelConfig,
        *,
        steps: tuple[StepSpec, ...],
        cycle_timeout_s: float | None,
        engine: EngineConfig,
        hold_on_ng: bool = True,
        base_dir: Path | None,
        alarms: AlarmBook,
        recording: RecordingSettings | None = None,
        rtsp: RtspOptions | None = None,
        on_change: Callable[[], None] = lambda: None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self.name = config.name
        self.frames: LatestSlot[FramePacket] = LatestSlot()
        self.results: LatestSlot[EngineResult] = LatestSlot()
        self._alarms = alarms
        self._on_change = on_change
        self._clock = clock
        self._steps = steps
        self._cycle_timeout_s = cycle_timeout_s
        self._hold_on_ng = hold_on_ng
        self._engine_config = engine
        self.engine = create_engine(engine.kind)
        rec_settings = recording or RecordingSettings((base_dir or Path('.')) / 'data' / 'recordings')
        self.recorder = ChannelRecorder(config.name, rec_settings, clock=clock, on_change=on_change)
        self.reader = StreamReader(
            config.name,
            config.source,
            self.frames,
            base_dir=base_dir,
            stall_s=config.stall_s,
            reconnect_initial_s=config.reconnect_initial_s,
            reconnect_max_s=config.reconnect_max_s,
            clock=clock,
            on_state=self._on_stream_state,
            on_frame=self._on_raw_frame,
            rtsp_options=rtsp,
        )
        self._meter = FpsMeter(clock=clock)
        self._lock = threading.Lock()
        self._dropped = 0
        self._engine_errors = 0
        self._last_error_log = 0.0
        self._latency_ms: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._was_connected = False
        self._pass_durations: deque[float] = deque(maxlen=STANDARD_WINDOW)
        self._frozen: tuple[int, FramePacket] | None = None
        self._calibrating = False
        self._reprocess = threading.Event()

    # ------------------------------------------------------------------ 生命周期

    def start(self) -> None:
        self.engine.start(
            EngineContext(
                self.name,
                self._steps,
                self._cycle_timeout_s,
                self._engine_config.params,
                self._clock,
                hold_on_ng=self._hold_on_ng,
            )
        )
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=f'live-infer-{self.name}', daemon=True)
        self._thread.start()
        self.reader.start()

    def stop(self, timeout_s: float = 5.0) -> bool:
        deadline = self._clock() + timeout_s
        reader_stopped = self.reader.stop(timeout_s)
        self._stop.set()
        if self._thread is not None:
            self._thread.join(max(0.0, deadline - self._clock()))
        try:
            self.engine.stop()
        except Exception:  # noqa: BLE001
            logger.exception('通道 %s：停止引擎出错', self.name)
        try:
            self.recorder.close(max(0.5, deadline - self._clock()))
        except Exception:  # noqa: BLE001
            logger.exception('通道 %s：关闭录像出错', self.name)
        return reader_stopped and not (self._thread is not None and self._thread.is_alive())

    # ------------------------------------------------------------------ 操作

    def command(self, kind: str, detail: str = '') -> None:
        self.engine.command(EngineCommand(kind, detail))

    def switch_source(self, spec: str) -> None:
        logger.info('通道 %s：切换视频源', self.name)
        self.set_frozen(False)
        self.reader.switch_source(spec)

    def reconnect_now(self) -> None:
        logger.info('通道 %s：手动触发立即重连', self.name)
        self.reader.reconnect_now()

    def simulate_loss(self, down_s: float = 2.0) -> None:
        self.reader.simulate_loss(down_s)

    def recording_settings(self) -> RecordingSettings:
        return self.recorder.settings()

    def update_recording(self, settings: RecordingSettings) -> None:
        self.recorder.configure(settings)

    def recording_status(self) -> dict:
        return self.recorder.status_dict()

    def rtsp_options(self) -> RtspOptions:
        return self.reader.rtsp_options()

    def update_rtsp_options(self, options: RtspOptions, *, reconnect: bool = True) -> None:
        self.reader.update_rtsp_options(options, reconnect=reconnect)

    def display_frame(self) -> tuple[int, FramePacket] | None:
        """供显示线程读取的最新帧；定格时始终返回定格的那一帧。"""

        with self._lock:
            if self._frozen is not None:
                return self._frozen
        return self.frames.latest()

    def set_frozen(self, frozen: bool) -> bool:
        """定格 / 恢复当前画面。还没有任何帧时定格返回 ``False``。"""

        if frozen:
            latest = self.frames.latest()
            if latest is None:
                return False
            with self._lock:
                self._frozen = latest
        else:
            with self._lock:
                self._frozen = None
        self._reprocess.set()
        self._on_change()
        return True

    def is_frozen(self) -> bool:
        with self._lock:
            return self._frozen is not None

    def slot_layout(self) -> SlotLayout | None:
        getter = getattr(self.engine, 'layout', None)
        return getter() if callable(getter) else None

    def set_slot_layout(self, layout: SlotLayout) -> None:
        setter = getattr(self.engine, 'set_layout', None)
        if not callable(setter):
            raise RuntimeError(f'当前引擎 {self.engine.name} 不支持槽口标定')
        setter(layout)
        self._reprocess.set()

    def set_calibrating(self, active: bool) -> None:
        active = bool(active)
        setter = getattr(self.engine, 'set_calibrating', None)
        if callable(setter):
            setter(active)
        with self._lock:
            self._calibrating = active
            if not active:
                self._frozen = None
        self._reprocess.set()
        self._on_change()

    def is_calibrating(self) -> bool:
        with self._lock:
            return self._calibrating

    def status(self) -> ChannelStatus:
        with self._lock:
            return ChannelStatus(
                self.name,
                self.config.label,
                self.reader.status(),
                self._meter.fps(),
                self._dropped,
                self._engine_errors,
                self._latency_ms,
                getattr(self.engine, 'name', type(self.engine).__name__),
                (statistics.median(self._pass_durations) if len(self._pass_durations) >= STANDARD_MIN_CYCLES else None),
            )

    # ------------------------------------------------------------------ 线程

    def _on_raw_frame(self, packet: FramePacket) -> None:
        self.recorder.submit_raw(packet, fps_hint=self.reader.status().fps)

    def _on_stream_state(self, status: StreamStatus) -> None:
        # 没有画面就没法判断：断流期间 SOP 停止计时，免得重连的那段时间被算成超时。
        self.engine.command(EngineCommand('resume' if status.state == StreamState.CONNECTED else 'pause'))
        if status.state == StreamState.CONNECTED:
            self._was_connected = True
        elif status.state == StreamState.RECONNECTING and self._was_connected:
            self._was_connected = False
            self._alarms.add(self.name, AlarmEvent('stream', '视频断流', status.detail, 'ng', snapshot=False))
        self._on_change()

    def _run(self) -> None:
        last_seq = 0
        last_frame: FramePacket | None = None
        last_signature = None
        was_frozen = False
        while not self._stop.is_set():
            with self._lock:
                frozen = self._frozen
            frame = None
            reprocessed_frozen = False
            if frozen is not None:
                was_frozen = True
                if self._reprocess.wait(0.1):
                    self._reprocess.clear()
                    with self._lock:
                        current_frozen = self._frozen
                    if current_frozen is not None:
                        frame = current_frozen[1]
                        reprocessed_frozen = True
            else:
                self._reprocess.clear()
                item = self.frames.wait_newer(last_seq, 0.1)
                if item is not None:
                    seq, frame = item
                    with self._lock:
                        if last_seq and not was_frozen and seq > last_seq + 1:
                            self._dropped += seq - last_seq - 1
                    last_seq = seq
                    was_frozen = False
            try:
                result = self.engine.process(frame)
            except Exception:  # noqa: BLE001 —— 引擎异常隔离：这一帧不出结果，线程不退出
                with self._lock:
                    self._engine_errors += 1
                    errors = self._engine_errors
                now = self._clock()
                if now - self._last_error_log > ENGINE_ERROR_LOG_INTERVAL_S:
                    self._last_error_log = now
                    logger.exception('通道 %s：引擎处理出错（累计 %d 次）', self.name, errors)
                    self._alarms.add(self.name, AlarmEvent('engine', '引擎异常', f'累计 {errors} 次', 'ng', False))
                continue
            if frame is not None and not reprocessed_frozen:
                last_frame = frame
                self._meter.tick()
                with self._lock:
                    self._latency_ms = (self._clock() - frame.captured_at) * 1000.0
                self.recorder.submit_predicted(
                    frame,
                    result,
                    fps_hint=self._meter.fps() or self.reader.status().fps,
                )
            self.results.put(result)
            if reprocessed_frozen:
                self._on_change()
            for alarm in result.alarms:
                self._alarms.add(self.name, alarm, last_frame.image if last_frame else None, result.overlays)
            if result.cycle is not None:
                if result.cycle.verdict == 'pass':
                    with self._lock:
                        self._pass_durations.append(result.cycle.duration_s)
                logger.info(
                    '通道 %s：节拍 %d 结束 %s，用时 %.1f 秒',
                    self.name,
                    result.cycle.index,
                    result.cycle.verdict_text,
                    result.cycle.duration_s,
                )
            if result.sop.signature != last_signature:
                last_signature = result.sop.signature
                self._on_change()


__all__ = ['ChannelStatus', 'LiveChannel']

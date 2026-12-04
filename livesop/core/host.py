"""宿主：一个工位的全部通道 + 告警簿；给界面一份纯数据的视图（``view``）和最新帧 / 结果，接收操作员的指令。

界面只渲染这里给的东西：文字、色调、计数都在这里算好。``subscribe`` 的回调在工作线程里被调用，必须不阻塞
（界面把它转回界面线程再来读 ``view``）。
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .alarms import AlarmBook
from .channel import LiveChannel
from .config import LiveConfig, save_local_override
from .engine import EngineResult
from .reader import StreamState
from .recorder import RecordingSettings
from .sources import FramePacket, RtspOptions, menu_label
from .wafer_slots import SlotLayout, local_config_path, save_layout_override

logger = logging.getLogger('livesop.host')

STREAM_TONE = {
    StreamState.CONNECTED: 'ok',
    StreamState.CONNECTING: 'accent',
    StreamState.RECONNECTING: 'ng',
    StreamState.STOPPED: 'neutral',
}


def _seconds(value: float | None) -> str:
    return '' if value is None else f'{value:.1f} s'


class LiveHost:
    def __init__(self, config: LiveConfig, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.config = config
        self._clock = clock
        self._listeners: list[Callable[[], None]] = []
        self._lock = threading.Lock()
        self.alarms = AlarmBook(
            config.alarms.directory,
            max_entries=config.alarms.max_entries,
            throttle_s=config.alarms.throttle_s,
            clock=clock,
            on_change=self._changed,
        )
        self._recording = config.recording
        self._rtsp = config.rtsp
        self.channels: dict[str, LiveChannel] = {
            channel.name: LiveChannel(
                channel,
                steps=config.steps,
                cycle_timeout_s=config.cycle_timeout_s,
                hold_on_ng=config.hold_on_ng,
                engine=config.engine,
                base_dir=config.base_dir,
                alarms=self.alarms,
                recording=config.recording,
                rtsp=config.rtsp,
                on_change=self._changed,
                clock=clock,
            )
            for channel in config.channels
        }
        self._started = False

    # ------------------------------------------------------------------ 生命周期

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        for channel in self.channels.values():
            channel.start()
        logger.info('工位 %s 已启动（%d 路）', self.config.title, len(self.channels))

    def shutdown(self, timeout_s: float = 5.0) -> bool:
        """停下所有通道（总共最多 ``timeout_s`` 秒）；都按时停下返回 ``True``。可重复调用。"""

        if not self._started:
            return True
        self._started = False
        deadline = self._clock() + timeout_s
        stopped = True
        for channel in self.channels.values():
            stopped = channel.stop(max(0.5, deadline - self._clock())) and stopped
        self.alarms.close(max(0.5, deadline - self._clock()))
        logger.info('工位 %s 已停止%s', self.config.title, '' if stopped else '（有线程没按时退出）')
        return stopped

    # ------------------------------------------------------------------ 订阅

    def subscribe(self, callback: Callable[[], None]) -> Callable[[], None]:
        with self._lock:
            self._listeners.append(callback)

        def unsubscribe() -> None:
            with self._lock:
                if callback in self._listeners:
                    self._listeners.remove(callback)

        return unsubscribe

    def _changed(self) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for callback in listeners:
            try:
                callback()
            except Exception:  # noqa: BLE001
                logger.exception('变化通知出错')

    # ------------------------------------------------------------------ 数据

    def frame(self, channel: str) -> tuple[int, FramePacket] | None:
        return self.channels[channel].display_frame()

    def result(self, channel: str) -> tuple[int, EngineResult] | None:
        return self.channels[channel].results.latest()

    def view(self) -> dict[str, Any]:
        return {
            'title': self.config.title,
            'view': self.config.view,
            'channels': [self.channel_view(name) for name in self.channels],
            'alarms': {'version': self.alarms.version, 'counts': self.alarms.counts()},
        }

    def channel_view(self, name: str) -> dict[str, Any]:
        channel = self.channels[name]
        status = channel.status()
        stream = status.stream
        latest = channel.results.latest()
        result = latest[1] if latest else None
        sop = result.sop if result else None
        steps = []
        if sop is not None:
            for index, step in enumerate(sop.steps):
                steps.append(
                    {
                        'name': step.name,
                        'label': step.label,
                        'state': step.state.value,
                        'text': step.text,
                        'tone': step.tone,
                        'elapsed': step.elapsed_s,
                        'elapsed_text': (
                            f'{step.elapsed_s:.1f} / {step.timeout_s:g} s'
                            if step.state.value == 'running' and step.elapsed_s is not None and step.timeout_s
                            else _seconds(step.elapsed_s)
                        ),
                        'timeout': step.timeout_s,
                        'progress': (
                            min(1.0, step.elapsed_s / step.timeout_s)
                            if step.state.value == 'running' and step.elapsed_s is not None and step.timeout_s
                            else None
                        ),
                        'reason': step.reason,
                        'current': index == sop.current,
                    }
                )
        last = sop.last_cycle if sop else None
        current = sop.steps[sop.current] if sop and sop.current is not None else None
        calibrating = channel.is_calibrating()
        if sop is None:
            cycle_text, cycle_tone = '等待开始', 'neutral'
        elif calibrating:
            cycle_text, cycle_tone = '槽口标定中，暂停检测', 'accent'
        elif sop.idle:
            cycle_text, cycle_tone = '等下一轮开始', 'neutral'
        elif sop.paused and not sop.halted:
            cycle_text, cycle_tone = f'视频断开，计时暂停 {sop.cycle_elapsed_s:.1f} s', 'warn'
        elif sop.halted:
            cycle_text, cycle_tone = (
                f'停在「{current.label}」，等待放行或复位',
                'ng' if current.state.value == 'ng' else 'warn',
            )
        else:
            cycle_text, cycle_tone = f'节拍进行中 {sop.cycle_elapsed_s:.1f} s', 'accent'
        stream_text = stream.text if stream.state != StreamState.CONNECTED else f'已连接 · {stream.source_label}'
        return {
            'name': name,
            'label': status.label,
            'state': stream.state.value,
            'state_text': stream_text,
            'state_tone': STREAM_TONE[stream.state],
            'detail': stream.detail,
            'source': stream.source_label,
            'spec': stream.spec,
            'sources': [(choice.spec, menu_label(choice.spec, choice.label)) for choice in channel.config.sources],
            'read_fps': stream.fps,
            'infer_fps': status.infer_fps,
            'dropped': status.dropped,
            'reconnects': stream.reconnects,
            'latency_ms': status.latency_ms,
            'engine': status.engine,
            'engine_errors': status.engine_errors,
            'hud': list(result.hud) if result else [],
            'indicators': [(item.label, item.tone, item.value) for item in result.indicators] if result else [],
            'frozen': channel.is_frozen(),
            'calibrating': calibrating,
            'recording': channel.recording_status(),
            'sop': {
                'steps': steps,
                'cycle_index': sop.cycle_index if sop else 0,
                'cycle_text': cycle_text,
                'cycle_tone': cycle_tone,
                'halted': bool(sop and sop.halted),
                'current_text': (
                    f'{current.label} {current.elapsed_s:.1f} / {current.timeout_s:g} s'
                    if current is not None and current.elapsed_s is not None
                    else ''
                ),
                'last_text': (
                    f'上一节拍 {last.duration_s:.1f} s · {last.verdict_text}' if last is not None else '上一节拍 —'
                ),
                'last_tone': ('ok' if last.verdict == 'pass' else 'ng') if last is not None else 'neutral',
                'last_verdict': last.verdict_text if last is not None else '',
                'last_duration': last.duration_s if last is not None else None,
                'last_index': last.index if last is not None else 0,
                'paused': bool(sop and sop.paused),
                'idle': bool(sop and sop.idle),
                'cycle_elapsed': sop.cycle_elapsed_s if sop else 0.0,
                'standard': status.standard_s,
                # 用时条按节拍用时画，上限用节拍超时；没配节拍超时就用当前步骤的超时
                'timeout': self.config.cycle_timeout_s
                or (current.timeout_s if current is not None and current.timeout_s else None)
                or None,
                'step_index': sop.current if sop and sop.current is not None else None,
                'halt_text': (f'{current.label} {current.text}' if sop and sop.halted and current else ''),
                'halt_reason': current.reason if sop and sop.halted and current else '',
                'halt_tone': current.tone if sop and sop.halted and current else 'neutral',
                'passed': sop.passed if sop else 0,
                'failed': sop.failed if sop else 0,
            },
        }

    # ------------------------------------------------------------------ 指令

    def command(self, channel: str, kind: str, detail: str = '') -> None:
        self.channels[channel].command(kind, detail)

    def switch_source(self, channel: str, spec: str) -> None:
        self.channels[channel].switch_source(spec)

    def reconnect(self, channel: str) -> None:
        self.channels[channel].reconnect_now()

    def simulate_loss(self, channel: str, down_s: float = 2.0) -> None:
        self.channels[channel].simulate_loss(down_s)

    # ------------------------------------------------------------------ 录像与 RTSP 设置

    def recording_settings(self, channel: str | None = None) -> RecordingSettings:
        if channel is not None and channel in self.channels:
            return self.channels[channel].recording_settings()
        with self._lock:
            return self._recording

    def update_recording(self, settings: RecordingSettings, *, channel: str | None = None) -> None:
        with self._lock:
            if channel is None:
                self._recording = settings
        targets = (
            [self.channels[channel]]
            if (channel is not None and channel in self.channels)
            else list(self.channels.values())
        )
        for ch in targets:
            ch.update_recording(settings)
        self._changed()

    def rtsp_options(self) -> RtspOptions:
        with self._lock:
            return self._rtsp

    def update_rtsp_options(self, options: RtspOptions, *, reconnect: bool = True) -> None:
        with self._lock:
            self._rtsp = options
        for ch in self.channels.values():
            ch.update_rtsp_options(options, reconnect=reconnect)
        self._changed()

    def save_settings_override(
        self,
        *,
        recording: RecordingSettings | None = None,
        rtsp: RtspOptions | None = None,
    ) -> Path:
        patch: dict[str, Any] = {}
        if recording is not None:
            rec_dir = recording.directory
            try:
                rel = rec_dir.resolve().relative_to(self.config.data_dir.resolve())
                dir_str = str(rel)
            except ValueError:
                dir_str = str(rec_dir)
            patch['recording'] = {
                'directory': dir_str,
                'record_raw': recording.record_raw,
                'record_predicted': recording.record_predicted,
                'fps': recording.fps,
                'segment_minutes': recording.segment_minutes,
            }
        if rtsp is not None:
            patch['rtsp'] = {
                'transport': rtsp.transport,
                'open_timeout_ms': rtsp.open_timeout_ms,
                'read_timeout_ms': rtsp.read_timeout_ms,
                'low_latency': rtsp.low_latency,
                'buffer_size': rtsp.buffer_size,
            }
        saved = save_local_override(self.config.path, patch)
        logger.info('已保存本机设置到 %s', saved)
        return saved

    def acknowledge(self, alarm_id: int) -> None:
        self.alarms.acknowledge(alarm_id)

    def mark_false_positive(self, alarm_id: int) -> None:
        self.alarms.mark_false_positive(alarm_id)

    # ------------------------------------------------------------------ 槽口标定

    def local_config_path(self) -> Path:
        return local_config_path(self.config.path)

    def slot_layout(self, channel: str) -> SlotLayout | None:
        return self.channels[channel].slot_layout()

    def set_slot_layout(self, channel: str, layout: SlotLayout) -> None:
        self.channels[channel].set_slot_layout(layout)

    def save_slot_layout(self, channel: str, layout: SlotLayout) -> Path:
        self.channels[channel].set_slot_layout(layout)
        saved = save_layout_override(self.config.path, layout)
        logger.info('通道 %s：已保存槽口锚点到 %s', channel, saved)
        return saved

    def set_calibrating(self, channel: str, active: bool) -> None:
        self.channels[channel].set_calibrating(active)

    def set_frozen(self, channel: str, frozen: bool) -> bool:
        return self.channels[channel].set_frozen(frozen)

    def is_frozen(self, channel: str) -> bool:
        return self.channels[channel].is_frozen()


__all__ = ['LiveHost', 'STREAM_TONE']

"""拉流线程：重连退避、断流判断、切换视频源、有界停止。用假源，不碰真设备。"""

import threading
import time

import numpy as np

from livesop.core.latest import LatestSlot
from livesop.core.reader import StreamReader, StreamState
from livesop.core.sources import SourceError, SourceLost


def wait_until(predicate, timeout_s=3.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


class FakeSource:
    def __init__(self, label, *, fail_opens=0, lose_after=None, blank=False, block=None, fps=200.0):
        self.label = label
        self.nominal_fps = fps
        self.fail_opens = fail_opens
        self.lose_after = lose_after
        self.blank = blank
        self.block = block
        self.opens = 0
        self.reads = 0
        self.closed = 0

    def open(self):
        self.opens += 1
        if self.opens <= self.fail_opens:
            raise SourceError(f'{self.label} 连不上')

    def read(self):
        if self.block is not None:
            self.block.wait()
        self.reads += 1
        if self.lose_after is not None and self.reads > self.lose_after:
            self.lose_after = None
            raise SourceLost(f'{self.label} 断了')
        if self.blank:
            return None
        return np.zeros((4, 4, 3), np.uint8)

    def close(self):
        self.closed += 1


def make_reader(sources, **options):
    slot = LatestSlot()
    defaults = {'reconnect_initial_s': 0.05, 'reconnect_max_s': 0.2, 'stall_s': 0.3}
    defaults.update(options)
    reader = StreamReader('t', 'a', slot, source_factory=lambda spec, base_dir=None: sources[spec], **defaults)
    return reader, slot


def test_reconnects_after_failed_opens_then_streams():
    source = FakeSource('a', fail_opens=2)
    reader, slot = make_reader({'a': source})
    reader.start()
    try:
        assert wait_until(lambda: slot.seq > 5)
        status = reader.status()
        assert status.state == StreamState.CONNECTED and status.source_label == 'a'
        assert source.opens == 3
    finally:
        assert reader.stop(2.0)
    assert reader.status().state == StreamState.STOPPED


def test_lost_stream_reconnects_and_counts():
    states = []
    source = FakeSource('a', lose_after=3)
    reader, slot = make_reader({'a': source}, on_state=lambda status: states.append(status.state))
    reader.start()
    try:
        assert wait_until(lambda: reader.status().reconnects == 1 and slot.seq > 10)
        assert StreamState.RECONNECTING in states
        assert source.closed >= 1
    finally:
        reader.stop(2.0)


def test_stall_without_frames_is_treated_as_lost():
    source = FakeSource('a', blank=True)
    reader, _slot = make_reader({'a': source}, stall_s=0.1)
    reader.start()
    try:
        assert wait_until(lambda: reader.status().reconnects >= 1)
        assert '没有新帧' in reader.status().detail or reader.status().state != StreamState.RECONNECTING
    finally:
        reader.stop(2.0)


def test_watchdog_abandons_blocked_read():
    gate = threading.Event()
    blocked = FakeSource('a', lose_after=None)
    reader, slot = make_reader({'a': blocked}, stall_s=0.1)
    reader.start()
    try:
        assert wait_until(lambda: slot.seq > 3)
        blocked.block = gate  # 之后的 read 一直卡住
        assert wait_until(lambda: reader.status().reconnects >= 1, timeout_s=4.0)
    finally:
        gate.set()
        reader.stop(2.0)


def test_switch_source():
    first, second = FakeSource('a'), FakeSource('b')
    reader, slot = make_reader({'a': first, 'b': second})
    reader.start()
    try:
        assert wait_until(lambda: slot.seq > 3)
        reader.switch_source('b')
        assert wait_until(lambda: reader.status().source_label == 'b' and second.reads > 3)
        assert reader.status().spec == 'b'
        assert first.closed >= 1
    finally:
        reader.stop(2.0)


def test_simulated_loss_reconnects_after_delay():
    source = FakeSource('a')
    reader, _slot = make_reader({'a': source})
    reader.start()
    try:
        assert wait_until(lambda: reader.status().state == StreamState.CONNECTED)
        reader.simulate_loss(0.3)
        assert wait_until(lambda: reader.status().state == StreamState.RECONNECTING)
        assert wait_until(lambda: reader.status().state == StreamState.CONNECTED and source.opens == 2)
    finally:
        reader.stop(2.0)


def test_unknown_spec_keeps_retrying_without_crashing():
    def factory(spec, base_dir=None):
        raise SourceError('不认识')

    reader = StreamReader(
        't', 'x', LatestSlot(), source_factory=factory, reconnect_initial_s=0.02, reconnect_max_s=0.05
    )
    reader.start()
    try:
        assert wait_until(lambda: reader.status().state == StreamState.RECONNECTING)
        assert '不认识' in reader.status().detail
    finally:
        assert reader.stop(2.0)


def test_switch_source_interrupts_blocked_open():
    gate = threading.Event()

    class HangingOpenSource(FakeSource):
        def open(self):
            self.opens += 1
            gate.wait(5.0)
            raise SourceError('连接超时')

    slow = HangingOpenSource('slow-rtsp')
    fast = FakeSource('fast-file')
    reader, slot = make_reader({'a': slow, 'b': fast})
    reader.start()
    try:
        assert wait_until(lambda: reader.status().state == StreamState.CONNECTING)
        started = time.monotonic()
        reader.switch_source('b')
        assert wait_until(
            lambda: reader.status().state == StreamState.CONNECTED and reader.status().source_label == 'fast-file'
        )
        assert time.monotonic() - started < 1.5
        assert slot.seq > 0
    finally:
        gate.set()
        reader.stop(2.0)


def test_reconnect_now_and_on_frame_hook():
    seen = []
    source = FakeSource('a')
    reader, _slot = make_reader({'a': source}, on_frame=seen.append)
    reader.start()
    try:
        assert wait_until(lambda: len(seen) >= 3)
        reader.simulate_loss(10.0)
        assert wait_until(lambda: reader.status().state == StreamState.RECONNECTING)
        started = time.monotonic()
        reader.reconnect_now()
        assert wait_until(lambda: reader.status().state == StreamState.CONNECTED and source.opens == 2)
        assert time.monotonic() - started < 1.5
    finally:
        reader.stop(2.0)

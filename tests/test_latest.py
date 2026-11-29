import threading
import time

from livesop.core.latest import LatestSlot


def test_put_overwrites_and_numbers_values():
    slot = LatestSlot()
    assert slot.latest() is None
    assert slot.put('a') == 1
    assert slot.put('b') == 2
    assert slot.latest() == (2, 'b')


def test_newer_than_only_returns_newer_value():
    slot = LatestSlot()
    slot.put('a')
    assert slot.newer_than(0) == (1, 'a')
    assert slot.newer_than(1) is None
    slot.put('b')
    slot.put('c')
    assert slot.newer_than(1) == (3, 'c')  # 中间的 'b' 被覆盖掉了：读的一方只拿最新的


def test_wait_newer_times_out_without_new_value():
    slot = LatestSlot()
    slot.put('a')
    started = time.monotonic()
    assert slot.wait_newer(1, 0.05) is None
    assert time.monotonic() - started >= 0.04


def test_wait_newer_wakes_up_on_put():
    slot = LatestSlot()
    result = []
    thread = threading.Thread(target=lambda: result.append(slot.wait_newer(0, 2.0)))
    thread.start()
    time.sleep(0.05)
    slot.put('x')
    thread.join(1.0)
    assert result == [(1, 'x')]


def test_clear_keeps_sequence_monotonic():
    slot = LatestSlot()
    slot.put('a')
    slot.clear()
    assert slot.latest() is None
    assert slot.put('b') == 2

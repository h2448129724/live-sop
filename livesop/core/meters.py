"""帧率计：最近一段时间里来了多少次。线程安全，``tick`` 与 ``fps`` 可以在不同线程调用。"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable


class FpsMeter:
    def __init__(self, window_s: float = 2.0, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.window_s = window_s
        self._clock = clock
        self._ticks: deque[float] = deque()
        self._lock = threading.Lock()

    def tick(self, now: float | None = None) -> None:
        now = self._clock() if now is None else now
        with self._lock:
            self._ticks.append(now)
            self._trim(now)

    def _trim(self, now: float) -> None:
        horizon = now - self.window_s
        while self._ticks and self._ticks[0] < horizon:
            self._ticks.popleft()

    def fps(self, now: float | None = None) -> float:
        now = self._clock() if now is None else now
        with self._lock:
            self._trim(now)
            count = len(self._ticks)
            if count < 2:
                return 0.0
            span = max(now - self._ticks[0], self._ticks[-1] - self._ticks[0])
            return (count - 1) / span if span > 0 else 0.0

    def reset(self) -> None:
        with self._lock:
            self._ticks.clear()


__all__ = ['FpsMeter']

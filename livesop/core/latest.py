"""最新一份：写入即覆盖、带序号的单槽位。

拉流 → 推理 → 界面之间只用它交换数据：慢的一方只会少拿几份，不会积压，也不会越来越延迟。
读的一方记住自己上次拿到的序号，用 ``newer_than`` / ``wait_newer`` 只取比它新的。
"""

from __future__ import annotations

import threading
from typing import Generic, TypeVar

T = TypeVar('T')


class LatestSlot(Generic[T]):
    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._seq = 0
        self._value: T | None = None

    @property
    def seq(self) -> int:
        with self._condition:
            return self._seq

    def put(self, value: T) -> int:
        """放进新值（覆盖旧值），返回它的序号（从 1 起单调递增）。"""

        with self._condition:
            self._seq += 1
            self._value = value
            self._condition.notify_all()
            return self._seq

    def latest(self) -> tuple[int, T] | None:
        with self._condition:
            return None if self._value is None else (self._seq, self._value)

    def newer_than(self, seq: int) -> tuple[int, T] | None:
        """比 ``seq`` 新的那一份；没有就返回 ``None``，不阻塞。"""

        with self._condition:
            if self._value is None or self._seq <= seq:
                return None
            return self._seq, self._value

    def wait_newer(self, seq: int, timeout_s: float) -> tuple[int, T] | None:
        """等到有比 ``seq`` 新的一份，最多等 ``timeout_s`` 秒；超时返回 ``None``。"""

        with self._condition:
            self._condition.wait_for(lambda: self._value is not None and self._seq > seq, timeout=timeout_s)
            if self._value is None or self._seq <= seq:
                return None
            return self._seq, self._value

    def clear(self) -> None:
        """丢掉当前值（序号不回退，读的一方不会把旧序号当成新的）。"""

        with self._condition:
            self._value = None


__all__ = ['LatestSlot']

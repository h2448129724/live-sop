"""界面线程：``post`` 把一步排回界面线程执行（工作线程的回调经它改控件）。

一个进程只有一个界面线程，所以这里是进程级的。还没有 Qt application 时，主线程上的步骤就地执行，
别的线程发来的直接报错（悄悄在发出它的线程上执行，会破坏“改控件只在界面线程”的约定）。
"""

from __future__ import annotations

from collections.abc import Callable
from threading import RLock, current_thread, main_thread
from typing import Any

from PySide6.QtCore import QCoreApplication, QObject, Qt, Signal, Slot


class _Relay(QObject):
    posted = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.posted.connect(self._run, Qt.ConnectionType.QueuedConnection)

    @Slot(object)
    def _run(self, step: Callable[[], Any]) -> None:
        step()


class GuiThread:
    def __init__(self) -> None:
        self._lock = RLock()
        self._relay: _Relay | None = None

    def _ensure_relay(self) -> _Relay | None:
        application = QCoreApplication.instance()
        if application is None:
            return None
        with self._lock:
            if self._relay is None:
                relay = _Relay()
                relay.moveToThread(application.thread())
                self._relay = relay
            return self._relay

    def post(self, step: Callable[[], Any]) -> None:
        relay = self._ensure_relay()
        if relay is None:
            if current_thread() is not main_thread():
                raise RuntimeError('还没有 Qt application：别的线程发来的步骤没有界面线程可排')
            step()
            return
        relay.posted.emit(step)


gui_thread = GuiThread()

__all__ = ['GuiThread', 'gui_thread']

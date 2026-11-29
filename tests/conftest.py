import os

# 界面测试不弹窗口。必须在 import PySide6 之前设。
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')


class FakeClock:
    """可手动拨动的单调时钟。"""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds

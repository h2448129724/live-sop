"""把 Qt 插件指到 PySide6 自带的那一套。

conda 的 qt6-main 会在解释器旁放一份 ``lib/qt6/plugins``。Qt 启动时会把这个目录也加进插件搜索路径，
于是 cocoa 插件链上 conda 的 libQt6，和已经加载的 PySide6 Qt 框架撞车，窗口起不来。
必须在创建 ``QApplication`` 之前调用。
"""

from __future__ import annotations

import os
from pathlib import Path


def use_pyside_qt_plugins() -> None:
    try:
        import PySide6
    except ImportError:
        return
    plugins = Path(PySide6.__file__).resolve().parent / 'Qt' / 'plugins'
    if not plugins.is_dir():
        return
    os.environ['QT_PLUGIN_PATH'] = str(plugins)
    os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = str(plugins / 'platforms')

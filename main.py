"""入口：``python main.py [配置文件] [--view board|workbench|grid]``。

按顺序：读配置 → 日志 → 建宿主并启动各路通道（后台线程）→ 建窗口 → 进 Qt 事件循环；窗口关闭时有期限地停下所有线程。
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / 'configs' / 'demo.yaml'


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='视觉 SOP 检测')
    parser.add_argument('config', nargs='?', default=str(DEFAULT_CONFIG), help='工位配置（默认 configs/demo.yaml）')
    parser.add_argument('--view', choices=['board', 'workbench', 'grid'], help='启动时的视图（默认取配置里的 view）')
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)

    from livesop.ui.qt_plugins import use_pyside_qt_plugins

    use_pyside_qt_plugins()

    from PySide6.QtWidgets import QApplication, QMessageBox

    from livesop.core.config import ConfigError, load_config
    from livesop.core.host import LiveHost
    from livesop.logs import init_logging
    from livesop.ui.main_window import MainWindow
    from livesop.ui.theme import apply_theme

    app = QApplication.instance() or QApplication(sys.argv[:1])
    apply_theme(app)
    try:
        config = load_config(args.config)
    except ConfigError as error:
        QMessageBox.critical(None, '配置有误', str(error))
        return 2
    log_path = init_logging(config.data_dir)
    logging.getLogger('livesop').info('启动：%s（日志 %s）', config.path, log_path)

    host = LiveHost(config)
    host.start()
    window = MainWindow(host, view=args.view)
    app.aboutToQuit.connect(window.shutdown)
    if config.fullscreen:
        window.showFullScreen()  # F11 / Esc 退出全屏
    else:
        window.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())

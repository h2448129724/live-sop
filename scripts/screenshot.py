"""不弹窗口跑一会儿界面、截图（开发期核对界面用）。

    python scripts/screenshot.py --out data/shots/workbench.png
    python scripts/screenshot.py configs/demo-grid.yaml --view grid --after 6 --out data/shots/grid.png
    python scripts/screenshot.py --script "4:inject_ng,6:shot" --out data/shots/ng.png

``--script`` 是 ``秒:动作`` 的列表：动作为引擎指令（advance / inject_ng / inject_timeout / release / reset）、
``drop``（模拟断流）或 ``shot``（在这一刻截图，文件名自动加序号）。不给 ``--script`` 就在 ``--after`` 秒时截一张。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('config', nargs='?', default=str(ROOT / 'configs' / 'demo.yaml'))
    parser.add_argument('--view', choices=['board', 'workbench', 'grid'])
    parser.add_argument('--after', type=float, default=5.0)
    parser.add_argument('--script', default='')
    parser.add_argument('--size', default='1440x900')
    parser.add_argument('--out', default=str(ROOT / 'data' / 'shots' / 'screen.png'))
    parser.add_argument('--offscreen', action='store_true', help='用 offscreen 平台（没有显示器的机器）')
    args = parser.parse_args()
    if args.offscreen:
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

    from livesop.ui.qt_plugins import use_pyside_qt_plugins

    use_pyside_qt_plugins()

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from livesop.core.config import load_config
    from livesop.core.host import LiveHost
    from livesop.logs import init_logging
    from livesop.ui.main_window import MainWindow
    from livesop.ui.theme import apply_theme

    app = QApplication(sys.argv[:1])
    apply_theme(app)
    config = load_config(args.config)
    init_logging(config.data_dir, console=False)
    host = LiveHost(config)
    host.start()
    window = MainWindow(host, view=args.view)
    width, height = (int(v) for v in args.size.split('x'))
    window.resize(width, height)
    window.show()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    steps = []
    if args.script:
        for part in args.script.split(','):
            at, action = part.split(':', 1)
            steps.append((float(at), action.strip()))
    else:
        steps.append((args.after, 'shot'))
    shots = [0]
    channel = next(iter(host.channels))

    def run(action: str) -> None:
        if action == 'shot':
            shots[0] += 1
            path = (
                out
                if len([s for s in steps if s[1] == 'shot']) == 1
                else out.with_name(f'{out.stem}-{shots[0]}{out.suffix}')
            )
            window.grab().save(str(path))
            print(f'截图：{path}')
        elif action == 'drop':
            host.simulate_loss(channel, 3.0)
        elif action.startswith('view='):
            window.set_view(action[5:])
        else:
            host.command(channel, action)

    for at, action in steps:
        QTimer.singleShot(round(at * 1000), lambda action=action: run(action))
    QTimer.singleShot(round(max(at for at, _ in steps) * 1000) + 300, app.quit)
    app.aboutToQuit.connect(window.shutdown)
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())

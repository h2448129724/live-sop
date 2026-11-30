"""列出这台电脑能枚举到的海康相机（序列号、型号、IP），配置里写 ``hik:序列号`` 用。

    python scripts/list_hik_cameras.py

需要这台电脑装了海康 MVS 运行时。相机被 MVS 客户端打开时也能枚举到，但 live-sop 打不开它（独占）。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from livesop.core.hik import load_sdk  # noqa: E402
from livesop.core.sources import SourceError  # noqa: E402


def main() -> int:
    try:
        devices = load_sdk().enumerate_devices()
    except SourceError as error:
        print(error, file=sys.stderr)
        return 1
    if not devices:
        print('没有枚举到任何海康相机：检查网线 / USB 线、供电，GigE 相机检查网卡是否启用。')
        return 1
    print(f'枚举到 {len(devices)} 台海康相机：')
    for device in devices:
        where = device['ip'] or 'USB3'
        name = f'  名称 {device["name"]}' if device['name'] else ''
        print(f'  hik:{device["serial"]}    {device["model"]}  {where}{name}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

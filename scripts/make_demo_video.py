"""生成一段演示视频（合成画面录成 MP4），用来测试“本地视频循环播放”这条路：

    python scripts/make_demo_video.py                 # → samples/demo.mp4，60 秒
    python scripts/make_demo_video.py --seconds 120 --out samples/long.mp4

然后在调试栏里切到 ``file:samples/demo.mp4``，或者在配置里把 ``source`` 写成它。视频不进仓库（``samples/`` 已忽略）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    import cv2

    from livesop.core.sources import SyntheticSource

    parser = argparse.ArgumentParser()
    parser.add_argument('--seconds', type=float, default=60.0)
    parser.add_argument('--fps', type=float, default=30.0)
    parser.add_argument('--out', default=str(ROOT / 'samples' / 'demo.mp4'))
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    source = SyntheticSource(fps=args.fps)
    source.open()
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (source.width, source.height))
    if not writer.isOpened():
        print(f'写不了视频：{out}', file=sys.stderr)
        return 1
    total = round(args.seconds * args.fps)
    for _ in range(total):
        writer.write(source.read())
    writer.release()
    source.close()
    print(f'已生成 {out}（{total} 帧，{args.seconds:g} 秒）')
    return 0


if __name__ == '__main__':
    sys.exit(main())

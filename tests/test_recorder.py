"""双路异步录像测试：原始视频、预测后视频、同时录制、热切换、分辨率切段、宿主端到端。"""

from __future__ import annotations

import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from livesop.core.config import load_config
from livesop.core.engine import EngineResult, Indicator
from livesop.core.host import LiveHost
from livesop.core.overlay import Box
from livesop.core.recorder import ChannelRecorder, RecordingSettings
from livesop.core.sop import SopView, StepState, StepView
from livesop.core.sources import FramePacket

ROOT = Path(__file__).resolve().parents[1]


def wait_until(predicate, timeout_s=5.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def make_packet(seq: int, *, width: int = 160, height: int = 120, fill: int = 20, source: str = 'cam') -> FramePacket:
    image = np.full((height, width, 3), fill, np.uint8)
    return FramePacket(seq, image, time.monotonic(), datetime.now().astimezone(), source)


def make_result(seq: int) -> EngineResult:
    step = StepView('eject', '出片', StepState.RUNNING, 1.0, 10.0)
    sop = SopView((step,), 1, 1.0, 0, False, None, 3, 1)
    return EngineResult(
        frame_seq=seq,
        sop=sop,
        overlays=(Box(0.1, 0.2, 0.4, 0.6, '1', 'ok'),),
        hud=(('有片', '1 / 8'),),
        indicators=(Indicator('1', 'ok', '0.95'), Indicator('2', 'neutral', '0.02')),
    )


def count_video_frames(path: Path) -> tuple[int, np.ndarray | None]:
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened(), f'打不开录像文件 {path}'
    count = 0
    first = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if first is None:
            first = frame
        count += 1
    cap.release()
    return count, first


def test_recorder_off_by_default_creates_nothing(tmp_path):
    rec = ChannelRecorder('main', RecordingSettings(tmp_path / 'rec'))
    for i in range(1, 5):
        pkt = make_packet(i)
        rec.submit_raw(pkt)
        rec.submit_predicted(pkt, make_result(i))
    rec.close()
    assert not (tmp_path / 'rec').exists()
    st = rec.status()
    assert not st.any_enabled and st.raw.frames == 0 and st.predicted.frames == 0


def test_recorder_writes_raw_and_predicted_independently(tmp_path):
    rec_dir = tmp_path / 'rec'
    rec = ChannelRecorder(
        'main',
        RecordingSettings(rec_dir, record_raw=True, record_predicted=True, fps=15.0, segment_minutes=30.0),
    )
    try:
        for i in range(1, 9):
            pkt = make_packet(i, fill=10)
            rec.submit_raw(pkt)
            rec.submit_predicted(pkt, make_result(i))
        assert wait_until(lambda: rec.status().raw.frames == 8 and rec.status().predicted.frames == 8)
    finally:
        rec.close()

    raw_files = list(rec_dir.rglob('*_raw_*'))
    pred_files = list(rec_dir.rglob('*_pred_*'))
    assert len(raw_files) == 1 and len(pred_files) == 1

    raw_count, raw_first = count_video_frames(raw_files[0])
    pred_count, pred_first = count_video_frames(pred_files[0])
    assert raw_count == 8 and pred_count == 8
    assert raw_first is not None and pred_first is not None
    # 预测图画了亮绿框与状态栏，平均像素和最大亮度明显高于纯暗原图
    assert int(pred_first.max()) > int(raw_first.max()) + 40


def test_recorder_runtime_toggle_and_resolution_rotation(tmp_path):
    rec_dir = tmp_path / 'rec'
    rec = ChannelRecorder('cam1', RecordingSettings(rec_dir, record_raw=True, record_predicted=False, fps=10.0))
    try:
        for i in range(1, 5):
            rec.submit_raw(make_packet(i, width=160, height=120, source='srcA'))
        assert wait_until(lambda: rec.status().raw.frames == 4)

        # 分辨率变化 → 自动切新段
        for i in range(5, 9):
            rec.submit_raw(make_packet(i, width=320, height=180, source='srcA'))
        assert wait_until(lambda: rec.status().raw.frames == 8 and rec.status().raw.segments == 2)

        # 运行中关闭原始录像、开启预测录像
        rec.configure(RecordingSettings(rec_dir, record_raw=False, record_predicted=True, fps=10.0))
        assert not rec.status().raw.enabled and rec.status().predicted.enabled
        for i in range(9, 13):
            pkt = make_packet(i, width=320, height=180, source='srcA')
            rec.submit_raw(pkt)
            rec.submit_predicted(pkt, make_result(i))
        assert wait_until(lambda: rec.status().predicted.frames == 4)
        assert rec.status().raw.frames == 8
    finally:
        rec.close()

    raw_files = sorted(rec_dir.rglob('*_raw_*'))
    pred_files = sorted(rec_dir.rglob('*_pred_*'))
    assert len(raw_files) == 2
    assert len(pred_files) == 1
    assert count_video_frames(raw_files[0])[0] == 4
    assert count_video_frames(raw_files[1])[0] == 4
    assert count_video_frames(pred_files[0])[0] == 4


def test_host_end_to_end_recording(tmp_path):
    config = load_config(ROOT / 'configs' / 'demo.yaml')
    rec_dir = tmp_path / 'recordings'
    config = replace(
        config,
        alarms=replace(config.alarms, directory=tmp_path / 'alarms'),
        recording=RecordingSettings(rec_dir, record_raw=False, record_predicted=False, fps=15.0),
    )
    host = LiveHost(config)
    host.start()
    try:
        assert wait_until(lambda: host.frame('main') is not None and host.result('main') is not None)
        host.update_recording(RecordingSettings(rec_dir, record_raw=True, record_predicted=True, fps=15.0))
        assert wait_until(
            lambda: (
                host.channel_view('main')['recording']['raw']['frames'] >= 5
                and host.channel_view('main')['recording']['predicted']['frames'] >= 5
            )
        )
    finally:
        assert host.shutdown(5.0)

    raw_files = list(rec_dir.rglob('*_raw_*'))
    pred_files = list(rec_dir.rglob('*_pred_*'))
    assert raw_files and pred_files
    assert count_video_frames(raw_files[0])[0] >= 5
    assert count_video_frames(pred_files[0])[0] >= 5

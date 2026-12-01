import cv2
import numpy as np
import pytest

from livesop.core.sources import (
    FileLoopSource,
    RtspSource,
    SourceError,
    SourceLost,
    SyntheticSource,
    UsbSource,
    describe_source,
    mask_url,
    menu_label,
    parse_source,
)


def test_mask_url_hides_credentials():
    assert mask_url('rtsp://admin:p@ss@10.0.0.2:554/s') == 'rtsp://***@10.0.0.2:554/s'
    assert mask_url('rtsp://10.0.0.2/s') == 'rtsp://10.0.0.2/s'


def test_parse_source_variants(tmp_path):
    assert isinstance(parse_source('synthetic:'), SyntheticSource)
    synthetic = parse_source('synthetic:seed=3,fps=15')
    assert synthetic.seed == 3 and synthetic.nominal_fps == 15
    file_source = parse_source('file:samples/a.mp4', base_dir=tmp_path)
    assert isinstance(file_source, FileLoopSource) and file_source.path == tmp_path / 'samples' / 'a.mp4'
    usb = parse_source('usb:1,width=1280,height=720')
    assert isinstance(usb, UsbSource) and (usb.index, usb.width, usb.height) == (1, 1280, 720)
    rtsp = parse_source('rtsp://u:p@host/stream')
    assert isinstance(rtsp, RtspSource) and 'u:p' not in rtsp.label


@pytest.mark.parametrize('spec', ['', 'camera:1', 'usb:abc', 'usb:0,width', 'synthetic:fps=x'])
def test_parse_source_rejects_bad_specs(spec):
    with pytest.raises(SourceError):
        parse_source(spec)


def test_describe_source_never_leaks_password():
    assert 'secret' not in describe_source('rtsp://admin:secret@host/x')
    assert 'secret' not in describe_source('weird://admin:secret@host/x')


def test_menu_label_names_rtsp_without_password():
    label = menu_label('rtsp://admin:p.ass@192.168.1.64:554/Streaming/Channels/101')
    assert label.startswith('实时监控 · 192.168.1.64')
    assert 'admin' not in label and 'p.ass' not in label
    assert menu_label('file:a.mp4', '录像 · 48秒') == '录像 · 48秒'


def test_synthetic_source_produces_bgr_frames():
    source = SyntheticSource(width=320, height=180)
    with pytest.raises(SourceLost):
        source.read()
    source.open()
    first, second = source.read(), source.read()
    assert first.shape == (180, 320, 3) and first.dtype == np.uint8
    assert not np.array_equal(first, second)
    source.close()


def test_file_source_loops(tmp_path):
    path = tmp_path / 'clip.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 48))
    for value in (0, 80, 160):
        writer.write(np.full((48, 64, 3), value, np.uint8))
    writer.release()
    source = FileLoopSource(path)
    source.open()
    assert source.nominal_fps == pytest.approx(10)
    frames = [source.read() for _ in range(7)]  # 3 帧的片子读 7 次：播完从头再来
    assert all(frame.shape == (48, 64, 3) for frame in frames)
    source.close()


def test_file_source_missing_file_is_source_error(tmp_path):
    with pytest.raises(SourceError, match='不存在'):
        FileLoopSource(tmp_path / 'none.mp4').open()

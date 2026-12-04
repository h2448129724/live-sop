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


def test_rtsp_url_build_and_parse_special_chars():
    from livesop.core.sources import RtspOptions, _ffmpeg_capture_options, build_rtsp_url, parse_rtsp_url

    url = build_rtsp_url('192.168.1.64', port=554, path='/Streaming/Channels/102', user='admin', password='p@ss:1#2%')
    assert 'p%40ss%3A1%232%25' in url
    assert 'p@ss' not in mask_url(url)

    parts = parse_rtsp_url(url)
    assert (parts.host, parts.port, parts.path, parts.user, parts.password) == (
        '192.168.1.64',
        554,
        '/Streaming/Channels/102',
        'admin',
        'p@ss:1#2%',
    )

    # 兼容直接写的未转义 @ 密码
    raw_parts = parse_rtsp_url('rtsp://admin:a@b@10.0.0.5:8554/live')
    assert (raw_parts.host, raw_parts.port, raw_parts.user, raw_parts.password, raw_parts.path) == (
        '10.0.0.5',
        8554,
        'admin',
        'a@b',
        '/live',
    )

    opts = RtspOptions(transport='auto', open_timeout_ms=3000, read_timeout_ms=4000, low_latency=True, buffer_size=1)
    src = parse_source('rtsp://u:p@127.0.0.1/s', rtsp_options=opts)
    assert isinstance(src, RtspSource) and src.options == opts
    ff_tcp = _ffmpeg_capture_options('tcp', opts)
    assert 'rtsp_transport;tcp' in ff_tcp and 'fflags;nobuffer' in ff_tcp and 'stimeout;3000000' in ff_tcp


def test_diagnose_rtsp_detects_auth_404_and_refused():
    import socket
    import threading

    from livesop.core.sources import diagnose_rtsp

    def serve_once(reply: bytes) -> tuple[int, threading.Thread]:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(('127.0.0.1', 0))
        port = srv.getsockname()[1]
        srv.listen(1)

        def worker():
            try:
                srv.settimeout(3.0)
                conn, _ = srv.accept()
                conn.recv(1024)
                conn.sendall(reply)
                conn.close()
            finally:
                srv.close()

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        return port, t

    port401, t1 = serve_once(b'RTSP/1.0 401 Unauthorized\r\nCSeq: 1\r\n\r\n')
    reason401 = diagnose_rtsp(f'rtsp://admin:bad@127.0.0.1:{port401}/Streaming/Channels/102', timeout_s=2.0)
    t1.join(2.0)
    assert reason401 and '401' in reason401

    port404, t2 = serve_once(b'RTSP/1.0 404 Not Found\r\nCSeq: 1\r\n\r\n')
    reason404 = diagnose_rtsp(f'rtsp://admin:ok@127.0.0.1:{port404}/badpath', timeout_s=2.0)
    t2.join(2.0)
    assert reason404 and '404' in reason404

    # 关闭的本地端口 → 拒绝连接
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(('127.0.0.1', 0))
    closed_port = s.getsockname()[1]
    s.close()
    reason_refused = diagnose_rtsp(f'rtsp://127.0.0.1:{closed_port}/s', timeout_s=1.0)
    assert reason_refused and ('拒绝连接' in reason_refused or '超时' in reason_refused)

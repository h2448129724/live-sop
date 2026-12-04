"""视频源：RTSP 摄像头、USB 相机、海康面阵相机、本地视频文件循环播放、程序合成的演示画面。

每种源只做三件事：``open`` / ``read`` / ``close``。重连、断流判断、限速都在 ``StreamReader`` 里，源本身不起线程。

源的写法（配置里的 ``source``，也是调试栏里切换时输入的字符串）：

| 写法 | 含义 |
|---|---|
| ``synthetic:`` / ``synthetic:seed=3,fps=30`` | 程序合成的工位画面（橙色手套依次经过各工位），不需要任何文件或设备 |
| ``file:samples/demo.mp4`` | 视频文件，播完从头再来；相对路径相对配置文件所在目录的上一级（仓库根） |
| ``usb:0`` / ``usb:0,width=1280,height=720,fps=30`` | USB 相机（Windows 上用 DirectShow 打开） |
| ``rtsp://user:pass@192.168.1.64:554/...`` | RTSP 摄像头（FFmpeg，走 TCP，带打开 / 读帧超时） |
| ``hik:DA1234567`` / ``hik:DA1234567,exposure_us=8000,gain=6,pixel_format=mono8`` | 海康面阵相机（MVS SDK，GigE / USB3），按序列号打开、连续取流（见 ``hik.py``） |
"""

from __future__ import annotations

import math
import os
import re
import socket
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol
from urllib.parse import quote, unquote, urlsplit

import cv2
import numpy as np

RTSP_TRANSPORTS = ('tcp', 'udp', 'auto')

#: 常见网络摄像机 RTSP 路径模板：(显示名, 路径)
RTSP_PRESET_PATHS: tuple[tuple[str, str], ...] = (
    ('海康 · 子码流 (推荐，低延迟)', '/Streaming/Channels/102'),
    ('海康 · 主码流 (高清)', '/Streaming/Channels/101'),
    ('大华 · 子码流', '/cam/realmonitor?channel=1&subtype=1'),
    ('大华 · 主码流', '/cam/realmonitor?channel=1&subtype=0'),
    ('宇视 · 子码流', '/media/video2'),
    ('宇视 · 主码流', '/media/video1'),
    ('根路径 /', '/'),
)

_FFMPEG_OPEN_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class RtspOptions:
    """RTSP 拉流参数：传输协议、超时、低延迟缓冲。"""

    transport: str = 'tcp'  # 'tcp' | 'udp' | 'auto'
    open_timeout_ms: int = 5000
    read_timeout_ms: int = 5000
    low_latency: bool = True
    buffer_size: int = 1

    def __post_init__(self) -> None:
        transport = (self.transport or 'tcp').strip().lower()
        if transport not in RTSP_TRANSPORTS:
            raise ValueError(f'RTSP transport 应为 {RTSP_TRANSPORTS} 之一，实际为 {self.transport!r}')
        object.__setattr__(self, 'transport', transport)
        object.__setattr__(self, 'open_timeout_ms', max(500, int(self.open_timeout_ms)))
        object.__setattr__(self, 'read_timeout_ms', max(500, int(self.read_timeout_ms)))
        object.__setattr__(self, 'low_latency', bool(self.low_latency))
        object.__setattr__(self, 'buffer_size', max(1, min(10, int(self.buffer_size))))


@dataclass(frozen=True, slots=True)
class RtspUrlParts:
    scheme: str = 'rtsp'
    host: str = ''
    port: int = 554
    path: str = '/Streaming/Channels/102'
    user: str = ''
    password: str = ''


@dataclass(frozen=True, slots=True)
class RtspProbeResult:
    ok: bool
    message: str
    width: int = 0
    height: int = 0
    fps: float = 0.0
    latency_ms: float = 0.0
    transport: str = ''


class SourceError(Exception):
    """打不开视频源（说明是中文，可以直接显示给操作员）。"""


class SourceLost(Exception):
    """已经打开的视频源断了（读不到帧、设备拔掉、网络断开）。"""


@dataclass(frozen=True, slots=True)
class FramePacket:
    """一帧。``image`` 是 BGR uint8 ``(H, W, 3)``，拿到的一方只读，不改。"""

    seq: int
    image: np.ndarray
    captured_at: float  # time.monotonic()
    wall_time: datetime
    source: str  # 源的显示名（不含账号密码）

    @property
    def size(self) -> tuple[int, int]:
        height, width = self.image.shape[:2]
        return width, height


class FrameSource(Protocol):
    #: 显示名（不含账号密码）。
    label: str
    #: 文件 / 合成源按这个帧率限速回放；相机自己出帧的是 ``None``。
    nominal_fps: float | None

    def open(self) -> None: ...

    def read(self) -> np.ndarray | None: ...

    def close(self) -> None: ...


def mask_url(url: str) -> str:
    """去掉地址里的账号密码：``rtsp://admin:123@host`` → ``rtsp://***@host``。"""

    # 账号密码到主机前最后一个 @ 为止（密码里可能也有 @）。
    return re.sub(r'//[^/]*@', '//***@', url)


def build_rtsp_url(
    host: str,
    *,
    port: int = 554,
    path: str = '/Streaming/Channels/102',
    user: str = '',
    password: str = '',
    scheme: str = 'rtsp',
) -> str:
    """把 IP / 端口 / 路径 / 账号密码拼成 RTSP 地址（自动转义密码里的 ``@``、``:``、``#`` 等特殊字符）。"""

    host = host.strip()
    if not host:
        raise SourceError('摄像机 IP 或主机名不能为空')
    scheme = (scheme or 'rtsp').strip().lower()
    if scheme not in ('rtsp', 'rtsps'):
        scheme = 'rtsp'
    clean_path = (path or '/').strip()
    if not clean_path.startswith('/'):
        clean_path = '/' + clean_path
    auth = ''
    if user or password:
        u = quote(user, safe='')
        p = quote(password, safe='')
        auth = f'{u}:{p}@' if password else f'{u}@'
    host_part = f'[{host}]' if ':' in host and not host.startswith('[') else host
    port_part = f':{int(port)}' if port and int(port) > 0 else ''
    return f'{scheme}://{auth}{host_part}{port_part}{clean_path}'


def parse_rtsp_url(url: str) -> RtspUrlParts:
    """把 RTSP 地址拆成结构体（兼容密码里没转义的 ``@``）。"""

    text = (url or '').strip()
    if '://' not in text:
        return RtspUrlParts(host=text)
    scheme, rest = text.split('://', 1)
    scheme = scheme.lower() if scheme.lower() in ('rtsp', 'rtsps') else 'rtsp'
    authority, sep, tail = rest.partition('/')
    path = '/' + tail if sep else '/'
    user, password = '', ''
    host_port = authority
    if '@' in authority:
        userinfo, host_port = authority.rsplit('@', 1)
        if ':' in userinfo:
            raw_u, raw_p = userinfo.split(':', 1)
            user, password = unquote(raw_u), unquote(raw_p)
        else:
            user = unquote(userinfo)
    host = host_port
    port = 554
    if host_port.startswith('['):
        end = host_port.find(']')
        if end > 0:
            host = host_port[1:end]
            after = host_port[end + 1 :]
            if after.startswith(':') and after[1:].isdigit():
                port = int(after[1:])
    elif ':' in host_port:
        h, p = host_port.rsplit(':', 1)
        if p.isdigit():
            host, port = h, int(p)
    return RtspUrlParts(scheme=scheme, host=host, port=port, path=path, user=user, password=password)


def _rtsp_host_port(url: str) -> tuple[str, int]:
    parts = parse_rtsp_url(url)
    if parts.host:
        return parts.host, parts.port
    parsed = urlsplit(url)
    return parsed.hostname or '', parsed.port or 554


def diagnose_rtsp(url: str, *, timeout_s: float = 2.0) -> str | None:
    """快速用纯 socket 探测 RTSP 连通性与状态码，给出具体失败原因；正常或无法判断时返回 ``None``。"""

    if not url.lower().startswith('rtsp://'):
        return None
    parts = parse_rtsp_url(url)
    if not parts.host:
        return '地址缺少主机或 IP'
    sock: socket.socket | None = None
    try:
        sock = socket.create_connection((parts.host, parts.port), timeout=timeout_s)
    except TimeoutError:
        return f'连接 {parts.host}:{parts.port} 超时（设备未开机、IP 不对或不在同一网段）'
    except ConnectionRefusedError:
        return f'{parts.host}:{parts.port} 拒绝连接（RTSP 服务未开启或端口不对）'
    except socket.gaierror:
        return f'找不到主机 {parts.host}（地址拼写有误）'
    except OSError as error:
        return f'网络不可达 {parts.host}:{parts.port}（{error}）'
    try:
        sock.settimeout(timeout_s)
        clean_url = f'rtsp://{parts.host}:{parts.port}{parts.path}'
        request = f'DESCRIBE {clean_url} RTSP/1.0\r\nCSeq: 1\r\nAccept: application/sdp\r\n\r\n'
        sock.sendall(request.encode('ascii', 'ignore'))
        reply = sock.recv(1024).decode('latin1', 'ignore')
        first_line = reply.splitlines()[0] if reply else ''
        if ' 401 ' in first_line:
            return '认证失败（401）：用户名或密码错误'
        if ' 403 ' in first_line:
            return '拒绝访问（403）：账号权限不足'
        if ' 404 ' in first_line:
            return f'通道路径不存在（404）：请检查路径 {parts.path}'
        if ' 454 ' in first_line or ' 461 ' in first_line:
            return f'摄像机不支持当前传输模式（{first_line.strip()}），可尝试在设置里切换 TCP / UDP'
    except OSError:
        return None
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
    return None


def _as_bgr(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame


class FileLoopSource:
    """视频文件，播完从头再来（开发期测试用）。"""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.label = f'文件 · {self.path.name}'
        self.nominal_fps: float | None = 25.0
        self._capture: cv2.VideoCapture | None = None

    def open(self) -> None:
        if not self.path.is_file():
            raise SourceError(f'视频文件不存在：{self.path}')
        capture = cv2.VideoCapture(str(self.path))
        if not capture.isOpened():
            raise SourceError(f'打不开视频文件：{self.path}（格式不支持或文件损坏）')
        fps = capture.get(cv2.CAP_PROP_FPS)
        self.nominal_fps = fps if fps and 1 <= fps <= 240 else 25.0
        self._capture = capture

    def read(self) -> np.ndarray | None:
        capture = self._capture
        if capture is None:
            raise SourceLost('视频文件没有打开')
        ok, frame = capture.read()
        if not ok:
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = capture.read()
            if not ok:
                raise SourceLost(f'视频文件读不出帧：{self.path.name}')
        return _as_bgr(frame)

    def close(self) -> None:
        capture, self._capture = self._capture, None
        if capture is not None:
            capture.release()


class UsbSource:
    """USB 相机。Windows 上用 DirectShow（MSMF 打开很慢）。"""

    def __init__(self, index: int, *, width: int | None = None, height: int | None = None, fps: float | None = None):
        self.index = index
        self.width, self.height, self.fps = width, height, fps
        self.label = f'USB · {index}'
        self.nominal_fps: float | None = None
        self._capture: cv2.VideoCapture | None = None

    def open(self) -> None:
        backend = cv2.CAP_DSHOW if sys.platform == 'win32' else cv2.CAP_ANY
        capture = cv2.VideoCapture(self.index, backend)
        if not capture.isOpened():
            capture.release()
            raise SourceError(f'打不开 USB 相机 {self.index}（没插好、被别的程序占用或序号不对）')
        if self.width:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height:
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if self.fps:
            capture.set(cv2.CAP_PROP_FPS, self.fps)
        self._capture = capture

    def read(self) -> np.ndarray | None:
        capture = self._capture
        if capture is None:
            raise SourceLost('USB 相机没有打开')
        ok, frame = capture.read()
        if not ok:
            raise SourceLost(f'USB 相机 {self.index} 读不到帧（可能被拔掉）')
        return _as_bgr(frame)

    def close(self) -> None:
        capture, self._capture = self._capture, None
        if capture is not None:
            capture.release()


def _ffmpeg_capture_options(transport: str, options: RtspOptions) -> str:
    pairs = [
        f'rtsp_transport;{transport}',
        f'stimeout;{options.open_timeout_ms * 1000}',
    ]
    if options.low_latency:
        pairs.extend(
            [
                'fflags;nobuffer',
                'flags;low_delay',
                'max_delay;500000',
                'analyzeduration;1000000',
                'probesize;1000000',
            ]
        )
        if transport == 'tcp':
            pairs.append('reorder_queue_size;0')
    return '|'.join(pairs)


class RtspSource:
    """RTSP 摄像头：FFmpeg 后端，支持 TCP/UDP/自动回退、低延迟缓冲、超时控制与失败诊断。"""

    def __init__(
        self,
        url: str,
        *,
        open_timeout_ms: int | None = None,
        read_timeout_ms: int | None = None,
        options: RtspOptions | None = None,
    ) -> None:
        base = options or RtspOptions()
        self.options = RtspOptions(
            transport=base.transport,
            open_timeout_ms=base.open_timeout_ms if open_timeout_ms is None else open_timeout_ms,
            read_timeout_ms=base.read_timeout_ms if read_timeout_ms is None else read_timeout_ms,
            low_latency=base.low_latency,
            buffer_size=base.buffer_size,
        )
        self.url = url
        self.label = f'RTSP · {mask_url(url)}'
        self.nominal_fps: float | None = None
        self.open_timeout_ms = self.options.open_timeout_ms
        self.read_timeout_ms = self.options.read_timeout_ms
        self.active_transport: str = ''
        self._capture: cv2.VideoCapture | None = None

    def _try_open(self, transport: str) -> cv2.VideoCapture | None:
        ffmpeg_opts = _ffmpeg_capture_options(transport, self.options)
        params = [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
            self.open_timeout_ms,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC,
            self.read_timeout_ms,
        ]
        # FFmpeg 在 open 时读环境变量：加锁并还原，避免多路同时打开时互相踩。
        with _FFMPEG_OPEN_LOCK:
            previous = os.environ.get('OPENCV_FFMPEG_CAPTURE_OPTIONS')
            os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = ffmpeg_opts
            try:
                capture = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, params)
            finally:
                if previous is None:
                    os.environ.pop('OPENCV_FFMPEG_CAPTURE_OPTIONS', None)
                else:
                    os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = previous
        if not capture.isOpened():
            capture.release()
            return None
        capture.set(cv2.CAP_PROP_BUFFERSIZE, self.options.buffer_size)
        return capture

    def open(self) -> None:
        transports = ('tcp', 'udp') if self.options.transport == 'auto' else (self.options.transport,)
        for index, transport in enumerate(transports):
            capture = self._try_open(transport)
            if capture is not None:
                self._capture = capture
                self.active_transport = transport
                return
            # 自动模式：如果诊断出网络不通 / 401 / 404，换 UDP 也没用，直接报错更快。
            if index == 0 and len(transports) > 1:
                reason = diagnose_rtsp(self.url, timeout_s=min(2.0, self.open_timeout_ms / 1000.0))
                if reason is not None and any(
                    tag in reason for tag in ('超时', '拒绝连接', '不可达', '找不到主机', '401', '403', '404')
                ):
                    raise SourceError(f'连不上摄像头：{mask_url(self.url)}（{reason}）')
        reason = diagnose_rtsp(self.url, timeout_s=min(2.0, self.open_timeout_ms / 1000.0))
        detail = reason or '网络不通、地址或账号密码不对'
        raise SourceError(f'连不上摄像头：{mask_url(self.url)}（{detail}）')

    def read(self) -> np.ndarray | None:
        capture = self._capture
        if capture is None:
            raise SourceLost('摄像头没有连接')
        started = time.monotonic()
        ok, frame = capture.read()
        if not ok or frame is None or frame.size == 0:
            # 极快失败（<200ms）可能是单帧解码抖动，立即重试一次再判断流。
            if time.monotonic() - started < 0.2:
                ok, frame = capture.read()
            if not ok or frame is None or frame.size == 0:
                raise SourceLost(f'摄像头断流：{mask_url(self.url)}')
        return _as_bgr(frame)

    def close(self) -> None:
        capture, self._capture = self._capture, None
        if capture is not None:
            capture.release()


def probe_rtsp(url: str, *, options: RtspOptions | None = None) -> RtspProbeResult:
    """测试 RTSP 连通性：尝试打开并读出一帧，返回分辨率、帧率与延迟，或中文失败诊断。"""

    started = time.monotonic()
    source = RtspSource(url, options=options)
    try:
        source.open()
        frame = source.read()
        if frame is None:
            return RtspProbeResult(False, '已连接但未读到画面')
        height, width = frame.shape[:2]
        fps = 0.0
        if source._capture is not None:
            raw_fps = source._capture.get(cv2.CAP_PROP_FPS)
            if raw_fps and 1 <= raw_fps <= 240:
                fps = float(raw_fps)
        latency_ms = (time.monotonic() - started) * 1000.0
        proto = (source.active_transport or source.options.transport).upper()
        fps_text = f' · {fps:.0f} FPS' if fps else ''
        return RtspProbeResult(
            True,
            f'连接成功（{width}×{height}{fps_text} · {proto} · {latency_ms:.0f} ms）',
            width=width,
            height=height,
            fps=fps,
            latency_ms=latency_ms,
            transport=source.active_transport,
        )
    except (SourceError, SourceLost) as error:
        return RtspProbeResult(False, str(error))
    except Exception as error:  # noqa: BLE001
        return RtspProbeResult(False, f'测试连接出错：{error}')
    finally:
        source.close()


# ---------------------------------------------------------------------- 合成的演示画面

#: 合成画面里各工位的位置（归一化坐标 ``(x0, y0, x1, y1)``），演示配置的 ROI 与它一一对应。
SYNTHETIC_STATIONS: tuple[tuple[str, tuple[float, float, float, float]], ...] = (
    ('PICK', (0.06, 0.24, 0.30, 0.60)),
    ('PLACE', (0.38, 0.22, 0.62, 0.62)),
    ('FASTEN', (0.70, 0.20, 0.94, 0.54)),
    ('LABEL', (0.70, 0.62, 0.94, 0.90)),
    ('CHECK', (0.38, 0.68, 0.62, 0.92)),
)
#: 手套的颜色（BGR，橙色）：Mock 引擎按这个颜色找手。
GLOVE_BGR = (30, 120, 255)
_HOME = (0.50, 1.02)


def synthetic_hand_position(t: float, *, dwell_s: float = 2.4, transit_s: float = 0.9, home_s: float = 1.5):
    """合成画面里手在 ``t`` 秒时的位置（归一化坐标）：依次在每个工位停 ``dwell_s`` 秒，最后回到下方歇一会儿。"""

    stops = [((x0 + x1) / 2, (y0 + y1) / 2) for _name, (x0, y0, x1, y1) in SYNTHETIC_STATIONS]
    legs = [(stop, dwell_s) for stop in stops] + [(_HOME, home_s)]
    period = sum(transit_s + hold for _stop, hold in legs)
    t = t % period
    previous = _HOME
    for stop, hold in legs:
        if t < transit_s:
            k = 0.5 - 0.5 * math.cos(math.pi * t / transit_s)
            return previous[0] + (stop[0] - previous[0]) * k, previous[1] + (stop[1] - previous[1]) * k
        t -= transit_s
        if t < hold:
            wobble = 0.006 * math.sin(t * 7.0)
            return stop[0] + wobble, stop[1] + wobble * 0.6
        t -= hold
        previous = stop
    return _HOME


class SyntheticSource:
    """程序合成的工位画面：工作台、五个工位、一只橙色手套依次经过各工位，左上角带时间与帧号。"""

    def __init__(self, *, seed: int = 0, fps: float = 30.0, width: int = 1280, height: int = 720) -> None:
        self.seed = seed
        self.width, self.height = width, height
        self.nominal_fps: float | None = fps
        self.label = '合成画面' if not seed else f'合成画面 · {seed}'
        self._background: np.ndarray | None = None
        self._index = 0
        self._opened = False

    def _draw_background(self) -> np.ndarray:
        w, h = self.width, self.height
        image = np.full((h, w, 3), (38, 36, 34), np.uint8)
        cv2.rectangle(image, (int(0.02 * w), int(0.14 * h)), (int(0.98 * w), int(0.97 * h)), (66, 64, 60), -1)
        for name, (x0, y0, x1, y1) in SYNTHETIC_STATIONS:
            p0, p1 = (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h))
            cv2.rectangle(image, p0, p1, (92, 90, 86), -1)
            cv2.rectangle(image, p0, p1, (128, 126, 120), 2)
            cv2.putText(
                image, name, (p0[0] + 8, p1[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 148, 142), 1, cv2.LINE_AA
            )
        return image

    def open(self) -> None:
        self._background = self._draw_background()
        self._index = 0
        self._opened = True

    def read(self) -> np.ndarray | None:
        if not self._opened or self._background is None:
            raise SourceLost('合成画面没有打开')
        w, h = self.width, self.height
        fps = self.nominal_fps or 30.0
        t = self._index / fps + self.seed * 1.7
        image = self._background.copy()
        x, y = synthetic_hand_position(t)
        center = (int(x * w), int(y * h))
        cv2.line(image, (int(0.5 * w), h), center, (120, 96, 70), int(0.035 * h), cv2.LINE_AA)  # 蓝灰色袖子
        cv2.circle(image, center, int(0.045 * h), GLOVE_BGR, -1, cv2.LINE_AA)
        stamp = f'CAM-{self.seed:02d}  {datetime.now():%Y-%m-%d %H:%M:%S}  #{self._index}'
        cv2.putText(image, stamp, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (210, 210, 210), 1, cv2.LINE_AA)
        self._index += 1
        return image

    def close(self) -> None:
        self._opened = False


# ---------------------------------------------------------------------- 解析写法


def _options(text: str) -> tuple[str, dict[str, str]]:
    """``0,width=1280,height=720`` → ``('0', {'width': '1280', 'height': '720'})``。"""

    head, *rest = [part.strip() for part in text.split(',')] if text else ['']
    options = {}
    for part in rest:
        if '=' not in part:
            raise SourceError(f'视频源参数写法不对：{part!r}（应为 名字=值）')
        key, value = part.split('=', 1)
        options[key.strip()] = value.strip()
    if '=' in head:
        key, value = head.split('=', 1)
        options[key.strip()] = value.strip()
        head = ''
    return head, options


#: ``hik:`` 写法可带的参数。
HIK_OPTIONS = frozenset({'exposure_us', 'gain', 'pixel_format', 'timeout_ms'})


def _number(options: dict[str, str], key: str, kind=int):
    if key not in options:
        return None
    try:
        return kind(options[key])
    except ValueError:
        raise SourceError(f'视频源参数 {key} 应为数字，实际为 {options[key]!r}') from None


def parse_source(
    spec: str,
    *,
    base_dir: Path | None = None,
    rtsp_options: RtspOptions | None = None,
) -> FrameSource:
    """把配置里的写法变成一个还没打开的视频源；写法不认识时抛 ``SourceError``。"""

    spec = (spec or '').strip()
    lowered = spec.lower()
    if lowered.startswith(('rtsp://', 'rtsps://', 'http://', 'https://')):
        return RtspSource(spec, options=rtsp_options)
    if lowered.startswith('synthetic'):
        _head, options = _options(spec.partition(':')[2])
        return SyntheticSource(seed=_number(options, 'seed') or 0, fps=_number(options, 'fps', float) or 30.0)
    if lowered.startswith('file:'):
        path = Path(spec[5:].strip())
        if not path.is_absolute() and base_dir is not None:
            path = base_dir / path
        return FileLoopSource(path)
    if lowered.startswith('usb:'):
        head, options = _options(spec[4:])
        try:
            index = int(head)
        except ValueError:
            raise SourceError(f'USB 相机序号应为数字：{spec!r}') from None
        return UsbSource(
            index,
            width=_number(options, 'width'),
            height=_number(options, 'height'),
            fps=_number(options, 'fps', float),
        )
    if lowered.startswith('hik:'):
        head, options = _options(spec[4:])
        unknown = sorted(set(options) - HIK_OPTIONS)
        if unknown:
            raise SourceError(f'海康相机参数不认识：{", ".join(unknown)}（可用 {" / ".join(sorted(HIK_OPTIONS))}）')
        from .hik import HikAreaSource  # 只是类定义；SDK 到 open 时才加载

        timeout_ms = _number(options, 'timeout_ms')
        return HikAreaSource(
            head,
            exposure_us=_number(options, 'exposure_us', float),
            gain=_number(options, 'gain', float),
            pixel_format=options.get('pixel_format', 'auto'),
            timeout_ms=1000 if timeout_ms is None else timeout_ms,
        )
    raise SourceError(
        f'不认识的视频源写法：{mask_url(spec)!r}（可用 synthetic: / file:路径 / usb:序号 / rtsp://地址 / hik:序列号）'
    )


def describe_source(spec: str) -> str:
    """调试栏下拉里显示的名字（不含账号密码）。"""

    try:
        return parse_source(spec).label
    except SourceError:
        return mask_url(spec)


def menu_label(spec: str, label: str = '') -> str:
    """下拉里给人看的名字。自定义名字优先；RTSP 固定叫「实时监控」，地址里的账号密码不出现。"""

    if label.strip():
        return label.strip()
    if spec.lower().startswith(('rtsp://', 'rtsps://')):
        shown = mask_url(spec)
        host = shown.split('@')[-1]
        if '://' in host:
            host = host.split('://', 1)[1]
        return f'实时监控 · {host}'
    return describe_source(spec)


__all__ = [
    'FileLoopSource',
    'FramePacket',
    'FrameSource',
    'GLOVE_BGR',
    'RTSP_PRESET_PATHS',
    'RTSP_TRANSPORTS',
    'RtspOptions',
    'RtspProbeResult',
    'RtspSource',
    'RtspUrlParts',
    'SYNTHETIC_STATIONS',
    'SourceError',
    'SourceLost',
    'SyntheticSource',
    'UsbSource',
    'build_rtsp_url',
    'describe_source',
    'diagnose_rtsp',
    'mask_url',
    'menu_label',
    'parse_rtsp_url',
    'parse_source',
    'probe_rtsp',
    'synthetic_hand_position',
]

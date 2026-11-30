"""自动搜索相机：海康面阵相机（MVS 枚举）与局域网里的网络摄像机（ONVIF WS-Discovery + 海康 SADP）。

搜索结果是“候选视频源”：显示名 + 写法。

* 海康面阵相机：写法就是 ``hik:序列号``，选了就能连。
* 网络摄像机：只知道 IP，账号密码要人填，写法里留着 ``用户名:密码`` 占位（``needs_credentials``）。
  路径按厂家猜：海康 ``/Streaming/Channels/102``（子码流），认不出厂家的只给 ``rtsp://IP:554/``。

两种局域网发现都是往组播地址发一个 UDP 探测包、在 ``timeout_s`` 内收应答，每块网卡都发一遍
（工控机常有一块专门接相机的网卡）。海康网络摄像机默认可能没开 ONVIF，所以另发一个 SADP 探测
（海康“设备网络搜索”用的协议，报文格式来自公开资料，**未在现场验证**）。

不碰 Qt，耗时几秒：界面在工作线程里调 ``discover_all``。
"""

from __future__ import annotations

import logging
import socket
import time
import uuid
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import unquote, urlparse

from .sources import SourceError

logger = logging.getLogger(__name__)

#: RTSP 写法里等人填的账号密码占位。
CREDENTIALS_PLACEHOLDER = '用户名:密码'
HIK_RTSP_PATH = '/Streaming/Channels/102'

MULTICAST_GROUP = '239.255.255.250'
ONVIF_PORT = 3702
SADP_PORT = 37020


@dataclass(frozen=True, slots=True)
class FoundCamera:
    """一台搜到的相机。``spec`` 是视频源写法；``needs_credentials`` 时里面带着 ``用户名:密码`` 占位。"""

    spec: str
    label: str
    kind: str  # 'hik_area' / 'network'
    address: str = ''
    needs_credentials: bool = False


@dataclass(slots=True)
class DiscoveryReport:
    cameras: list[FoundCamera] = field(default_factory=list)
    #: 搜索中碰到的问题（没装 MVS、网卡发不出组播……），给人看的中文。
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        area = sum(1 for camera in self.cameras if camera.kind == 'hik_area')
        network = len(self.cameras) - area
        if not self.cameras:
            text = '没有搜到相机'
        else:
            parts = []
            if area:
                parts.append(f'海康面阵相机 {area} 台')
            if network:
                parts.append(
                    f'网络摄像机 {network} 台（选中后把地址里的“{CREDENTIALS_PLACEHOLDER}”换成摄像机的账号密码）'
                )
            text = '搜到 ' + '，'.join(parts)
        return '；'.join([text, *self.notes])


# ---------------------------------------------------------------------- 海康面阵相机


def discover_hik(sdk: Any = None) -> tuple[list[FoundCamera], list[str]]:
    """经 MVS SDK 枚举 GigE / USB3 面阵相机；SDK 不可用时返回空表和原因。"""

    try:
        if sdk is None:
            from .hik import load_sdk  # noqa: PLC0415 —— 真搜时才加载厂商 SDK

            sdk = load_sdk()
        devices = sdk.enumerate_devices()
    except SourceError as error:
        return [], [f'海康面阵相机没搜：{error}']
    found = []
    for device in devices:
        serial = device.get('serial') or ''
        if not serial:
            continue
        model = device.get('model') or '?'
        where = device.get('ip') or 'USB3'
        if str(model).upper().startswith('MV-CL'):
            continue  # 线扫相机不能当视频源
        found.append(FoundCamera(f'hik:{serial}', f'海康 · {serial} · {model} · {where}', 'hik_area', where))
    return found, []


# ---------------------------------------------------------------------- 局域网探测


def onvif_probe() -> bytes:
    message_id = uuid.uuid4()
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<e:Envelope xmlns:e="http://www.w3.org/2003/05/soap-envelope"'
        ' xmlns:w="http://schemas.xmlsoap.org/ws/2004/08/addressing"'
        ' xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery"'
        ' xmlns:dn="http://www.onvif.org/ver10/network/wsdl">'
        f'<e:Header><w:MessageID>uuid:{message_id}</w:MessageID>'
        '<w:To>urn:schemas-xmlsoap-org:ws:2005:04:discovery</w:To>'
        '<w:Action>http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</w:Action></e:Header>'
        '<e:Body><d:Probe><d:Types>dn:NetworkVideoTransmitter</d:Types></d:Probe></e:Body></e:Envelope>'
    ).encode()


def sadp_probe() -> bytes:
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        f'<Probe><Uuid>{str(uuid.uuid4()).upper()}</Uuid><Types>inquiry</Types></Probe>'
    ).encode()


def _local_name(tag: str) -> str:
    return tag.rsplit('}', 1)[-1]


def _first_text(root: ET.Element, name: str) -> str:
    for element in root.iter():
        if _local_name(element.tag) == name and element.text:
            return element.text.strip()
    return ''


def _is_ipv4(text: str) -> bool:
    try:
        socket.inet_aton(text)
    except OSError:
        return False
    return text.count('.') == 3


def _rtsp_template(ip: str, hikvision: bool) -> str:
    path = HIK_RTSP_PATH if hikvision else '/'
    return f'rtsp://{CREDENTIALS_PLACEHOLDER}@{ip}:554{path}'


def parse_onvif_reply(data: bytes, sender_ip: str = '') -> FoundCamera | None:
    """一条 WS-Discovery ProbeMatch → 候选；不是 ProbeMatch 或解析不了返回 ``None``。"""

    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return None
    if not any(_local_name(element.tag) == 'ProbeMatch' for element in root.iter()):
        return None
    ip = ''
    for address in _first_text(root, 'XAddrs').split():
        host = urlparse(address).hostname or ''
        if _is_ipv4(host):
            ip = host
            break
    ip = ip or sender_ip
    if not ip:
        return None
    scopes = {}
    for scope in _first_text(root, 'Scopes').split():
        parsed = urlparse(scope)
        if parsed.scheme == 'onvif' and parsed.netloc == 'www.onvif.org':
            key, _sep, value = parsed.path.strip('/').partition('/')
            if key and value and key not in scopes:
                scopes[key] = unquote(value)
    name = scopes.get('name', '')
    hardware = scopes.get('hardware', '')
    hikvision = any(word in f'{name} {hardware}'.upper() for word in ('HIKVISION', 'DS-'))
    title = (name if hardware in name else f'{name} {hardware}').strip() or '网络摄像机'
    return FoundCamera(_rtsp_template(ip, hikvision), f'RTSP · {ip} · {title}', 'network', ip, needs_credentials=True)


def parse_sadp_reply(data: bytes, sender_ip: str = '') -> FoundCamera | None:
    """一条海康 SADP 应答 → 候选；不是应答或解析不了返回 ``None``。"""

    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return None
    if _local_name(root.tag) != 'ProbeMatch':
        return None
    ip = _first_text(root, 'IPv4Address') or sender_ip
    if not _is_ipv4(ip):
        return None
    model = _first_text(root, 'DeviceDescription') or _first_text(root, 'DeviceType') or '海康设备'
    label = f'RTSP · {ip} · {model}'
    if _first_text(root, 'Activated').lower() == 'false':
        label += '（未激活：先用海康 SADP 工具激活、设密码）'
    return FoundCamera(_rtsp_template(ip, True), label, 'network', ip, needs_credentials=True)


def local_ipv4_addresses() -> list[str]:
    """本机各网卡的 IPv4 地址（不含 127.x）；拿不到就返回空表，按系统默认网卡发。"""

    addresses: list[str] = []
    try:
        infos = socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
    except OSError:
        infos = []
    for info in infos:
        ip = info[4][0]
        if not ip.startswith('127.') and ip not in addresses:
            addresses.append(ip)
    return addresses


def multicast_probe(
    payload: bytes,
    port: int,
    parse: Callable[[bytes, str], FoundCamera | None],
    *,
    timeout_s: float = 2.0,
    interfaces: Iterable[str] | None = None,
) -> tuple[list[FoundCamera], list[str]]:
    """往 ``MULTICAST_GROUP:port`` 从每块网卡发一次 ``payload``，在 ``timeout_s`` 内收应答、逐条 ``parse``。"""

    interfaces = list(local_ipv4_addresses() if interfaces is None else interfaces)
    notes: list[str] = []
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    except OSError as error:
        return [], [f'局域网搜索开不了 UDP：{error}']
    found: dict[str, FoundCamera] = {}
    try:
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
        sock.bind(('', 0))
        sent = 0
        for interface in interfaces or [None]:
            try:
                if interface is not None:
                    sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(interface))
                sock.sendto(payload, (MULTICAST_GROUP, port))
                sent += 1
            except OSError as error:
                logger.info('从网卡 %s 发探测包失败：%s', interface or '默认', error)
        if not sent:
            return [], ['局域网搜索发不出探测包（网卡没启用或没有 IPv4 地址）']
        sock.settimeout(0.2)
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                data, (sender, _port) = sock.recvfrom(65535)
            except TimeoutError:
                continue
            except OSError as error:  # Windows 上对端端口不可达会冒出 ConnectionResetError
                logger.debug('收探测应答出错：%s', error)
                continue
            camera = parse(data, sender)
            if camera is not None and camera.address not in found:
                found[camera.address] = camera
    finally:
        sock.close()
    return list(found.values()), notes


def discover_network(timeout_s: float = 2.0) -> tuple[list[FoundCamera], list[str]]:
    """ONVIF 与 SADP 同时探测；同一个 IP 两边都应答时留 ONVIF 那条（名字更全），SADP 的“未激活”提示保留。"""

    with ThreadPoolExecutor(2, thread_name_prefix='live-discover') as pool:
        onvif = pool.submit(multicast_probe, onvif_probe(), ONVIF_PORT, parse_onvif_reply, timeout_s=timeout_s)
        sadp = pool.submit(multicast_probe, sadp_probe(), SADP_PORT, parse_sadp_reply, timeout_s=timeout_s)
        onvif_found, onvif_notes = onvif.result()
        sadp_found, sadp_notes = sadp.result()
    merged = {camera.address: camera for camera in sadp_found}
    for camera in onvif_found:
        previous = merged.get(camera.address)
        if previous is not None and '未激活' in previous.label:
            continue
        merged[camera.address] = camera
    cameras = sorted(merged.values(), key=lambda camera: socket.inet_aton(camera.address))
    return cameras, list(dict.fromkeys(onvif_notes + sadp_notes))


def discover_all(timeout_s: float = 2.0) -> DiscoveryReport:
    """海康面阵相机与网络摄像机一起搜（并行，总共约 ``timeout_s`` 秒加 SDK 枚举的时间）。"""

    with ThreadPoolExecutor(2, thread_name_prefix='live-discover') as pool:
        hik = pool.submit(discover_hik)
        network = pool.submit(discover_network, timeout_s)
        hik_found, hik_notes = hik.result()
        network_found, network_notes = network.result()
    return DiscoveryReport(hik_found + network_found, hik_notes + network_notes)


__all__ = [
    'CREDENTIALS_PLACEHOLDER',
    'DiscoveryReport',
    'FoundCamera',
    'discover_all',
    'discover_hik',
    'discover_network',
    'multicast_probe',
    'parse_onvif_reply',
    'parse_sadp_reply',
]

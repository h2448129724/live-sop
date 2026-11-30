"""自动搜索相机：应答解析、海康枚举结果、汇总文字、调试栏的搜索按钮。"""

from __future__ import annotations

import time

import pytest

from livesop.core.discovery import (
    CREDENTIALS_PLACEHOLDER,
    DiscoveryReport,
    FoundCamera,
    discover_hik,
    discover_network,
    onvif_probe,
    parse_onvif_reply,
    parse_sadp_reply,
    sadp_probe,
)
from livesop.core.sources import SourceError, parse_source

ONVIF_MATCH = b"""<?xml version="1.0" encoding="UTF-8"?>
<env:Envelope xmlns:env="http://www.w3.org/2003/05/soap-envelope"
  xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery">
 <env:Body><d:ProbeMatches><d:ProbeMatch>
  <d:Scopes>onvif://www.onvif.org/type/video_encoder onvif://www.onvif.org/name/HIKVISION%20DS-2CD2T47G2-L
   onvif://www.onvif.org/hardware/DS-2CD2T47G2-L onvif://www.onvif.org/location/city/hangzhou</d:Scopes>
  <d:XAddrs>http://[fe80::1]/onvif/device_service http://192.168.1.64/onvif/device_service</d:XAddrs>
 </d:ProbeMatch></d:ProbeMatches></env:Body></env:Envelope>"""

SADP_MATCH = b"""<?xml version="1.0" encoding="UTF-8" ?>
<ProbeMatch><Uuid>ABC</Uuid><Types>inquiry</Types><DeviceType>139</DeviceType>
<DeviceDescription>DS-2CD3T46WDV3-I3</DeviceDescription><DeviceSN>DS-2CD3T46WDV3-I320200101AAWRE12345678</DeviceSN>
<CommandPort>8000</CommandPort><HttpPort>80</HttpPort><IPv4Address>192.168.1.70</IPv4Address>
<Activated>false</Activated></ProbeMatch>"""


def test_parse_onvif_reply():
    camera = parse_onvif_reply(ONVIF_MATCH, '192.168.1.99')
    assert camera.address == '192.168.1.64'  # 取 XAddrs 里的 IPv4，不是发送方
    assert camera.spec == f'rtsp://{CREDENTIALS_PLACEHOLDER}@192.168.1.64:554/Streaming/Channels/102'
    assert camera.needs_credentials and camera.kind == 'network'
    assert camera.label == 'RTSP · 192.168.1.64 · HIKVISION DS-2CD2T47G2-L'


def test_parse_onvif_reply_unknown_vendor_and_garbage():
    other = ONVIF_MATCH.replace(b'HIKVISION%20DS-2CD2T47G2-L', b'Acme').replace(b'DS-2CD2T47G2-L', b'X1')
    camera = parse_onvif_reply(other)
    assert camera.spec.endswith('@192.168.1.64:554/')
    assert parse_onvif_reply(b'not xml') is None
    assert parse_onvif_reply(onvif_probe()) is None  # 自己发的探测包（组播回环）不算


def test_parse_sadp_reply():
    camera = parse_sadp_reply(SADP_MATCH)
    assert camera.address == '192.168.1.70' and '未激活' in camera.label and 'DS-2CD3T46WDV3-I3' in camera.label
    assert camera.spec.endswith('@192.168.1.70:554/Streaming/Channels/102')
    assert parse_sadp_reply(sadp_probe()) is None


def test_rtsp_template_parses_after_filling_credentials():
    camera = parse_onvif_reply(ONVIF_MATCH)
    source = parse_source(camera.spec.replace(CREDENTIALS_PLACEHOLDER, 'admin:secret'))
    assert 'secret' not in source.label


class FakeSdk:
    def __init__(self, devices=None, error=None):
        self.devices, self.error = devices or [], error

    def enumerate_devices(self):
        if self.error:
            raise SourceError(self.error)
        return self.devices


def test_discover_hik():
    sdk = FakeSdk(
        [
            {'serial': 'DA0001', 'ip': '192.168.10.2', 'model': 'MV-CA013-20GC'},
            {'serial': 'DA0002', 'ip': '', 'model': 'MV-CE050-30UC'},
            {'serial': 'L1', 'ip': '', 'model': 'MV-CL042-91GC'},  # 线扫：跳过
        ]
    )
    found, notes = discover_hik(sdk)
    assert [camera.spec for camera in found] == ['hik:DA0001', 'hik:DA0002']
    assert found[1].label == '海康 · DA0002 · MV-CE050-30UC · USB3' and not notes
    found, notes = discover_hik(FakeSdk(error='没装 MVS'))
    assert not found and '没装 MVS' in notes[0]


def test_report_summary():
    report = DiscoveryReport(
        [
            FoundCamera('hik:A', 'a', 'hik_area'),
            FoundCamera('rtsp://x', 'b', 'network', '1.2.3.4', True),
        ],
        ['海康面阵相机没搜：没装 MVS'],
    )
    assert report.summary().startswith('搜到 海康面阵相机 1 台，网络摄像机 1 台')
    assert report.summary().endswith('没装 MVS')
    assert DiscoveryReport().summary() == '没有搜到相机'


def test_discover_network_finishes_within_timeout():
    started = time.monotonic()
    cameras, notes = discover_network(timeout_s=0.3)
    assert time.monotonic() - started < 3
    assert isinstance(cameras, list) and isinstance(notes, list)


# ---------------------------------------------------------------------- 调试栏


@pytest.fixture(scope='module')
def app():
    pytest.importorskip('PySide6')
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def pump(app, seconds, until):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        if until():
            return True
        time.sleep(0.01)
    return False


def test_debug_bar_search_adds_cameras_and_asks_for_credentials(app):
    from livesop.ui.panels import DebugBar

    network = parse_onvif_reply(ONVIF_MATCH)
    report = DiscoveryReport([FoundCamera('hik:DA0001', '海康 · DA0001', 'hik_area'), network])
    bar = DebugBar(search=lambda: report)
    bar.show_channel(
        {
            'name': 'main',
            'sources': [('synthetic:', '合成画面')],
            'engine': 'mock',
            'detail': '',
            'reconnects': 0,
            'engine_errors': 0,
        }
    )
    switched = []
    bar.switch_source.connect(switched.append)
    finished = []
    bar.search_finished.connect(lambda: finished.append(True))

    bar.search_button.click()
    assert not bar.search_button.isEnabled()
    assert pump(app, 3, lambda: finished)
    assert bar.search_button.isEnabled()
    specs = [bar.sources.itemData(i) for i in range(bar.sources.count())]
    assert specs == ['synthetic:', 'hik:DA0001', network.spec]
    assert '海康面阵相机 1 台' in bar.search_label.text()

    # 选中网络摄像机：地址模板进输入框，占位被选中；不填账号密码不让切
    index = specs.index(network.spec)
    bar.sources.setCurrentIndex(index)
    bar.sources.activated.emit(index)
    editor = bar.sources.lineEdit()
    assert editor.text() == network.spec and editor.selectedText() == CREDENTIALS_PLACEHOLDER
    bar.switch_button.click()
    assert not switched and '账号密码' in bar.search_label.text()
    editor.insert('admin:secret')
    bar.switch_button.click()
    assert switched == ['rtsp://admin:secret@192.168.1.64:554/Streaming/Channels/102']

    # 选海康面阵相机直接切
    bar.sources.setCurrentIndex(1)
    bar.switch_button.click()
    assert switched[-1] == 'hik:DA0001'

    # 换了通道，搜到的相机还在
    bar.show_channel({'name': 'other', 'sources': [('usb:0', 'USB · 0')], 'engine': 'mock', 'detail': '',
                      'reconnects': 0, 'engine_errors': 0})  # fmt: skip
    assert [bar.sources.itemData(i) for i in range(bar.sources.count())] == ['usb:0', 'hik:DA0001', network.spec]
    bar.deleteLater()


def test_debug_bar_search_error_is_shown(app):
    from livesop.ui.panels import DebugBar

    def boom():
        raise OSError('网卡坏了')

    bar = DebugBar(search=boom)
    finished = []
    bar.search_finished.connect(lambda: finished.append(True))
    bar.start_search()
    assert pump(app, 3, lambda: finished)
    assert '网卡坏了' in bar.search_label.text()
    bar.deleteLater()

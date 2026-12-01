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


# ---------------------------------------------------------------------- 顶栏的视频源选择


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


def channel(name='main', spec='synthetic:', sources=(('synthetic:', '合成画面'),)):
    return {'name': name, 'spec': spec, 'sources': list(sources)}


def specs_of(picker):
    return [picker.combo.itemData(i) for i in range(picker.combo.count()) if picker.combo.itemText(i)]


def test_source_picker_search_credentials_and_custom(app):
    from livesop.ui.source_picker import CUSTOM, SourcePicker

    network = parse_onvif_reply(ONVIF_MATCH)
    report = DiscoveryReport([FoundCamera('hik:DA0001', '海康 · DA0001', 'hik_area'), network])
    answers = {'credentials': None, 'custom': None}
    picker = SourcePicker(
        search=lambda: report,
        ask_credentials=lambda _parent, address: answers['credentials'],
        ask_custom=lambda _parent: answers['custom'],
    )
    picker.show_channel(channel())
    assert specs_of(picker) == ['synthetic:', CUSTOM]
    switched = []
    picker.switch_source.connect(switched.append)
    finished = []
    picker.search_finished.connect(lambda: finished.append(True))

    picker.search_button.click()
    assert not picker.search_button.isEnabled()
    assert pump(app, 3, lambda: finished)
    assert picker.search_button.isEnabled()
    assert specs_of(picker) == ['synthetic:', 'hik:DA0001', network.spec, CUSTOM]
    assert '海康面阵相机 1 台' in picker.summary.toolTip()

    # 海康面阵相机：选中即切
    picker.combo.activated.emit(1)
    assert switched == ['hik:DA0001']

    # 网络摄像机：问账号密码；取消就不切
    index = specs_of(picker).index(network.spec)
    picker.combo.activated.emit(index)
    assert switched == ['hik:DA0001']
    answers['credentials'] = ('admin', 'p@ss')
    picker.combo.activated.emit(index)
    live = 'rtsp://admin:p@ss@192.168.1.64:554/Streaming/Channels/102'
    assert switched[-1] == live
    # 列表里没有它：顶上占一项，名字里不带密码
    assert picker.combo.itemData(0) == live and 'p@ss' not in picker.combo.itemText(0)
    assert picker.combo.currentIndex() == 0

    # 自定义…
    picker.combo.activated.emit(picker.combo.findData(CUSTOM))
    assert switched[-1] == live  # 取消
    answers['custom'] = 'usb:1'
    picker.combo.activated.emit(picker.combo.findData(CUSTOM))
    assert switched[-1] == 'usb:1'

    # 通道真切过去之后，列表停在正在用的那项；换通道后搜到的相机还在
    picker.show_channel(channel(spec='hik:DA0001'))
    assert picker.combo.currentData() == 'hik:DA0001'
    picker.show_channel(channel(name='other', spec='usb:0', sources=[('usb:0', 'USB · 0')]))
    assert specs_of(picker) == ['usb:0', 'hik:DA0001', network.spec, CUSTOM]
    picker.deleteLater()


def test_source_picker_search_error_is_shown(app):
    from livesop.ui.source_picker import SourcePicker

    def boom():
        raise OSError('网卡坏了')

    picker = SourcePicker(search=boom)
    finished = []
    picker.search_finished.connect(lambda: finished.append(True))
    picker.start_search()
    assert pump(app, 3, lambda: finished)
    assert '网卡坏了' in picker.summary.toolTip()
    picker.deleteLater()

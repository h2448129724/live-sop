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
    return {'name': name, 'label': name, 'spec': spec, 'sources': list(sources)}


def test_source_picker_modal_presets_file_rtsp_and_discovery(app, tmp_path):
    from livesop.core.sources import RtspOptions, RtspProbeResult
    from livesop.ui.source_picker import SourcePicker

    network = parse_onvif_reply(ONVIF_MATCH)
    report = DiscoveryReport([FoundCamera('hik:DA0001', '海康 · DA0001', 'hik_area'), network])
    probe_calls = []

    def fake_probe(url, opts):
        probe_calls.append((url, opts))
        return RtspProbeResult(True, '连接成功（1280×720 · 25 FPS · TCP · 80 ms）', 1280, 720, 25.0, 80.0, 'tcp')

    picker = SourcePicker(
        base_dir=tmp_path,
        search=lambda: report,
        probe=fake_probe,
        browse_file=lambda _parent, _dir: str(tmp_path / 'clip.mp4'),
    )
    picker.show_channel(channel())
    assert '合成画面' in picker.pick_button.text()
    switched = []
    picker.switch_source.connect(switched.append)
    rtsp_changed = []
    picker.rtsp_options_changed.connect(rtsp_changed.append)

    # 1. 打开弹窗：搜索相机 → 双击网络摄像机自动带入 RTSP 页 → 填密码 → 测试连接 → 切换
    dialog = picker.create_dialog()
    finished = []
    dialog.search_finished.connect(lambda: finished.append(True))
    dialog.search_button.click()
    assert not dialog.search_button.isEnabled()
    assert pump(app, 3, lambda: finished)
    assert dialog.search_button.isEnabled()
    assert dialog.found_list.count() == 2
    assert '海康面阵相机 1 台' in dialog.search_summary.text()

    # 双击搜索到的网络摄像机 → 跳转到 RTSP 页并预填 IP / 路径
    dialog._on_found_activated(dialog.found_list.item(1))
    assert dialog.tabs.currentIndex() == 1
    assert dialog.rtsp_host.text() == '192.168.1.64'
    assert dialog.rtsp_path.text() == '/Streaming/Channels/102'

    # 填带特殊字符的密码，测试连接（后台异步）
    dialog.rtsp_password.setText('p@ss')
    dialog._sync_fields_to_url()
    probed = []
    dialog.probe_finished.connect(lambda: probed.append(True))
    dialog.test_rtsp_button.click()
    assert pump(app, 3, lambda: probed)
    assert probe_calls and 'p%40ss' in probe_calls[-1][0]
    assert dialog.probe_chip.text() == '连接正常'

    # 修改传输协议为 auto 并点击切换
    auto_idx = dialog.rtsp_transport.findData('auto')
    dialog.rtsp_transport.setCurrentIndex(auto_idx)
    dialog._on_apply()
    chosen = picker.apply_dialog_result(dialog)
    assert chosen == 'rtsp://admin:p%40ss@192.168.1.64:554/Streaming/Channels/102'
    assert switched[-1] == chosen
    assert rtsp_changed and rtsp_changed[-1] == RtspOptions(transport='auto')
    assert 'p%40ss' not in picker.pick_button.text() and 'p@ss' not in picker.pick_button.text()
    dialog.deleteLater()

    # 2. 再次打开弹窗：本地浏览文件 + 搜索结果跨弹窗保留
    dialog2 = picker.create_dialog()
    assert dialog2.found_list.count() == 2
    dialog2.browse_button.click()
    assert dialog2.file_path_edit.text().endswith('clip.mp4')
    dialog2.play_file_button.click()
    chosen2 = picker.apply_dialog_result(dialog2)
    assert chosen2 == f'file:{tmp_path / "clip.mp4"}'
    assert switched[-1] == chosen2
    dialog2.deleteLater()

    # 3. 切到搜索到的海康面阵相机
    dialog3 = picker.create_dialog()
    dialog3._on_found_activated(dialog3.found_list.item(0))
    chosen3 = picker.apply_dialog_result(dialog3)
    assert chosen3 == 'hik:DA0001'
    dialog3.deleteLater()

    picker.deleteLater()


def test_source_picker_search_error_is_shown(app):
    from livesop.ui.source_picker import SourcePicker

    def boom():
        raise OSError('网卡坏了')

    picker = SourcePicker(search=boom)
    picker.show_channel(channel())
    dialog = picker.create_dialog()
    finished = []
    dialog.search_finished.connect(lambda: finished.append(True))
    dialog.start_search()
    assert pump(app, 3, lambda: finished)
    assert '网卡坏了' in dialog.search_summary.text()
    dialog.deleteLater()
    picker.deleteLater()

"""海康面阵相机视频源：用替身 SDK 测打开、取最新帧、像素换算、断流与关闭（不碰真 SDK）。"""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from livesop.core import hik
from livesop.core.hik import NO_DATA, HikAreaSource, describe_code, runtime_dirs
from livesop.core.sources import SourceError, SourceLost, describe_source, parse_source

MONO8, RGB8, BGR8, BAYER_RG8, MONO12 = 17301505, 35127316, 35127317, 17301513, 17825797


class FakeCamera:
    def __init__(self, sdk: FakeSdk) -> None:
        self.sdk = sdk
        self.calls: list[tuple] = []
        self.frames: deque = sdk.frames
        self.codes = dict(sdk.codes)
        self.freed = 0

    def _ret(self, name, *args):
        self.calls.append((name, *args))
        return self.codes.get(name, 0)

    def MV_CC_CreateHandle(self, info):
        return self._ret('CreateHandle', info)

    def MV_CC_OpenDevice(self, access, switch):
        return self._ret('OpenDevice', access)

    def MV_CC_GetOptimalPacketSize(self):
        self.calls.append(('GetOptimalPacketSize',))
        return 8164

    def MV_CC_SetIntValue(self, name, value):
        return self._ret('SetInt', name, value)

    def MV_CC_SetEnumValue(self, name, value):
        self.calls.append(('SetEnum', name, value))
        return self.codes.get(('SetEnum', name), 0)

    def MV_CC_SetFloatValue(self, name, value):
        self.calls.append(('SetFloat', name, value))
        return self.codes.get(('SetFloat', name), 0)

    def MV_CC_StartGrabbing(self):
        return self._ret('StartGrabbing')

    def MV_CC_GetImageBuffer(self, frame, wait_ms):
        self.calls.append(('GetImageBuffer', wait_ms))
        if not self.frames:
            return NO_DATA
        item = self.frames.popleft()
        if isinstance(item, int):
            return item
        frame.payload = item
        return 0

    def MV_CC_FreeImageBuffer(self, frame):
        self.freed += 1
        return 0

    def MV_CC_ConvertPixelTypeEx(self, param):  # 替身 SDK 的 convert 不走这里
        raise AssertionError

    def MV_CC_StopGrabbing(self):
        return self._ret('StopGrabbing')

    def MV_CC_CloseDevice(self):
        return self._ret('CloseDevice')

    def MV_CC_DestroyHandle(self):
        return self._ret('DestroyHandle')


class FakeSdk:
    MV_ACCESS_Exclusive = 1
    PixelType_Gvsp_Mono8 = MONO8
    PixelType_Gvsp_RGB8_Packed = RGB8
    PixelType_Gvsp_BGR8_Packed = BGR8
    PixelType_Gvsp_BayerRG8 = BAYER_RG8
    PixelType_Gvsp_Mono12 = MONO12

    def __init__(self, devices=None, codes=None) -> None:
        self.devices = (
            devices
            if devices is not None
            else [
                {'serial': 'DA0001', 'ip': '192.168.1.10', 'model': 'MV-CA013-20GC', 'name': '', 'layer': 'gige'},
                {'serial': 'DA0002', 'ip': '', 'model': 'MV-CE050-30UC', 'name': '', 'layer': 'usb'},
            ]
        )
        for device in self.devices:
            device.setdefault('info', SimpleNamespace(serial=device['serial']))
        self.codes = codes or {}
        self.frames: deque = deque()
        self.cameras: list[FakeCamera] = []
        self.conversions: list[tuple] = []

    def enumerate_devices(self):
        return [dict(device) for device in self.devices]

    def create_camera(self):
        camera = FakeCamera(self)
        self.cameras.append(camera)
        return camera

    def new_frame(self):
        return SimpleNamespace(payload=None)

    @staticmethod
    def frame_view(frame):
        return frame.payload

    def convert(self, camera, data, width, height, source_type, target_type, channels):
        self.conversions.append((source_type, target_type))
        return bytes([7]) * (width * height * channels)


def frame(value: int, *, width=4, height=2, pixel=MONO8, channels=1):
    return (width, height, pixel, bytes([value]) * (width * height * channels))


def opened(serial='DA0001', **kwargs):
    sdk = FakeSdk()
    source = HikAreaSource(serial, sdk=sdk, **kwargs)
    source.open()
    return source, sdk, sdk.cameras[-1]


def test_parse_hik_spec():
    source = parse_source('hik:DA0001,exposure_us=8000,gain=6.5,pixel_format=mono8,timeout_ms=500')
    assert isinstance(source, HikAreaSource)
    assert (source.serial, source.exposure_us, source.gain, source.pixel_format, source.timeout_ms) == (
        'DA0001',
        8000.0,
        6.5,
        'mono8',
        500,
    )
    assert source.nominal_fps is None and describe_source('hik:DA0001') == '海康 · DA0001'
    assert parse_source('HIK: DA0001 ').serial == 'DA0001'


@pytest.mark.parametrize(
    'spec', ['hik:', 'hik:DA1,expo=1', 'hik:DA1,gain=x', 'hik:DA1,pixel_format=yuv', 'hik:DA1,timeout_ms=0']
)
def test_parse_hik_rejects_bad_specs(spec):
    with pytest.raises(SourceError):
        parse_source(spec)


def test_open_by_serial_configures_continuous_grabbing():
    source, _sdk, camera = opened('DA0001', exposure_us=8000, gain=3, pixel_format='mono8')
    names = [call[:2] if call[0] in ('SetEnum', 'SetFloat', 'SetInt') else call[:1] for call in camera.calls]
    assert names == [
        ('CreateHandle',),
        ('OpenDevice',),
        ('GetOptimalPacketSize',),
        ('SetInt', 'GevSCPSPacketSize'),
        ('SetEnum', 'TriggerMode'),
        ('SetEnum', 'PixelFormat'),
        ('SetEnum', 'ExposureAuto'),
        ('SetFloat', 'ExposureTime'),
        ('SetEnum', 'GainAuto'),
        ('SetFloat', 'Gain'),
        ('StartGrabbing',),
    ]
    assert camera.calls[0][1].serial == 'DA0001'
    assert ('SetEnum', 'TriggerMode', 0) in camera.calls and ('SetEnum', 'PixelFormat', MONO8) in camera.calls
    assert source.device_info == {
        'serial': 'DA0001',
        'ip': '192.168.1.10',
        'model': 'MV-CA013-20GC',
        'name': '',
        'layer': 'gige',
    }


def test_usb_camera_skips_packet_size():
    _source, _sdk, camera = opened('DA0002')
    assert ('GetOptimalPacketSize',) not in camera.calls


def test_unknown_serial_lists_what_was_found():
    source = HikAreaSource('NOPE', sdk=FakeSdk())
    with pytest.raises(SourceError, match='DA0001.*DA0002'):
        source.open()
    with pytest.raises(SourceError, match='没有枚举到任何'):
        HikAreaSource('NOPE', sdk=FakeSdk(devices=[])).open()


def test_line_scan_model_is_rejected():
    sdk = FakeSdk(devices=[{'serial': 'L1', 'ip': '', 'model': 'MV-CL042-91GC', 'name': '', 'layer': 'gige'}])
    with pytest.raises(SourceError, match='线扫'):
        HikAreaSource('L1', sdk=sdk).open()
    assert not sdk.cameras


def test_open_failure_explains_and_releases_handle():
    sdk = FakeSdk(codes={'OpenDevice': 0x80000203})
    source = HikAreaSource('DA0001', sdk=sdk)
    with pytest.raises(SourceError, match='占用'):
        source.open()
    camera = sdk.cameras[-1]
    assert [call[0] for call in camera.calls] == ['CreateHandle', 'OpenDevice', 'DestroyHandle']
    with pytest.raises(SourceLost):
        source.read()


def test_unsupported_optional_parameter_is_skipped():
    sdk = FakeSdk(codes={('SetFloat', 'ExposureTime'): 0x80000106})
    source = HikAreaSource('DA0001', sdk=sdk, exposure_us=100)
    source.open()
    assert ('StartGrabbing',) in sdk.cameras[-1].calls


def test_trigger_mode_failure_is_fatal():
    sdk = FakeSdk(codes={('SetEnum', 'TriggerMode'): 0x80000204})
    with pytest.raises(SourceError, match='触发模式'):
        HikAreaSource('DA0001', sdk=sdk).open()


def test_read_returns_latest_frame_as_bgr():
    source, sdk, camera = opened()
    assert source.read() is None  # 超时没帧：交给 StreamReader 判断流
    assert camera.calls[-1] == ('GetImageBuffer', 1000)
    sdk.frames.extend([frame(10), frame(20), frame(30)])
    image = source.read()
    assert image.shape == (2, 4, 3) and image.dtype == np.uint8
    assert (image == 30).all()  # 缓存里排着的旧帧都丢掉
    assert camera.freed == 3


@pytest.mark.parametrize(
    ('pixel', 'channels', 'expected_conversion'),
    [(RGB8, 3, None), (BGR8, 3, None), (BAYER_RG8, 1, (BAYER_RG8, BGR8)), (MONO12, 2, (MONO12, MONO8))],
)
def test_pixel_formats_become_bgr(pixel, channels, expected_conversion):
    source, sdk, _camera = opened()
    if pixel == RGB8:
        payload = (2, 1, RGB8, bytes([1, 2, 3, 1, 2, 3]))
    else:
        payload = frame(5, pixel=pixel, channels=channels)
    sdk.frames.append(payload)
    image = source.read()
    assert image.shape[2] == 3 and image.flags.writeable
    if pixel == RGB8:
        assert image[0, 0].tolist() == [3, 2, 1]
    assert sdk.conversions == ([expected_conversion] if expected_conversion else [])


def test_incomplete_frame_is_dropped():
    source, sdk, _camera = opened()
    sdk.frames.append((4, 2, MONO8, b'\x00' * 3))
    assert source.read() is None and source.incomplete_frames == 1


def test_read_error_means_stream_lost():
    source, sdk, _camera = opened()
    sdk.frames.append(0x80000204)
    with pytest.raises(SourceLost, match='0x80000204'):
        source.read()


def test_close_releases_in_order_and_is_idempotent():
    source, _sdk, camera = opened()
    source.close()
    assert [call[0] for call in camera.calls[-3:]] == ['StopGrabbing', 'CloseDevice', 'DestroyHandle']
    count = len(camera.calls)
    source.close()
    assert len(camera.calls) == count
    with pytest.raises(SourceLost):
        source.read()
    source.open()  # 关掉之后能重新打开（重连）
    assert source.read() is None


def test_describe_code():
    assert describe_code(0x80000203).startswith('返回码 0x80000203（没有访问权限')
    assert describe_code(-2147483133) == describe_code(0x80000203)  # SDK 有时按有符号整数返回
    assert describe_code(0x12345678) == '返回码 0x12345678'


def test_runtime_dirs_prefers_env_then_standard_roots():
    dirs = runtime_dirs({'MVCAM_COMMON_RUNENV': r'D:\MVS\Runtime'}, is_64bit=True)
    assert dirs[0].endswith('Win64_x64') and dirs[0].startswith(r'D:\MVS\Runtime')
    assert dirs[1] == r'D:\MVS\Runtime'
    assert len(dirs) == len(set(d.lower() for d in dirs))


def test_load_sdk_explains_non_windows(monkeypatch):
    monkeypatch.setattr(hik, '_sdk', None)
    monkeypatch.setattr(hik.sys, 'platform', 'darwin')
    with pytest.raises(SourceError, match='只能在 Windows'):
        hik.load_sdk()

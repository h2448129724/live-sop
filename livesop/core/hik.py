"""海康面阵相机（MVS SDK，GigE / USB3）：配置里只写序列号，连续取流，每次 ``read`` 返回最新的一帧。

写法：``hik:序列号``，可加 ``,exposure_us=8000,gain=6,pixel_format=mono8,timeout_ms=1000``。

* 打开：枚举 GigE 与 USB3 相机，按序列号找到那一台，独占打开，关掉触发模式（连续出图），开始取流。
  找不到时报错里列出当前枚举到的全部序列号。
* 读帧：``MV_CC_GetImageBuffer`` 最多等 ``timeout_ms``；没等到返回 ``None``（``StreamReader`` 超过 ``stall_s``
  没有新帧就判断流、重连），等到了再把缓存里排着的更新的帧取空，只留最新的一帧。输出 BGR uint8。
* 曝光、增益、像素格式是可选参数：相机不支持就记警告、沿用相机当前值，不当作打开失败。

相机 SDK 来自目标机器上安装的海康 MVS 运行时（``MvCameraControl.dll``，与相机驱动同版本），**不随仓库分发**；
仓库里的 ``3rdparty/MvImport/`` 只是厂商的 ctypes 封装。SDK 在第一次打开海康相机时才加载，没装 MVS 不影响其他视频源。
SDK 打交道的部分都经 ``MvsSdk``，测试换成替身。

改自 cosmos 仓库的 ``cosmos/devices/hik_area_camera.py``（连续模式那一支）。**未在现场相机上验证。**
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .sources import SourceError, SourceLost

logger = logging.getLogger(__name__)

#: ``MV_CC_GetImageBuffer`` 超时没有数据（MV_E_NODATA）。
NO_DATA = 0x80000007
#: 读完一帧后最多再取几次缓存里排着的帧（相机出图远快于取帧时也不会一直转）。
MAX_DRAIN = 64

#: ``pixel_format`` 参数 → 相机 PixelFormat 的 SDK 常量名（``auto`` = 不改，按相机当前设置出图）。
PIXEL_FORMATS = {
    'mono8': 'PixelType_Gvsp_Mono8',
    'rgb8': 'PixelType_Gvsp_RGB8_Packed',
    'bgr8': 'PixelType_Gvsp_BGR8_Packed',
    'bayer_rg8': 'PixelType_Gvsp_BayerRG8',
    'bayer_gr8': 'PixelType_Gvsp_BayerGR8',
    'bayer_gb8': 'PixelType_Gvsp_BayerGB8',
    'bayer_bg8': 'PixelType_Gvsp_BayerBG8',
}
#: 10/12/16 位灰度：先让 SDK 转成 Mono8。
_DEEP_MONO = (
    'PixelType_Gvsp_Mono10',
    'PixelType_Gvsp_Mono10_Packed',
    'PixelType_Gvsp_Mono12',
    'PixelType_Gvsp_Mono12_Packed',
    'PixelType_Gvsp_Mono16',
)
#: 线扫相机的型号前缀：不能当面阵连续取流。
LINE_SCAN_MODEL_PREFIXES = ('MV-CL',)

#: 常见返回码的中文说明（现场最常碰到的几种）。
_CODE_HINTS = {
    0x80000001: '相机不支持这个功能',
    0x80000004: '参数不对',
    0x80000006: '资源申请失败',
    0x80000106: '相机当前状态不允许改这个参数',
    0x80000200: '相机不支持这个命令',
    0x80000203: '没有访问权限：相机被别的程序（如 MVS 客户端）占用，或相机 IP 与网卡不在同一网段',
    0x80000204: '相机忙，或网络断开',
    0x80000206: '网络错误',
    0x80000221: '相机 IP 冲突',
    0x80000302: 'USB 设备异常',
    0x80000304: 'USB 带宽不足',
    0x80000305: 'USB 驱动不匹配或没装',
}
#: 设置可选参数时这些返回码表示“相机不支持 / 现在不让改”：记警告、跳过。
_UNSUPPORTED_CODES = {0x80000001, 0x80000004, 0x80000106, 0x80000200, 0x80000202}

DLL_NAME = 'MvCameraControl.dll'
#: 厂商封装（3rdparty/MvImport/MvCameraControl_class.py）读这个环境变量：给了就按完整路径加载 DLL。
DLL_PATH_ENV = 'LIVESOP_MVCAMCTRL_DLL'
#: MVS 安装器设置的运行时目录。
RUNTIME_ENV = 'MVCAM_COMMON_RUNENV'
_STANDARD_ROOTS = (
    r'C:\Program Files (x86)\Common Files\MVS\Runtime',
    r'C:\Program Files\Common Files\MVS\Runtime',
    r'C:\Program Files (x86)\MVS\Development\Runtime',
    r'C:\Program Files\MVS\Development\Runtime',
)


def code_value(code: object) -> int:
    try:
        return int(code) & 0xFFFFFFFF
    except (TypeError, ValueError):
        return -1


def describe_code(code: object) -> str:
    value = code_value(code)
    hint = _CODE_HINTS.get(value)
    return f'返回码 0x{value:08X}' + (f'（{hint}）' if hint else '')


# ---------------------------------------------------------------------- SDK 加载


def runtime_dirs(environ: Mapping[str, str], *, is_64bit: bool | None = None) -> list[str]:
    """按优先级列出可能放着 ``MvCameraControl.dll`` 的目录（不检查是否存在）。"""

    if is_64bit is None:
        is_64bit = ctypes.sizeof(ctypes.c_void_p) == 8
    arch = 'Win64_x64' if is_64bit else 'Win32_i86'
    candidates = []
    base = environ.get(RUNTIME_ENV, '').strip()
    if base:
        candidates += [os.path.join(base, arch), base]
    candidates += [os.path.join(root, arch) for root in _STANDARD_ROOTS]
    ordered: list[str] = []
    for item in candidates:
        if item.lower() not in {existing.lower() for existing in ordered}:
            ordered.append(item)
    return ordered


def _vendor_dir() -> Path:
    root = Path(getattr(sys, '_MEIPASS', '')) if getattr(sys, 'frozen', False) else Path(__file__).resolve().parents[2]
    return root / '3rdparty' / 'MvImport'


_sdk: MvsSdk | None = None
_sdk_lock = threading.Lock()
_dll_directory_handles: list = []  # os.add_dll_directory 的句柄要一直活着，否则目录被撤销


def load_sdk() -> MvsSdk:
    """加载海康 SDK（只加载一次）；没装 MVS 或加载失败时抛带中文说明的 ``SourceError``，下次打开再试。"""

    global _sdk
    with _sdk_lock:
        if _sdk is not None:
            return _sdk
        if sys.platform != 'win32':
            raise SourceError(f'海康相机 SDK 只能在 Windows 上使用（当前系统 {sys.platform}）')
        tried = runtime_dirs(os.environ)
        found = next((d for d in tried if os.path.isfile(os.path.join(d, DLL_NAME))), None)
        if found is not None:
            os.environ[DLL_PATH_ENV] = os.path.join(found, DLL_NAME)
            try:
                _dll_directory_handles.append(os.add_dll_directory(found))
            except OSError:
                pass
        vendor = str(_vendor_dir())
        if vendor not in sys.path:
            sys.path.append(vendor)
        try:
            import MvCameraControl_class as mvs  # noqa: PLC0415 —— 一导入就加载厂商 DLL，只在真要用相机时导入

            try:
                mvs.MvCamera.MV_CC_Initialize()
            except AttributeError:  # 旧版运行时没有这个导出，也不需要初始化
                pass
        except Exception as error:
            if found is None:
                message = (
                    f'找不到海康 MVS 相机运行时 {DLL_NAME}（已找过：{"；".join(tried)}，以及 PATH）。'
                    f'请在这台电脑上安装海康 MVS（版本与相机驱动一致）后重启本程序，或设置环境变量 {RUNTIME_ENV} 指向 MVS 的 Runtime 目录。'
                )
            else:
                message = (
                    f'找到了海康 MVS 运行时 {os.path.join(found, DLL_NAME)}，但加载失败。'
                    '请确认 MVS 与 Python 的位数一致（64 位 Python 要 64 位运行时），必要时重装 MVS。'
                )
            raise SourceError(f'{message}（原始错误：{error}）') from error
        _sdk = MvsSdk(mvs)
        return _sdk


def _c_text(chars) -> str:
    raw = bytes(chars).split(b'\0', 1)[0]
    for encoding in ('utf-8', 'gb18030'):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode('latin-1')


class MvsSdk:
    """厂商 ctypes 封装上的一层薄封装：枚举、建相机对象、取帧结构、像素转换、常量。测试换成同样接口的替身。"""

    def __init__(self, mvs: Any) -> None:
        self._mvs = mvs

    def __getattr__(self, name: str) -> Any:  # 常量：MV_ACCESS_Exclusive、PixelType_Gvsp_* ……
        return getattr(self._mvs, name)

    def enumerate_devices(self) -> list[dict[str, Any]]:
        """枚举 GigE 与 USB3 相机：``[{serial, ip, model, name, layer, info}]``。"""

        mvs = self._mvs
        device_list = mvs.MV_CC_DEVICE_INFO_LIST()
        code = mvs.MvCamera.MV_CC_EnumDevices(mvs.MV_GIGE_DEVICE | mvs.MV_USB_DEVICE, device_list)
        if code != 0:
            raise SourceError(f'枚举海康相机失败：{describe_code(code)}')
        found = []
        for i in range(device_list.nDeviceNum):
            info = ctypes.cast(device_list.pDeviceInfo[i], ctypes.POINTER(mvs.MV_CC_DEVICE_INFO)).contents
            if info.nTLayerType in (mvs.MV_GIGE_DEVICE, getattr(mvs, 'MV_GENTL_GIGE_DEVICE', -1)):
                gige = info.SpecialInfo.stGigEInfo
                address = gige.nCurrentIp
                ip = '.'.join(str((address >> shift) & 0xFF) for shift in (24, 16, 8, 0))
                special, layer = gige, 'gige'
            elif info.nTLayerType == mvs.MV_USB_DEVICE:
                special, layer, ip = info.SpecialInfo.stUsb3VInfo, 'usb', ''
            else:
                continue
            found.append(
                {
                    'serial': _c_text(special.chSerialNumber),
                    'ip': ip,
                    'model': _c_text(special.chModelName),
                    'name': _c_text(special.chUserDefinedName),
                    'layer': layer,
                    'info': info,
                    '_list': device_list,  # info 指向这份列表里的内存，打开之前不能让它被回收
                }
            )
        return found

    def create_camera(self) -> Any:
        return self._mvs.MvCamera()

    def new_frame(self) -> Any:
        return self._mvs.MV_FRAME_OUT()

    @staticmethod
    def frame_view(frame) -> tuple[int, int, int, bytes]:
        """取帧结构 → ``(宽, 高, 像素格式, 字节)``；字节是拷贝，``MV_CC_FreeImageBuffer`` 之后还能用。"""

        info = frame.stFrameInfo
        width = getattr(info, 'nExtendWidth', 0) or info.nWidth
        height = getattr(info, 'nExtendHeight', 0) or info.nHeight
        return width, height, info.enPixelType, ctypes.string_at(frame.pBufAddr, info.nFrameLen)

    def convert(self, camera, data: bytes, width: int, height: int, source_type: int, target_type: int, channels: int):
        """用 SDK 把一帧转成 ``target_type``（Mono8 / BGR8），返回字节；失败返回 ``None``。"""

        mvs = self._mvs
        size = width * height * channels
        source = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
        target = (ctypes.c_ubyte * size)()
        param = mvs.MV_CC_PIXEL_CONVERT_PARAM_EX()
        param.nWidth, param.nHeight = width, height
        param.enSrcPixelType = source_type
        param.pSrcData = ctypes.cast(source, ctypes.POINTER(ctypes.c_ubyte))
        param.nSrcDataLen = len(data)
        param.enDstPixelType = target_type
        param.pDstBuffer = ctypes.cast(target, ctypes.POINTER(ctypes.c_ubyte))
        param.nDstBufferSize = size
        code = camera.MV_CC_ConvertPixelTypeEx(param)
        if code != 0:
            logger.warning('海康相机像素转换失败：%s', describe_code(code))
            return None
        return bytes(target[: param.nDstLen or size])


# ---------------------------------------------------------------------- 视频源


class HikAreaSource:
    """海康面阵相机，按序列号独占打开、连续取流；``read`` 返回最新的一帧（BGR）。"""

    def __init__(
        self,
        serial: str,
        *,
        exposure_us: float | None = None,
        gain: float | None = None,
        pixel_format: str = 'auto',
        timeout_ms: int = 1000,
        sdk: Any = None,
    ) -> None:
        serial = (serial or '').strip()
        if not serial:
            raise SourceError(
                '海康相机要写序列号：hik:序列号（序列号在相机标签上，或运行 python scripts/list_hik_cameras.py 查）'
            )
        if pixel_format != 'auto' and pixel_format not in PIXEL_FORMATS:
            raise SourceError(
                f'海康相机 pixel_format 不认识：{pixel_format!r}（可选 auto / {" / ".join(PIXEL_FORMATS)}）'
            )
        if timeout_ms <= 0:
            raise SourceError('海康相机 timeout_ms 必须大于 0')
        self.serial = serial
        self.exposure_us, self.gain, self.pixel_format = exposure_us, gain, pixel_format
        self.timeout_ms = int(timeout_ms)
        self.label = f'海康 · {serial}'
        self.nominal_fps: float | None = None
        self.device_info: dict[str, Any] = {}
        self.incomplete_frames = 0
        self._sdk_override = sdk
        self._sdk: Any = None
        self._camera: Any = None
        self._handle = self._opened = self._grabbing = False

    # ---- 打开 ----------------------------------------------------------

    def _check(self, step: str, code: object) -> None:
        if code != 0:
            raise SourceError(f'海康相机 {self.serial} {step}失败：{describe_code(code)}')

    def _optional(self, step: str, code: object) -> None:
        if code == 0:
            return
        if code_value(code) not in _UNSUPPORTED_CODES:
            self._check(step, code)
        logger.warning('海康相机 %s 没有%s（%s），沿用相机当前值', self.serial, step, describe_code(code))

    def _find_device(self) -> dict[str, Any]:
        devices = self._sdk.enumerate_devices()
        for device in devices:
            if device.get('serial') == self.serial:
                return device
        if devices:
            seen = '、'.join(f'{d.get("serial") or "?"}（{d.get("model") or "?"}）' for d in devices)
            found = f'当前枚举到 {len(devices)} 台：{seen}'
        else:
            found = '没有枚举到任何海康相机'
        raise SourceError(
            f'找不到序列号为 {self.serial} 的海康相机：{found}。检查网线 / USB 线和供电，以及相机是否被 MVS 客户端等程序占用'
        )

    def open(self) -> None:
        self._sdk = self._sdk_override or load_sdk()
        device = self._find_device()
        self.device_info = {key: value for key, value in device.items() if key not in ('info', '_list')}
        model = str(device.get('model') or '')
        if model.strip().upper().startswith(LINE_SCAN_MODEL_PREFIXES):
            raise SourceError(f'海康相机 {self.serial} 的型号是 {model}，这是线扫相机，不能当面阵连续取流')
        camera = self._camera = self._sdk.create_camera()
        try:
            self._check('创建句柄', camera.MV_CC_CreateHandle(device['info']))
            self._handle = True
            self._check('打开', camera.MV_CC_OpenDevice(self._sdk.MV_ACCESS_Exclusive, 0))
            self._opened = True
            if device.get('layer') == 'gige':
                packet_size = int(camera.MV_CC_GetOptimalPacketSize())
                if packet_size > 0:  # 取不到最佳包长就沿用相机默认值
                    self._optional('设置网络包长', camera.MV_CC_SetIntValue('GevSCPSPacketSize', packet_size))
            self._configure(camera)
            self._check('开始取流', camera.MV_CC_StartGrabbing())
            self._grabbing = True
        except BaseException:
            self.close()
            raise
        logger.info('已打开海康相机 %s（%s %s）', self.serial, model or '?', device.get('ip') or device.get('layer'))

    def _configure(self, camera) -> None:
        self._check('关闭触发模式', camera.MV_CC_SetEnumValue('TriggerMode', 0))  # 连续出图
        if self.pixel_format != 'auto':
            value = getattr(self._sdk, PIXEL_FORMATS[self.pixel_format])
            self._optional(f'设置像素格式 {self.pixel_format}', camera.MV_CC_SetEnumValue('PixelFormat', value))
        if self.exposure_us is not None:
            camera.MV_CC_SetEnumValue('ExposureAuto', 0)  # 部分机型没有这个节点：尽力而为
            self._optional('设置曝光时间', camera.MV_CC_SetFloatValue('ExposureTime', float(self.exposure_us)))
        if self.gain is not None:
            camera.MV_CC_SetEnumValue('GainAuto', 0)
            self._optional('设置增益', camera.MV_CC_SetFloatValue('Gain', float(self.gain)))

    # ---- 读帧 ----------------------------------------------------------

    def _fetch(self, wait_ms: int):
        camera = self._camera
        frame = self._sdk.new_frame()
        code = camera.MV_CC_GetImageBuffer(frame, wait_ms)
        if code_value(code) == NO_DATA:
            return None
        if code != 0:
            raise SourceLost(f'海康相机 {self.serial} 取帧失败：{describe_code(code)}')
        try:
            return self._sdk.frame_view(frame)
        finally:
            camera.MV_CC_FreeImageBuffer(frame)

    def read(self) -> np.ndarray | None:
        if self._camera is None or not self._grabbing:
            raise SourceLost(f'海康相机 {self.serial} 没有打开')
        frame = self._fetch(self.timeout_ms)
        if frame is None:
            return None
        for _ in range(MAX_DRAIN):  # 只要最新的：把缓存里排着的更新的帧取空
            newer = self._fetch(0)
            if newer is None:
                break
            frame = newer
        return self._to_bgr(*frame)

    def _to_bgr(self, width: int, height: int, pixel_type: int, data: bytes) -> np.ndarray | None:
        sdk = self._sdk
        if pixel_type == sdk.PixelType_Gvsp_Mono8:
            gray = self._shape(data, height, width, 1)
            return None if gray is None else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        if pixel_type == sdk.PixelType_Gvsp_BGR8_Packed:
            image = self._shape(data, height, width, 3)
            return None if image is None else image.copy()
        if pixel_type == sdk.PixelType_Gvsp_RGB8_Packed:
            image = self._shape(data, height, width, 3)
            return None if image is None else cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        if any(pixel_type == getattr(sdk, name, None) for name in _DEEP_MONO):
            converted = sdk.convert(self._camera, data, width, height, pixel_type, sdk.PixelType_Gvsp_Mono8, 1)
            gray = None if converted is None else self._shape(converted, height, width, 1)
            return None if gray is None else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        # Bayer / YUV 等交给 SDK 转成 BGR8
        converted = sdk.convert(self._camera, data, width, height, pixel_type, sdk.PixelType_Gvsp_BGR8_Packed, 3)
        image = None if converted is None else self._shape(converted, height, width, 3)
        return None if image is None else image.copy()

    def _shape(self, data: bytes, height: int, width: int, channels: int) -> np.ndarray | None:
        """字节 → 图像视图；不够一整帧（GigE 丢包等）时丢掉这一帧，返回 ``None``。"""

        size = width * height * channels
        if width <= 0 or height <= 0 or len(data) < size:
            self.incomplete_frames += 1
            if self.incomplete_frames == 1 or self.incomplete_frames % 100 == 0:
                logger.warning(
                    '海康相机 %s 的帧数据不完整（%d 字节，一整帧要 %d 字节），已丢弃；累计 %d 帧',
                    self.serial,
                    len(data),
                    size,
                    self.incomplete_frames,
                )
            return None
        shape = (height, width) if channels == 1 else (height, width, channels)
        return np.frombuffer(data, dtype=np.uint8, count=size).reshape(shape)

    # ---- 关闭 ----------------------------------------------------------

    def close(self) -> None:
        camera, self._camera = self._camera, None
        if camera is None:
            return
        steps = []
        if self._grabbing:
            steps.append(('停止取流', camera.MV_CC_StopGrabbing))
        if self._opened:
            steps.append(('关闭', camera.MV_CC_CloseDevice))
        if self._handle:
            steps.append(('销毁句柄', camera.MV_CC_DestroyHandle))
        self._handle = self._opened = self._grabbing = False
        for step, call in steps:
            try:
                code = call()
            except Exception as error:  # noqa: BLE001 —— 关闭尽力而为，后面的步骤照做
                logger.warning('海康相机 %s %s出错：%s', self.serial, step, error)
                continue
            if code != 0:
                logger.warning('海康相机 %s %s失败：%s', self.serial, step, describe_code(code))


__all__ = ['HikAreaSource', 'MvsSdk', 'PIXEL_FORMATS', 'describe_code', 'load_sdk', 'runtime_dirs']

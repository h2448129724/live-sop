"""工位配置：读 YAML、合并本机覆盖、校验（中文报错）。

``configs/<名字>.yaml`` 进仓库；同目录的 ``<名字>.local.yaml``（不进仓库）按键深合并覆盖它，
用来写这台机器上真实的 RTSP 地址（常带账号密码）等。相对路径都相对仓库根（配置目录的上一级）。
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .recorder import RecordingSettings
from .sop import StepSpec
from .sources import RTSP_TRANSPORTS, RtspOptions

VIEWS = ('board', 'workbench', 'grid')


class ConfigError(ValueError):
    """配置写错了（说明是中文，直接显示给人看）。"""


@dataclass(frozen=True, slots=True)
class SourceChoice:
    """下拉里的一项。``label`` 为空时用地址自动起名（RTSP 会去掉账号密码）。"""

    spec: str
    label: str = ''


@dataclass(frozen=True, slots=True)
class ChannelConfig:
    name: str
    label: str
    source: str
    #: 下拉里的候选（第一项是当前 ``source``）。字符串或 ``{spec, label}`` 都行。
    sources: tuple[SourceChoice, ...]
    stall_s: float = 5.0
    reconnect_initial_s: float = 1.0
    reconnect_max_s: float = 30.0


@dataclass(frozen=True, slots=True)
class EngineConfig:
    kind: str = 'mock'
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class AlarmConfig:
    directory: Path | None
    max_entries: int = 200
    throttle_s: float = 10.0


@dataclass(frozen=True, slots=True)
class LiveConfig:
    path: Path
    base_dir: Path
    title: str
    view: str
    display_fps: float
    channels: tuple[ChannelConfig, ...]
    engine: EngineConfig
    steps: tuple[StepSpec, ...]
    cycle_timeout_s: float | None
    alarms: AlarmConfig
    data_dir: Path
    #: 启动时全屏（看板机）。
    fullscreen: bool = False
    #: NG / 超时时 SOP 停住等人工；``false`` 只报警、自动进下一轮。
    hold_on_ng: bool = True
    #: 录像默认设置（可在界面「设置」里随时开关、修改）。
    recording: RecordingSettings = field(default_factory=lambda: RecordingSettings(Path('data/recordings')))
    #: RTSP 拉流参数（传输协议、超时、低延迟缓冲）。
    rtsp: RtspOptions = field(default_factory=RtspOptions)


def deep_merge(base: Mapping, override: Mapping) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _mapping(value: Any, where: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ConfigError(f'{where} 应为映射（键: 值），实际为 {type(value).__name__}')
    return value


def _number(value: Any, where: str, *, minimum: float | None = None, allow_none: bool = False) -> float | None:
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f'{where} 应为数字，实际为 {value!r}')
    if minimum is not None and value < minimum:
        raise ConfigError(f'{where} 不能小于 {minimum:g}，实际为 {value!r}')
    return float(value)


def _roi(value: Any, where: str) -> tuple[tuple[float, float], ...] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not value:
        raise ConfigError(f'{where} 应为点列表 [[x, y], …] 或矩形 [x0, y0, x1, y1]')
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
        if len(value) != 4:
            raise ConfigError(f'{where} 写成矩形时要 4 个数 [x0, y0, x1, y1]，实际 {len(value)} 个')
        x0, y0, x1, y1 = value
        points = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    else:
        points = []
        for index, point in enumerate(value):
            if not (isinstance(point, list) and len(point) == 2):
                raise ConfigError(f'{where} 第 {index + 1} 个点应为 [x, y]，实际为 {point!r}')
            points.append(tuple(point))
        if len(points) < 3:
            raise ConfigError(f'{where} 至少要 3 个点')
    result = []
    for x, y in points:
        for coordinate in (x, y):
            number = _number(coordinate, where)
            if not 0.0 <= number <= 1.0:
                raise ConfigError(f'{where} 的坐标是归一化的，应在 0 到 1 之间，实际为 {coordinate!r}')
        result.append((float(x), float(y)))
    return tuple(result)


def _source_choice(value: Any, where: str) -> SourceChoice:
    """``file:a.mp4`` 或 ``{spec: file:a.mp4, label: 录像 1}``。"""

    if isinstance(value, str):
        if not value.strip():
            raise ConfigError(f'{where} 不能是空字符串')
        return SourceChoice(value.strip())
    item = _mapping(value, where)
    spec = item.get('spec', item.get('source'))
    if not isinstance(spec, str) or not spec.strip():
        raise ConfigError(f'{where} 要写 spec（视频源写法）')
    label = item.get('label', '')
    if not isinstance(label, str):
        raise ConfigError(f'{where}.label 应为文字')
    return SourceChoice(spec.strip(), label.strip())


def _dedupe_sources(choices: list[SourceChoice]) -> tuple[SourceChoice, ...]:
    """按写法去重，保留先出现的；后面同一条如果带了名字，补上名字。"""

    ordered: dict[str, SourceChoice] = {}
    for choice in choices:
        current = ordered.get(choice.spec)
        if current is None or (not current.label and choice.label):
            ordered[choice.spec] = choice
    return tuple(ordered.values())


def load_config(path: str | Path) -> LiveConfig:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise ConfigError(f'配置文件不存在：{path}')
    try:
        raw = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
        local = path.with_name(f'{path.stem}.local.yaml')
        if local.is_file():
            raw = deep_merge(
                _mapping(raw, '配置'), _mapping(yaml.safe_load(local.read_text(encoding='utf-8')), local.name)
            )
    except yaml.YAMLError as error:
        raise ConfigError(f'配置文件不是合法的 YAML：{error}') from None
    raw = _mapping(raw, '配置')
    base_dir = path.parent.parent

    view = raw.get('view', 'workbench')
    if view not in VIEWS:
        raise ConfigError(f'view 应为 {VIEWS} 之一，实际为 {view!r}')

    channels_raw = _mapping(raw.get('channels'), 'channels')
    if not channels_raw:
        raise ConfigError('channels 里至少要有一路视频')
    if len(channels_raw) > 4:
        raise ConfigError(f'最多 4 路视频（2×2 分屏），实际 {len(channels_raw)} 路')
    channels = []
    for name, item in channels_raw.items():
        where = f'channels.{name}'
        item = _mapping(item, where)
        source = item.get('source')
        if not isinstance(source, str) or not source.strip():
            raise ConfigError(
                f'{where}.source 必须写（例如 synthetic: / file:samples/demo.mp4 / usb:0 / rtsp://… / hik:序列号）'
            )
        extra = item.get('sources', [])
        if not isinstance(extra, list):
            raise ConfigError(f'{where}.sources 应为列表')
        choices = [_source_choice(source, f'{where}.source')]
        for index, entry in enumerate(extra):
            choices.append(_source_choice(entry, f'{where}.sources 第 {index + 1} 项'))
        reconnect = _mapping(item.get('reconnect'), f'{where}.reconnect')
        channels.append(
            ChannelConfig(
                str(name),
                str(item.get('label', name)),
                source.strip(),
                _dedupe_sources(choices),
                _number(item.get('stall_s', 5.0), f'{where}.stall_s', minimum=0.5),
                _number(reconnect.get('initial_s', 1.0), f'{where}.reconnect.initial_s', minimum=0.1),
                _number(reconnect.get('max_s', 30.0), f'{where}.reconnect.max_s', minimum=0.1),
            )
        )

    engine_raw = _mapping(raw.get('engine'), 'engine')
    engine = EngineConfig(
        str(engine_raw.get('kind', 'mock')), dict(_mapping(engine_raw.get('params'), 'engine.params'))
    )

    sop_raw = _mapping(raw.get('sop'), 'sop')
    steps_raw = sop_raw.get('steps')
    if not isinstance(steps_raw, list) or not steps_raw:
        raise ConfigError('sop.steps 里至少要有一个步骤')
    steps = []
    for index, item in enumerate(steps_raw):
        where = f'sop.steps 第 {index + 1} 项'
        item = _mapping(item, where)
        name = item.get('name')
        if not isinstance(name, str) or not name:
            raise ConfigError(f'{where} 缺少 name')
        steps.append(
            StepSpec(
                name,
                str(item.get('label', name)),
                _number(item.get('timeout_s', 30.0), f'{where}.timeout_s', minimum=0),
                _roi(item.get('roi'), f'{where}.roi'),
            )
        )
    names = [step.name for step in steps]
    if len(set(names)) != len(names):
        raise ConfigError(f'sop.steps 的 name 重复：{names}')

    data_dir = base_dir / str(raw.get('data_dir', 'data'))
    alarms_raw = _mapping(raw.get('alarms'), 'alarms')
    fullscreen = raw.get('fullscreen', False)
    if not isinstance(fullscreen, bool):
        raise ConfigError(f'fullscreen 应为 true / false，实际为 {fullscreen!r}')
    hold_on_ng = sop_raw.get('hold_on_ng', True)
    if not isinstance(hold_on_ng, bool):
        raise ConfigError(f'sop.hold_on_ng 应为 true / false，实际为 {hold_on_ng!r}')
    directory = alarms_raw.get('directory', 'alarms')
    alarms = AlarmConfig(
        None if directory is None else data_dir / str(directory),
        int(_number(alarms_raw.get('max_entries', 200), 'alarms.max_entries', minimum=1)),
        _number(alarms_raw.get('throttle_s', 10.0), 'alarms.throttle_s', minimum=0),
    )

    rec_raw = _mapping(raw.get('recording'), 'recording')
    rec_dir_raw = rec_raw.get('directory', 'recordings')
    rec_dir_path = Path(str(rec_dir_raw)).expanduser()
    if not rec_dir_path.is_absolute():
        rec_dir_path = data_dir / rec_dir_path
    record_raw = rec_raw.get('record_raw', False)
    if not isinstance(record_raw, bool):
        raise ConfigError(f'recording.record_raw 应为 true / false，实际为 {record_raw!r}')
    record_predicted = rec_raw.get('record_predicted', False)
    if not isinstance(record_predicted, bool):
        raise ConfigError(f'recording.record_predicted 应为 true / false，实际为 {record_predicted!r}')
    recording = RecordingSettings(
        directory=rec_dir_path,
        record_raw=record_raw,
        record_predicted=record_predicted,
        fps=_number(rec_raw.get('fps', 0.0), 'recording.fps', minimum=0.0),
        segment_minutes=_number(rec_raw.get('segment_minutes', 30.0), 'recording.segment_minutes', minimum=0.0),
    )

    rtsp_raw = _mapping(raw.get('rtsp'), 'rtsp')
    transport = str(rtsp_raw.get('transport', 'tcp')).strip().lower()
    if transport not in RTSP_TRANSPORTS:
        raise ConfigError(f'rtsp.transport 应为 {RTSP_TRANSPORTS} 之一，实际为 {transport!r}')
    low_latency = rtsp_raw.get('low_latency', True)
    if not isinstance(low_latency, bool):
        raise ConfigError(f'rtsp.low_latency 应为 true / false，实际为 {low_latency!r}')
    rtsp = RtspOptions(
        transport=transport,
        open_timeout_ms=int(_number(rtsp_raw.get('open_timeout_ms', 5000), 'rtsp.open_timeout_ms', minimum=500)),
        read_timeout_ms=int(_number(rtsp_raw.get('read_timeout_ms', 5000), 'rtsp.read_timeout_ms', minimum=500)),
        low_latency=low_latency,
        buffer_size=int(_number(rtsp_raw.get('buffer_size', 1), 'rtsp.buffer_size', minimum=1)),
    )

    return LiveConfig(
        path,
        base_dir,
        str(raw.get('title', path.stem)),
        view,
        _number(raw.get('display_fps', 30), 'display_fps', minimum=1),
        tuple(channels),
        engine,
        tuple(steps),
        _number(sop_raw.get('cycle_timeout_s'), 'sop.cycle_timeout_s', minimum=0, allow_none=True),
        alarms,
        data_dir,
        fullscreen,
        hold_on_ng,
        recording,
        rtsp,
    )


def save_local_override(config_path: Path, patch: Mapping[str, Any]) -> Path:
    """将部分设置深合并写入同目录 ``<名字>.local.yaml``（保留已有本机覆盖，原子替换）。"""

    resolved = Path(config_path).expanduser().resolve()
    target = resolved.with_name(f'{resolved.stem}.local.yaml')
    existing: dict[str, Any] = {}
    if target.is_file():
        loaded = yaml.safe_load(target.read_text(encoding='utf-8')) or {}
        if not isinstance(loaded, Mapping):
            raise ConfigError(f'{target.name} 应为映射（键: 值）')
        existing = dict(loaded)
    merged = deep_merge(existing, patch)
    header = '# 本机覆盖配置（不进仓库），与同名配置文件深合并。\n'
    text = header + yaml.safe_dump(merged, allow_unicode=True, sort_keys=False)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f'.{target.name}.', suffix='.tmp', dir=target.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            handle.write(text)
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


__all__ = [
    'AlarmConfig',
    'ChannelConfig',
    'ConfigError',
    'EngineConfig',
    'LiveConfig',
    'RecordingSettings',
    'RtspOptions',
    'SourceChoice',
    'VIEWS',
    'deep_merge',
    'load_config',
    'save_local_override',
]

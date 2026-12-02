from pathlib import Path

import pytest

from livesop.core.config import ConfigError, SourceChoice, load_config

ROOT = Path(__file__).resolve().parents[1]


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
    return path


MINIMAL = """
channels:
  main: {source: "synthetic:"}
sop:
  steps:
    - {name: a, label: 甲, timeout_s: 5, roi: [0.1, 0.1, 0.5, 0.5]}
    - {name: b, roi: [[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]]}
"""


@pytest.mark.parametrize('name', ['demo.yaml', 'demo-grid.yaml', 'wafer.yaml'])
def test_shipped_configs_load(name):
    config = load_config(ROOT / 'configs' / name)
    assert config.channels and config.steps
    assert config.base_dir == ROOT


def test_minimal_config_defaults(tmp_path):
    config = load_config(write(tmp_path / 'configs' / 'x.yaml', MINIMAL))
    assert config.view == 'workbench' and config.engine.kind == 'mock'
    assert config.steps[0].roi == ((0.1, 0.1), (0.5, 0.1), (0.5, 0.5), (0.1, 0.5))
    assert config.steps[1].label == 'b' and len(config.steps[1].roi) == 3
    assert config.alarms.directory == tmp_path / 'data' / 'alarms'
    assert config.channels[0].sources == (SourceChoice('synthetic:'),)
    assert config.hold_on_ng  # 默认 NG 停住等人工
    assert not load_config(ROOT / 'configs' / 'wafer.yaml').hold_on_ng  # 出片检查先只报警、自动下一轮


def test_local_override_is_merged(tmp_path):
    path = write(tmp_path / 'configs' / 'x.yaml', MINIMAL)
    write(tmp_path / 'configs' / 'x.local.yaml', 'channels: {main: {source: "rtsp://u:p@h/s"}}\n')
    config = load_config(path)
    assert config.channels[0].source == 'rtsp://u:p@h/s'
    assert config.channels[0].sources[0] == SourceChoice('rtsp://u:p@h/s')


def test_source_list_keeps_labels_and_custom_name(tmp_path):
    text = """
channels:
  main:
    source: "file:a.mp4"
    sources:
      - {spec: "file:a.mp4", label: "录像 · 48秒"}
      - "file:b.mp4"
sop:
  steps: [{name: a}]
"""
    config = load_config(write(tmp_path / 'configs' / 'x.yaml', text))
    assert config.channels[0].sources == (
        SourceChoice('file:a.mp4', '录像 · 48秒'),
        SourceChoice('file:b.mp4'),
    )


@pytest.mark.parametrize(
    ('text', 'message'),
    [
        ('channels: {}\nsop: {steps: [{name: a}]}', '至少要有一路'),
        ('channels: {m: {}}\nsop: {steps: [{name: a}]}', 'source 必须写'),
        ('channels: {m: {source: x}}\nsop: {steps: []}', '至少要有一个步骤'),
        ('channels: {m: {source: x}}\nsop: {steps: [{name: a}, {name: a}]}', '重复'),
        ('channels: {m: {source: x}}\nsop: {steps: [{name: a, roi: [0, 0, 2, 1]}]}', '0 到 1'),
        ('channels: {m: {source: x}}\nsop: {steps: [{name: a, timeout_s: abc}]}', '应为数字'),
        ('view: tv\nchannels: {m: {source: x}}\nsop: {steps: [{name: a}]}', 'view'),
        ('channels: [1, 2]', '映射'),
        ('channels: {m: {source: x}}\nsop: {hold_on_ng: 1, steps: [{name: a}]}', 'hold_on_ng'),
    ],
)
def test_errors_are_explained(tmp_path, text, message):
    with pytest.raises(ConfigError, match=message):
        load_config(write(tmp_path / 'configs' / 'bad.yaml', text))


def test_missing_file(tmp_path):
    with pytest.raises(ConfigError, match='不存在'):
        load_config(tmp_path / 'none.yaml')

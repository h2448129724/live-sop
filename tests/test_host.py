"""宿主端到端：合成画面真跑几秒，结果、视图、指令、告警、停止都走真实线程。"""

import time
from dataclasses import replace
from pathlib import Path

import pytest

from livesop.core.config import load_config
from livesop.core.host import LiveHost

ROOT = Path(__file__).resolve().parents[1]


def wait_until(predicate, timeout_s=5.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def host(tmp_path):
    config = load_config(ROOT / 'configs' / 'demo.yaml')
    config = replace(config, alarms=replace(config.alarms, directory=tmp_path / 'alarms'))
    live = LiveHost(config)
    live.start()
    yield live
    assert live.shutdown(5.0)


def test_frames_and_results_flow(host):
    assert wait_until(lambda: host.result('main') is not None and host.frame('main') is not None)
    view = host.channel_view('main')
    assert view['state'] == 'connected'
    assert wait_until(lambda: host.channel_view('main')['read_fps'] > 10)
    assert [step['label'] for step in view['sop']['steps']] == ['取件', '放置', '打螺丝', '贴标', '自检']


def test_commands_alarms_and_handling(host):
    changes = []
    host.subscribe(lambda: changes.append(1))
    assert wait_until(lambda: host.result('main') is not None)
    host.command('main', 'inject_ng')
    assert wait_until(lambda: host.channel_view('main')['sop']['halted'])
    assert wait_until(lambda: any(entry.kind == 'ng' for entry in host.alarms.entries()))
    entry = next(entry for entry in host.alarms.entries() if entry.kind == 'ng')
    assert entry.thumbnail is not None
    host.acknowledge(entry.id)
    assert host.alarms.get(entry.id).status == 'ack'
    host.command('main', 'release')
    assert wait_until(lambda: not host.channel_view('main')['sop']['halted'])
    assert changes


def test_simulated_stream_loss_raises_stream_alarm_and_recovers(host):
    assert wait_until(lambda: host.channel_view('main')['state'] == 'connected')
    host.simulate_loss('main', 0.5)
    assert wait_until(lambda: any(entry.kind == 'stream' for entry in host.alarms.entries()))
    assert wait_until(
        lambda: host.channel_view('main')['state'] == 'connected' and host.channel_view('main')['reconnects'] == 1
    )


def test_stream_loss_pauses_sop_timing(host):
    assert wait_until(lambda: host.channel_view('main')['state'] == 'connected')
    host.simulate_loss('main', 1.0)
    assert wait_until(lambda: host.channel_view('main')['sop']['paused'])
    assert '计时暂停' in host.channel_view('main')['sop']['cycle_text']
    assert wait_until(lambda: not host.channel_view('main')['sop']['paused'])


def test_view_is_plain_data(host):
    assert wait_until(lambda: host.result('main') is not None)
    view = host.view()
    assert view['title'] == 'SOP 演示工位'
    assert set(view['alarms']) == {'version', 'counts'}
    channel = view['channels'][0]
    assert 'rtsp' not in str(channel['sources']) or '***' in str(channel['sources'])

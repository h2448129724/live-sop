import json
import time

import numpy as np

from livesop.core.alarms import AlarmBook
from livesop.core.engine import AlarmEvent
from livesop.core.overlay import Box
from tests.conftest import FakeClock


def test_max_entries_drops_oldest():
    book = AlarmBook(None, max_entries=3, throttle_s=0)
    for index in range(5):
        book.add('main', AlarmEvent('ng', f'告警 {index}', snapshot=False))
    titles = [entry.title for entry in book.entries()]
    assert titles == ['告警 4', '告警 3', '告警 2']


def test_throttle_same_alarm():
    clock = FakeClock()
    book = AlarmBook(None, throttle_s=10, clock=clock)
    assert book.add('main', AlarmEvent('ng', '放置 NG', snapshot=False)) is not None
    assert book.add('main', AlarmEvent('ng', '放置 NG', snapshot=False)) is None
    assert book.add('other', AlarmEvent('ng', '放置 NG', snapshot=False)) is not None  # 别的通道不受影响
    clock.advance(11)
    assert book.add('main', AlarmEvent('ng', '放置 NG', snapshot=False)) is not None


def test_handling_changes_status_and_version():
    changes = []
    book = AlarmBook(None, throttle_s=0, on_change=lambda: changes.append(1))
    first = book.add('main', AlarmEvent('ng', 'a', snapshot=False))
    second = book.add('main', AlarmEvent('ng', 'b', snapshot=False))
    version = book.version
    book.acknowledge(first.id)
    book.mark_false_positive(second.id)
    assert book.get(first.id).status == 'ack' and book.get(second.id).status == 'false_positive'
    assert book.version == version + 2
    assert book.counts() == {'new': 0, 'ack': 1, 'false_positive': 1}
    assert len(changes) == 4


def test_snapshot_and_journal_written(tmp_path):
    book = AlarmBook(tmp_path, throttle_s=0)
    image = np.zeros((90, 160, 3), np.uint8)
    entry = book.add('main', AlarmEvent('ng', '放置 NG', '漏拿'), image, (Box(0.1, 0.1, 0.4, 0.4, 'hand', 'ok'),))
    assert entry.thumbnail is not None and entry.thumbnail.shape[1] <= 240
    book.acknowledge(entry.id, operator='张三')
    book.close()
    assert entry.snapshot_path and (tmp_path / 'snapshots').exists()
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline and not (tmp_path / 'alarms.jsonl').exists():
        time.sleep(0.02)
    lines = [json.loads(line) for line in (tmp_path / 'alarms.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [line['action'] for line in lines] == ['raised', 'handled']
    assert lines[1]['status'] == 'ack' and lines[1]['operator'] == '张三'
    from pathlib import Path

    assert Path(entry.snapshot_path).is_file()

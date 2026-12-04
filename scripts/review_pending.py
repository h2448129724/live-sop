"""待定槽口图二选一。在浏览器里打开，点「没片」或「有片」。

    python scripts/review_pending.py

选中的图会从 data/wafer_review/待定 挪到对应文件夹。1 没片，2 有片，退格撤销。
"""

from __future__ import annotations

import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / 'data' / 'wafer_review'
PENDING = REVIEW / '待定'
LABELS = ('没片', '有片')
PORT = 8765
_NAME = re.compile(r'槽(\d+)_(\d+(?:\.\d+)?)秒\.jpg$')
_undo: list[tuple[Path, Path]] = []

PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>复核待定</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; font: 16px/1.4 "PingFang SC", "Microsoft YaHei", sans-serif;
         background: #121416; color: #e8eaed; }
  main { max-width: 720px; margin: 0 auto; padding: 20px 16px 32px; }
  h1 { font-size: 18px; font-weight: 600; margin: 0 0 8px; }
  #meta { color: #9aa0a6; min-height: 1.4em; margin: 0 0 12px; }
  .frame { background: #1c1f24; border-radius: 12px; min-height: 280px;
           display: flex; align-items: center; justify-content: center; }
  img { max-width: 100%; max-height: 62vh; image-rendering: pixelated; }
  .actions { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 16px; }
  button { font: inherit; border: 0; border-radius: 10px; padding: 16px 12px; cursor: pointer; }
  #empty { background: #3c4043; color: #fff; }
  #present { background: #1e8e3e; color: #fff; }
  #empty:hover { background: #4e5256; }
  #present:hover { background: #188038; }
  kbd { font: 12px ui-monospace, monospace; opacity: 0.75; margin-left: 6px; }
  .bar { display: flex; justify-content: space-between; align-items: center; margin-top: 14px; color: #9aa0a6; }
  #undo { background: transparent; color: #9aa0a6; padding: 8px 0; }
  #done { display: none; padding: 48px 0; text-align: center; color: #9aa0a6; }
</style>
</head>
<body>
<main>
  <h1>待定复核</h1>
  <p id="meta"></p>
  <div class="frame"><img id="pic" alt=""></div>
  <p id="done">这一批看完了。</p>
  <div class="actions" id="actions">
    <button id="empty" type="button">没片<kbd>1</kbd></button>
    <button id="present" type="button">有片<kbd>2</kbd></button>
  </div>
  <div class="bar">
    <button id="undo" type="button">撤销<kbd>⌫</kbd></button>
    <span id="counts"></span>
  </div>
</main>
<script>
const pic = document.getElementById('pic');
const meta = document.getElementById('meta');
const done = document.getElementById('done');
const actions = document.getElementById('actions');
const counts = document.getElementById('counts');
let current = null;
let busy = false;

function show(state) {
  counts.textContent = `没片 ${state.empty}　有片 ${state.present}　待定 ${state.left}`;
  if (state.done) {
    current = null;
    pic.removeAttribute('src');
    pic.parentElement.style.display = 'none';
    actions.style.display = 'none';
    done.style.display = 'block';
    meta.textContent = '待定里没有图了';
    return;
  }
  current = state.name;
  pic.parentElement.style.display = 'flex';
  actions.style.display = 'grid';
  done.style.display = 'none';
  pic.src = '/img?name=' + encodeURIComponent(state.name) + '&t=' + Date.now();
  pic.alt = state.caption;
  meta.textContent = `${state.caption}　还剩 ${state.left} 张`;
}

async function load() {
  show(await (await fetch('/api/next')).json());
}

async function choose(label) {
  if (!current || busy) return;
  busy = true;
  const response = await fetch('/api/label', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({name: current, label})
  });
  busy = false;
  show(await response.json());
}

async function undo() {
  if (busy) return;
  busy = true;
  const response = await fetch('/api/undo', {method: 'POST'});
  busy = false;
  show(await response.json());
}

document.getElementById('empty').onclick = () => choose('没片');
document.getElementById('present').onclick = () => choose('有片');
document.getElementById('undo').onclick = undo;
document.addEventListener('keydown', (event) => {
  if (event.repeat || event.metaKey || event.ctrlKey || event.altKey) return;
  if (event.key === '1') choose('没片');
  else if (event.key === '2') choose('有片');
  else if (event.key === 'Backspace') { event.preventDefault(); undo(); }
});
load();
</script>
</body>
</html>
"""


def _sort_key(path: Path) -> tuple[int, float, str]:
    match = _NAME.fullmatch(path.name)
    if match is None:
        return (99, 0.0, path.name)
    slot, stamp = match.groups()
    return (int(slot), float(stamp), path.name)


def _pending() -> list[Path]:
    if not PENDING.is_dir():
        return []
    return sorted((path for path in PENDING.glob('*.jpg') if path.is_file()), key=_sort_key)


def _caption(name: str) -> str:
    match = _NAME.fullmatch(name)
    if match is None:
        return name
    slot, stamp = match.groups()
    return f'槽{slot}　{float(stamp):.1f} 秒'


def _counts() -> dict[str, int]:
    left = len(_pending())
    return {
        'left': left,
        'empty': _folder_count('没片'),
        'present': _folder_count('有片'),
    }


def _folder_count(folder: str) -> int:
    directory = REVIEW / folder
    if not directory.is_dir():
        return 0
    return sum(1 for path in directory.glob('*.jpg') if path.is_file())


def _state() -> dict:
    pending = _pending()
    state = {'done': not pending, **_counts()}
    if pending:
        state['name'] = pending[0].name
        state['caption'] = _caption(pending[0].name)
    return state


def _safe_pending(name: str) -> Path:
    base = Path(unquote(name)).name
    if base != name and base != unquote(name):
        raise ValueError(name)
    if not base.endswith('.jpg') or base.startswith('.'):
        raise ValueError(base)
    path = (PENDING / base).resolve()
    if path.parent != PENDING.resolve():
        raise ValueError(base)
    return path


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: dict, code: int = 200) -> None:
        self._send(code, json.dumps(payload, ensure_ascii=False).encode(), 'application/json; charset=utf-8')

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == '/':
            self._send(200, PAGE.encode(), 'text/html; charset=utf-8')
            return
        if parsed.path == '/api/next':
            self._json(_state())
            return
        if parsed.path == '/img':
            name = parse_qs(parsed.query).get('name', [''])[0]
            try:
                path = _safe_pending(name)
            except ValueError:
                self._send(400, b'', 'text/plain')
                return
            if not path.is_file():
                self._send(404, b'', 'text/plain')
                return
            self._send(200, path.read_bytes(), 'image/jpeg')
            return
        self._send(404, b'', 'text/plain')

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get('Content-Length', '0'))
        raw = self.rfile.read(length) if length else b'{}'
        try:
            payload = json.loads(raw.decode() or '{}')
        except json.JSONDecodeError:
            self._json({'error': '坏的请求'}, 400)
            return
        if self.path == '/api/label':
            self._label(str(payload.get('name', '')), str(payload.get('label', '')))
            return
        if self.path == '/api/undo':
            self._undo()
            return
        self._send(404, b'', 'text/plain')

    def _label(self, name: str, label: str) -> None:
        if label not in LABELS:
            self._json({'error': '只能选没片或有片'}, 400)
            return
        try:
            source = _safe_pending(name)
        except ValueError:
            self._json({'error': '找不到这张图'}, 400)
            return
        if not source.is_file():
            self._json(_state())
            return
        target_dir = REVIEW / label
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / source.name
        source.replace(target)
        _undo.append((target, source))
        self._json(_state())

    def _undo(self) -> None:
        if not _undo:
            self._json(_state())
            return
        target, source = _undo.pop()
        if target.is_file():
            source.parent.mkdir(parents=True, exist_ok=True)
            target.replace(source)
        self._json(_state())


def main() -> None:
    PENDING.mkdir(parents=True, exist_ok=True)
    for folder in LABELS:
        (REVIEW / folder).mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(('127.0.0.1', PORT), Handler)
    print(f'打开 http://127.0.0.1:{PORT}  待定 {len(_pending())} 张')
    print('1 没片，2 有片，退格撤销。Ctrl+C 结束。')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()


if __name__ == '__main__':
    main()

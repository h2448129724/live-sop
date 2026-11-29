"""日志：按天切文件，写在数据目录的 ``logs/`` 下，日志行带线程名。只在入口调用一次。"""

from __future__ import annotations

import logging
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

FORMAT = '%(asctime)s %(levelname)s %(name)s [%(threadName)s] %(message)s'


def init_logging(data_dir: Path, *, console: bool = True, level: int = logging.INFO) -> Path:
    root = logging.getLogger()
    log_dir = Path(data_dir) / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / 'app.log'
    if any(getattr(handler, 'baseFilename', None) == str(path) for handler in root.handlers):
        return path
    root.setLevel(level)
    formatter = logging.Formatter(FORMAT)
    file_handler = TimedRotatingFileHandler(path, when='midnight', backupCount=30, encoding='utf-8')
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)
    if console:
        stream = logging.StreamHandler()
        stream.setFormatter(formatter)
        root.addHandler(stream)
    return path


__all__ = ['init_logging']

"""统一日志：一行能看出时间、级别、模块、消息。"""

from __future__ import annotations

import logging
import sys
from typing import IO

FORMAT = "%(asctime)s %(levelname)-5s %(name)s | %(message)s"
DATEFMT = "%Y-%m-%d %H:%M:%S"
ROOT_NAME = "studypilot"


def setup(level: int = logging.INFO, stream: IO[str] | None = None) -> None:
    """初始化日志。重复调用是安全的：会替换掉之前的 handler。"""
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(logging.Formatter(FORMAT, DATEFMT))

    root = logging.getLogger(ROOT_NAME)
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)
    # 不往 Python 全局 root 冒泡，避免第三方库的日志重复打印
    root.propagate = False


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"{ROOT_NAME}.{name}")

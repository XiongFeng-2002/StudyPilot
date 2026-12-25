"""启动检查：外部依赖存在性，以及缺了怎么装（人话提示）。

检查项包括 ffmpeg / ffprobe 是否存在，并在缺失时给出可读提示。
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from typing import Callable, Sequence

FFMPEG_HINT = (
    "安装 ffmpeg 并把它加进 PATH："
    "winget install Gyan.FFmpeg，或 scoop install ffmpeg；装完重开终端再跑一次。"
)

REQUIRED_TOOLS: tuple[tuple[str, str], ...] = (
    ("ffmpeg", FFMPEG_HINT),
    ("ffprobe", FFMPEG_HINT),
)


@dataclass(frozen=True)
class Problem:
    what: str
    detail: str
    hint: str


def check_tools(which: Callable[[str], str | None] | None = None) -> list[Problem]:
    """检查必需的外部可执行文件是否在 PATH 里。"""
    finder = which or shutil.which
    problems: list[Problem] = []
    for tool, hint in REQUIRED_TOOLS:
        if finder(tool) is None:
            problems.append(Problem(what=tool, detail=f"PATH 里找不到 {tool}", hint=hint))
    return problems


def format_problems(problems: Sequence[Problem]) -> str:
    lines: list[str] = []
    for p in problems:
        lines.append(f"✗ {p.what}：{p.detail}")
        lines.append(f"   怎么办：{p.hint}")
    return "\n".join(lines)

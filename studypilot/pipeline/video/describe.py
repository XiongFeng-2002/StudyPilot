"""帧组画面描述。

每个帧组 → VLM 看组内 3–5 帧 → 组级画面描述 → 写回 frame_groups.description。
失败（重试耗尽）→ 该组 description 标记 MISSING_DESCRIPTION，流程继续。

并发：线程池只跑 VLM 网络调用，SQLite 写回留在主线程（避免多线程写同一连接）。
"""

from __future__ import annotations

import base64
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from ...config import LlmConfig
from ...errors import ParamError, StudyPilotError
from ...llm import LLMClient
from ...net.retry import call_with_retry
from ...storage import repository

MISSING_DESCRIPTION = "[缺画面]"

_PROMPT = (
    "你是视频画面描述助手。下面是同一话题内连续抽取的几帧画面，"
    "请用简洁的语言描述画面内容（如板书、公式、图表、代码、演示操作等）。"
    "只描述画面，不要总结、不要评价、不要延伸。"
)


@dataclass(frozen=True)
class DescribeResult:
    described: int
    missing: int


def describe_frame_groups(
    conn: sqlite3.Connection,
    material_id: int,
    config: LlmConfig,
    *,
    max_concurrency: int = 2,
    segment_index: int | None = None,
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> DescribeResult:
    """按段归属描述未完成组；不指定段时处理全材料，旧区间参数须匹配原计划。"""
    if (start_ms is None) != (end_ms is None):
        raise ParamError("起止时间必须一起提供", step="vlm.describe")
    if segment_index is not None or start_ms is not None:
        matching = [
            s for s in repository.list_topic_segments(conn, material_id)
            if (segment_index is None or s["segment_index"] == segment_index)
            and (start_ms is None or (s["start_ms"], s["end_ms"]) == (start_ms, end_ms))
        ]
        if len(matching) != 1:
            raise ParamError("没有唯一对应的原分段计划，请提供正确的段序号", step="vlm.describe")
        segment_index = matching[0]["segment_index"]
    groups = repository.list_frame_groups(conn, material_id, segment_index=segment_index)
    pending = [g for g in groups if g["description"] is None]
    if not pending:
        return DescribeResult(0, 0)

    frames_by_group: dict[int, list[dict]] = {}
    for f in repository.list_frames(conn, material_id, segment_index=segment_index):
        frames_by_group.setdefault(f["group_id"], []).append(f)

    client = LLMClient(config)

    def _describe_one(group: dict) -> tuple[int, str]:
        frames = frames_by_group.get(group["id"], [])
        return group["id"], _call_vlm(client, config, frames)

    with ThreadPoolExecutor(max_workers=max_concurrency) as ex:
        results = list(ex.map(_describe_one, pending))

    described = 0
    missing = 0
    for group_id, desc in results:
        repository.update_frame_group(
            conn,
            group_id,
            description=desc,
            model=config.vlm_model if desc != MISSING_DESCRIPTION else None,
        )
        if desc != MISSING_DESCRIPTION:
            described += 1
        else:
            missing += 1

    return DescribeResult(described, missing)


def _call_vlm(client: LLMClient, config: LlmConfig, frames: list[dict], *, prompt=_PROMPT) -> str:
    """对一组帧调 VLM，返回画面描述；空组或失败返回 MISSING_DESCRIPTION。"""
    if not frames:
        return MISSING_DESCRIPTION
    try:
        content: list[dict] = [{"type": "text", "text": prompt}]
        for f in frames:
            uri = _to_data_uri(Path(f["image_path"]))
            content.append({"type": "image_url", "image_url": {"url": uri}})
    except (OSError, TypeError, ValueError):
        return MISSING_DESCRIPTION  # 帧文件丢失 / 路径非法，等同缺画面
    messages = [{"role": "user", "content": content}]

    def _call() -> str:
        return client.invoke(messages, model=config.vlm_model)

    try:
        return call_with_retry(_call, attempts=2, base_delay=1.0, step="vlm.describe", service="视觉模型")
    except StudyPilotError:
        return MISSING_DESCRIPTION


def _to_data_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode()
    return f"data:image/png;base64,{b64}"

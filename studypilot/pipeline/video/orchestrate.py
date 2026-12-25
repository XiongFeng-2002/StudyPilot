"""段处理编排。

按段并发：抽帧 → VLM 描述 → 段摘要 → 落 notes。每段独立连接指向同一文件库，
写锁靠 busy_timeout 排队。完整摘要在就跳段，未完成段会核对完整帧组，
描述在就跳过 VLM。摘要和 point 条目同事务提交，帧缓存保留供描述及续跑使用。
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path

from ...config import LlmConfig
from ...errors import DataError, ParamError, QuotaError, StudyPilotError
from ...net.budget import BudgetExceeded
from ...storage import repository
from ...storage.db import connect
from ..notes import SegmentSummary, _parse_summary, _restore_stage_notes, prepare_notes_for_resume, summarize_segment
from .describe import describe_frame_groups
from .frames import MAX_SEGMENT_FRAMES, extract_frames_for_segment
from .segment import TopicSegment


class SegmentOutcome(str, Enum):
    DONE = "done"
    SKIPPED = "skipped"
    FAILED = "failed"


@dataclass(frozen=True)
class OrchestrateResult:
    done: int
    skipped: int
    failed: int


def orchestrate_segments(
    video: str | Path,
    db_path: str | Path,
    material_id: int,
    segments: list[TopicSegment],
    config: LlmConfig,
    *,
    max_concurrency: int = 2,
    frames_dir: str | Path | None = None,
    max_frames_per_segment: int = MAX_SEGMENT_FRAMES,
    max_model_calls: int = 124,
    on_progress: Callable[[int, int], None] | None = None,
) -> OrchestrateResult:
    """按段并发处理；每段独立连接，幂等跳过，返回 done/skipped/failed 计数。"""
    if not 1 <= max_concurrency <= 3 or max_frames_per_segment < 0 or max_model_calls < 0:
        raise ParamError("并发数须为 1–3，段护栏不能为负数", step="video.orchestrate")
    conn = connect(db_path)
    try:
        plan = repository.list_topic_segments(conn, material_id)
    finally:
        conn.close()
    indexed = []
    for segment in segments:
        matching = [s for s in plan if (s["start_ms"], s["end_ms"], s["topic"]) ==
                    (segment.start_ms, segment.end_ms, segment.topic)]
        if len(matching) != 1:
            raise ParamError("输入段没有唯一对应的原计划，请先完成分段", step="video.orchestrate")
        indexed.append((matching[0]["segment_index"], segment))
    if len({index for index, _ in indexed}) != len(indexed):
        raise ParamError("不能重复派发同一段", step="video.orchestrate")
    cache_dir = Path(frames_dir) if frames_dir is not None else Path(db_path).resolve().parent / "frames"
    total = len(segments)
    completed = 0
    lock = threading.Lock()

    def _run(item: tuple[int, TopicSegment]) -> SegmentOutcome:
        nonlocal completed
        segment_index, segment = item
        conn = connect(db_path)
        try:
            outcome = _process_segment(
                video, conn, material_id, segment_index, segment, config, cache_dir,
                max_frames_per_segment, max_model_calls,
            )
        finally:
            conn.close()
        with lock:
            completed += 1
            if on_progress is not None:
                on_progress(completed, total)
        return outcome

    with ThreadPoolExecutor(max_workers=max_concurrency) as ex:
        outcomes = list(ex.map(_run, indexed))

    return OrchestrateResult(
        done=outcomes.count(SegmentOutcome.DONE),
        skipped=outcomes.count(SegmentOutcome.SKIPPED),
        failed=outcomes.count(SegmentOutcome.FAILED),
    )


def _process_segment(
    video: str | Path,
    conn,
    material_id: int,
    segment_index: int,
    segment: TopicSegment,
    config: LlmConfig,
    cache_dir: Path,
    max_frames_per_segment: int,
    max_model_calls: int,
) -> SegmentOutcome:
    """处理一段：幂等判断 → 字幕 → 抽帧 → 描述 → 摘要 → 落 notes。"""
    try:
        if _segment_summary_done(conn, material_id, segment_index):
            return SegmentOutcome.SKIPPED

        prepare_notes_for_resume(conn, material_id)
        transcript = _segment_transcript(conn, material_id, segment)

        extract_frames_for_segment(
            video, conn, material_id, segment.start_ms, segment.end_ms, cache_dir,
            segment_index=segment_index,
        )
        groups = repository.list_frame_groups(conn, material_id, segment_index=segment_index)
        frames = repository.list_frames(conn, material_id, segment_index=segment_index)
        # 已有重试上界：每个未描述组最多 2 次，摘要最多 2 轮、每轮 2 次。
        call_bound = 2 * sum(g["description"] is None for g in groups) + 4
        if len(frames) > max_frames_per_segment or call_bound > max_model_calls:
            raise DataError("本段超过帧数或模型调用护栏", step="video.orchestrate")

        describe_frame_groups(
            conn, material_id, config,
            segment_index=segment_index,
        )

        descriptions = _segment_descriptions(conn, material_id, segment_index)
        plan = repository.list_topic_segments(conn, material_id)

        def mark_failed(result):
            repository.record_note_failure(conn, material_id, [(segment.topic, segment.start_ms)],
                                           skill_name=result.skill_name, skill_version=result.skill_version,
                                           expected_segments=[s for s in plan if s["segment_index"] == segment_index])

        summary = summarize_segment(transcript, descriptions, config, mark_failed=mark_failed)
        if summary is None:
            return SegmentOutcome.FAILED
        saved = _store_segment_summary(conn, material_id, segment_index, summary)
        return SegmentOutcome.DONE if saved else SegmentOutcome.SKIPPED
    except (ParamError, QuotaError, BudgetExceeded):
        raise
    except (StudyPilotError, sqlite3.Error):
        return SegmentOutcome.FAILED


def _segment_summary_done(conn, material_id: int, segment_index: int) -> bool:
    """只有原计划中可解析的完整摘要才是完成依据，notes 不参与判断。"""
    row = conn.execute(
        "SELECT summary_json FROM topic_segments WHERE material_id=? AND segment_index=?",
        (material_id, segment_index),
    ).fetchone()
    return row is not None and row["summary_json"] is not None and _parse_summary(row["summary_json"]) is not None


def _segment_transcript(conn, material_id: int, segment: TopicSegment) -> str:
    """该段区间内的字幕拼接。"""
    in_segment = [
        s for s in repository.list_transcript_segments(conn, material_id)
        if segment.start_ms <= s["start_ms"] < segment.end_ms
    ]
    return "\n".join(s["text"] for s in in_segment)


def _segment_descriptions(conn, material_id: int, segment_index: int) -> list[str]:
    """按明确段归属读取描述，重叠区间不借用其他段的组。"""
    in_segment = repository.list_frame_groups(conn, material_id, segment_index=segment_index)
    return [g["description"] or "" for g in in_segment]


def _store_segment_summary(
    conn,
    material_id: int,
    segment_index: int,
    summary: SegmentSummary,
) -> bool:
    """完整摘要和段条目同事务提交；重复提交不覆盖已完成结果。"""
    payload = json.dumps(asdict(summary), ensure_ascii=False)
    if _parse_summary(payload) is None:
        raise DataError("段摘要不符合结构契约", step="video.orchestrate")
    with conn:
        # 先取得写锁再判断，防止两个提交者插入重复条目。
        cursor = conn.execute(
            "UPDATE topic_segments SET summary_json=summary_json WHERE material_id=? AND segment_index=?",
            (material_id, segment_index),
        )
        if cursor.rowcount != 1:
            raise ParamError("原分段计划不存在", step="video.orchestrate")
        if _segment_summary_done(conn, material_id, segment_index):
            return False
        conn.execute(
            "UPDATE topic_segments SET summary_json=? WHERE material_id=? AND segment_index=?",
            (payload, material_id, segment_index),
        )
        plan = repository.list_topic_segments(conn, material_id)
        # 补跑期间若提交了旧版合并，提交新摘要时也必须撤销它。
        _restore_stage_notes(conn, material_id, plan)
        start_ms = next(s["start_ms"] for s in plan if s["segment_index"] == segment_index)
        conn.execute("DELETE FROM notes WHERE material_id=? AND start_ms=?", (material_id, start_ms))
        # 同起点的段一起重建临时条目，避免删除另一段的已提交要点。
        entries = []
        for row in plan:
            if row["start_ms"] != start_ms or row["summary_json"] is None:
                continue
            parsed = _parse_summary(row["summary_json"])
            if parsed is not None:
                entries.extend((material_id, parsed.topic, point, start_ms, time.time(), parsed.skill_name, parsed.skill_version, parsed.prompt_version)
                               for point in parsed.points)
        conn.executemany(
            "INSERT INTO notes (material_id, section, text, start_ms, created_at, skill_name, skill_version, prompt_version) VALUES (?, ?, ?, ?, ?, ?, ?, ?)", entries,
        )
    return True

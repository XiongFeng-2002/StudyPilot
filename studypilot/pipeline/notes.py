"""笔记生成、完整段摘要与最终合并。"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass

from ..config import LlmConfig
from ..errors import DataError, NetworkError, ParamError, QuotaError
from ..llm import LLMClient
from ..net.budget import BudgetExceeded
from ..net.retry import call_with_retry
from ..skills.video import checked_video_output, parse_output, retry_prompt, video_generation
from ..storage import repository
from .video.segment import TopicSegment


@dataclass(frozen=True)
class SegmentSummary:
    topic: str
    summary: str
    points: list[str]
    skill_name: str | None = None
    skill_version: str | None = None
    prompt_version: str | None = None


def summarize_segment(
    transcript: str,
    frame_descriptions: list[str],
    config: LlmConfig,
    *,
    generation=None,
    mark_failed=None,
) -> SegmentSummary | None:
    """把"本段字幕 + 各帧组画面描述"合成结构化摘要；失败返回 None（该段标记异常）。"""
    if not transcript.strip():
        raise DataError("本段字幕为空，不能做段摘要", step="notes.summarize", service="模型服务")
    generation = video_generation("segment", generation)
    prompt = generation["prompt"].format(
        transcript=transcript,
        descriptions=_fmt_descriptions(frame_descriptions),
    )
    client = LLMClient(config)

    model_kwargs = {"model": config.text_model}
    if config.summary_enable_thinking is not None:
        model_kwargs["extra_body"] = {"enable_thinking": config.summary_enable_thinking}

    def generate(errors):
        raw = call_with_retry(
            lambda: client.invoke([{"role": "user", "content": retry_prompt(prompt, errors)}], **model_kwargs),
            attempts=2, base_delay=1.0, step="notes.summarize", service="模型服务",
        )
        return parse_output(raw)

    try:
        result = checked_video_output(generation, "segment", generate, mark_failed or (lambda result: None))
    except (ParamError, QuotaError, BudgetExceeded):
        raise
    except NetworkError:
        return None
    if not result.passed:
        return None
    data = result.value
    return SegmentSummary(data["topic"].strip(), data["summary"].strip(), [p.strip() for p in data["points"]],
                          result.skill_name, result.skill_version, result.prompt_version)


def _parse_summary(raw: str) -> SegmentSummary | None:
    """解析段摘要 JSON，schema 不符返回 None。"""
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    if not all(k in data for k in ("topic", "summary", "points")):
        return None
    if not isinstance(data["topic"], str) or not isinstance(data["summary"], str):
        return None
    if not isinstance(data["points"], list) or not all(isinstance(p, str) for p in data["points"]):
        return None
    provenance = (data.get("skill_name"), data.get("skill_version"))
    if provenance != (None, None) and any(not isinstance(v, str) or not v.strip() for v in provenance):
        return None
    prompt_version = data.get("prompt_version")
    if prompt_version is not None and (not isinstance(prompt_version, str) or not prompt_version.strip()):
        return None
    return SegmentSummary(
        topic=data["topic"].strip(),
        summary=data["summary"].strip(),
        points=[p.strip() for p in data["points"]],
        skill_name=provenance[0], skill_version=provenance[1], prompt_version=prompt_version,
    )


def _fmt_descriptions(descriptions: list[str]) -> str:
    clean = ["[缺画面]" if not d else d for d in descriptions]
    if not clean:
        return "（无画面描述，摘要以字幕为主）"
    return "\n".join(f"- {d}" for d in clean)


@dataclass(frozen=True)
class MergeResult:
    note_count: int
    section_count: int


def merge_notes(
    conn: sqlite3.Connection,
    material_id: int,
    segments: list[TopicSegment],
    config: LlmConfig,
    *,
    generation=None,
) -> MergeResult:
    """用原计划中的完整摘要合并；最终笔记与完成标记同事务提交。"""
    material = repository.get_material(conn, material_id)
    if material is None:
        raise ParamError("材料不存在", step="notes.merge")
    if material["notes_merged_at"] is not None:
        return _merge_result(conn, material_id)
    plan = repository.list_topic_segments(conn, material_id)
    if not plan:
        if not segments and not repository.list_notes(conn, material_id):
            return MergeResult(0, 0)
        raise DataError("没有原分段计划，旧笔记不能代替完整摘要，请主动重做", step="notes.merge")
    if segments != [TopicSegment(s["start_ms"], s["end_ms"], s["topic"]) for s in plan]:
        raise ParamError("合并输入必须与完整原分段计划一致", step="notes.merge")
    inputs = [(s, summary) for s in plan if (summary := _saved_summary(s)) is not None]
    inputs.sort(key=lambda item: (item[0]["start_ms"], item[0]["segment_index"]))
    entries: list[tuple[str, str, int]] = []
    if inputs:
        generation = video_generation("merge", generation)
        prompt = generation["prompt"].format(notes_text=_fmt_summaries(inputs))
        client = LLMClient(config, timeout=180.0)

        def generate(errors):
            raw = call_with_retry(
                lambda: client.invoke([{"role": "user", "content": retry_prompt(prompt, errors)}], model=config.text_model),
                attempts=2, base_delay=1.0, step="notes.merge", service="模型服务",
            )
            return parse_output(raw)

        def mark_failed(result):
            repository.record_note_failure(conn, material_id, [(s["topic"], s["start_ms"]) for s in plan],
                                           skill_name=result.skill_name, skill_version=result.skill_version,
                                           prompt_version=result.prompt_version,
                                           expected_segments=plan)

        try:
            result = checked_video_output(generation, "merge", generate, mark_failed,
                                          starts=tuple(s["start_ms"] for s, _ in inputs))
        except NetworkError:
            repository.record_note_failure(conn, material_id, [(s["topic"], s["start_ms"]) for s in plan],
                expected_segments=plan, skill_name=generation.get("name"), skill_version=generation.get("version"),
                prompt_version=generation.get("prompt_version"))
            raise
        if not result.passed:
            raise DataError("笔记合并失败：模型输出不符合 schema", step="notes.merge", service="模型服务")
        for section in result.value:
            for item in section["items"]:
                entries.append((section["section"].strip(), item["text"].strip(), inputs[item["seg_index"]][0]["start_ms"]))
    entries += _annotate_entries(conn, material_id, plan, {s["segment_index"] for s, _ in inputs})
    entries.sort(key=lambda e: e[2])  # 按时间单调
    repository.replace_notes(conn, material_id, entries, mark_merged=True, expected_segments=plan,
                             skill_name=result.skill_name if inputs else None,
                             skill_version=result.skill_version if inputs else None,
                             prompt_version=result.prompt_version if inputs else None)
    return _merge_result(conn, material_id)


def _saved_summary(row: dict) -> SegmentSummary | None:
    return _parse_summary(row["summary_json"]) if row["summary_json"] is not None else None


def _merge_result(conn: sqlite3.Connection, material_id: int) -> MergeResult:
    notes = repository.list_notes(conn, material_id)
    return MergeResult(len(notes), len({n["section"] for n in notes}))


def _fmt_summaries(inputs: list[tuple[dict, SegmentSummary]]) -> str:
    return "\n".join(
        f"[{i}] [{row['start_ms']}-{row['end_ms']}ms] "
        + json.dumps({"topic": summary.topic, "summary": summary.summary, "points": summary.points}, ensure_ascii=False)
        for i, (row, summary) in enumerate(inputs)
    )


def prepare_notes_for_resume(conn: sqlite3.Connection, material_id: int) -> bool:
    """未完成段补跑前撤掉旧最终笔记，恢复已完成段的临时要点。"""
    with conn:
        cursor = conn.execute(
            "UPDATE materials SET notes_merged_at=notes_merged_at WHERE id=?", (material_id,),
        )
        if cursor.rowcount != 1:
            raise ParamError("材料不存在", step="notes.resume")
        plan = repository.list_topic_segments(conn, material_id)
        if not plan:
            raise DataError("没有原分段计划，请主动重做", step="notes.resume")
        if all(_saved_summary(row) is not None for row in plan):
            return False
        return _restore_stage_notes(conn, material_id, plan)


def _restore_stage_notes(conn: sqlite3.Connection, material_id: int, plan: list[dict]) -> bool:
    """调用方持有写事务；同时恢复临时条目与撤销旧合并/索引标记。"""
    material = repository.get_material(conn, material_id)
    if material["notes_merged_at"] is None and material["indexed_at"] is None:
        return False
    conn.execute("UPDATE materials SET notes_merged_at=NULL, indexed_at=NULL WHERE id=?", (material_id,))
    conn.execute("DELETE FROM notes WHERE material_id=?", (material_id,))
    entries = [
        (material_id, summary.topic, point, row["start_ms"], time.time(), summary.skill_name, summary.skill_version, summary.prompt_version)
        for row in plan if (summary := _saved_summary(row)) is not None for point in summary.points
    ]
    conn.executemany(
        "INSERT INTO notes (material_id, section, text, start_ms, created_at, skill_name, skill_version, prompt_version) VALUES (?, ?, ?, ?, ?, ?, ?, ?)", entries,
    )
    return True


def _annotate_entries(
    conn: sqlite3.Connection,
    material_id: int,
    plan: list[dict],
    completed: set[int],
) -> list[tuple[str, str, int]]:
    """代码追加缺画面/异常段的标注条目。"""
    entries: list[tuple[str, str, int]] = []
    missing = {
        g["segment_index"] for g in repository.list_frame_groups(conn, material_id)
        if g["description"] == "[缺画面]" and g["segment_index"] is not None
    }
    for s in plan:
        label = s["topic"] or f"[{s['start_ms']}ms]"
        if s["segment_index"] in missing:
            entries.append((label, "[画面缺失]", s["start_ms"]))
        if s["segment_index"] not in completed:
            entries.append((label, "[本节未完成]", s["start_ms"]))
    return entries

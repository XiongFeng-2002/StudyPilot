"""话题分段。

全片带序号转写 → 文本模型 → 分段点（序号指认）→ 代码查表取时间戳 →
保留合法话题边界并加重叠。模型输出非法重试一次，仍失败退回等分（10 分钟一段）。
最终计划原子落库；续跑直接复用边界与话题，不再次调用分段模型。

时间戳采用序号对齐：模型只报段序号，代码查表取 start_ms / end_ms，
不生成毫秒时间戳，避免漂移。
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass

from ...config import LlmConfig
from ...errors import DataError, ParamError, QuotaError, StudyPilotError
from ...llm import LLMClient
from ...net.retry import FallbackLog, call_with_retry
from ...storage import repository

OVERLAP_MS = 10_000          # 相邻段边界重叠 10 秒
EVEN_SPLIT_MS = 600_000      # 等分降级：10 分钟一段

_PROMPT_TEMPLATE = """你是视频内容分段助手。输入是带序号的字幕转写，每行格式「[序号] 文本（时间范围：起点-终点毫秒）」，序号从 0 递增。

请把全文分成若干话题段。每段输出起止序号（闭区间）和简短话题名。

要求：
- 如果全片是一段连贯内容，就只输出一段，不要硬切
- 约 2 分钟只是避免碎片化的参考，不是最短时长；同一连贯话题的短片段尽量合在一起
- 事件、对象或讨论条件明确切换时，即使不足 2 分钟也可独立成段，不要仅因时长短而合并
- start_seg_index / end_seg_index 必须取自输入的序号，不能编造
- 时间范围仅供判断长度，输出仍只引用序号，不自行生成时间戳
- 段与段之间连续覆盖全文：第一段从 0 开始，最后一段到最后一个序号结束，相邻段首尾相接
- topic 是简短话题名（几个字即可）
- 只输出一个 JSON 数组，不要 markdown、不要解释

以下是两个独立示例，演示话题连续性，不限定实际输入的段数。

示例一（同一话题的讲解、演示与练习）：
[0] 在电子表格中，对一列数字求和可以使用求和函数。（时间范围：0-18000毫秒）
[1] 选中结果单元格，输入求和公式并指定这列数字的范围。（时间范围：18000-42000毫秒）
[2] 接着用另一列数字练习，仍然使用同样的求和方法。（时间范围：42000-60000毫秒）
→ [{{"start_seg_index": 0, "end_seg_index": 2, "topic": "求和函数的使用"}}]

示例二（明确转向另一项教学目标）：
[0] 今天先学习如何给文档添加页码。（时间范围：0-16000毫秒）
[1] 打开页码设置，选择页码显示在页面底部。（时间范围：16000-35000毫秒）
[2] 下面改讲文件备份：把重要文件复制到独立的备份位置。（时间范围：35000-50000毫秒）
→ [{{"start_seg_index": 0, "end_seg_index": 1, "topic": "添加页码"}}, {{"start_seg_index": 2, "end_seg_index": 2, "topic": "文件备份"}}]

转写：
{transcript}
"""


@dataclass(frozen=True)
class TopicSegment:
    start_ms: int
    end_ms: int
    topic: str


@dataclass(frozen=True)
class SegmentResult:
    segments: list[TopicSegment]
    degraded: bool


def segment_material(
    conn: sqlite3.Connection,
    material_id: int,
    config: LlmConfig,
    *,
    fallback_log: FallbackLog | None = None,
) -> SegmentResult:
    """复用原计划，或把已转写材料分段后保存；模型失败退回等分。"""
    saved = repository.list_topic_segments(conn, material_id)
    if saved:
        result = SegmentResult(
            [TopicSegment(row["start_ms"], row["end_ms"], row["topic"]) for row in saved],
            degraded=all(row["topic"] == "" for row in saved),
        )
        if result.degraded and fallback_log is not None:
            fallback_log.record(
                step="segment",
                service="模型服务",
                kind="数据类",
                detail="复用已保存的等分分段计划",
            )
        return result

    segments = repository.list_transcript_segments(conn, material_id)
    if not segments:
        raise DataError(
            f"材料 {material_id} 还没有转写，先跑 ASR 再分段",
            step="segment",
            service="模型服务",
        )

    parsed = _segment_with_retry(segments, config)

    if parsed is not None:
        result = SegmentResult(_postprocess(parsed, segments), degraded=False)
    else:
        if fallback_log is not None:
            fallback_log.record(
                step="segment",
                service="模型服务",
                kind="数据类",
                detail="话题分段失败，退回等分",
            )
        total_ms = segments[-1]["end_ms"]
        result = SegmentResult(_apply_overlap(_even_split(total_ms), OVERLAP_MS, total_ms), degraded=True)

    repository.add_topic_segments(
        conn,
        material_id,
        [(i, segment.start_ms, segment.end_ms, segment.topic) for i, segment in enumerate(result.segments)],
    )
    return result


def _segment_with_retry(segments: list[dict], config: LlmConfig) -> list[tuple[int, int, str]] | None:
    """调模型分段：网络重试交给 call_with_retry；格式非法重试一次；配置/额度错误向上抛。

    返回 None 表示"拿不到合法分段"，由调用方降级等分。
    """
    transcript = "\n".join(
        f"[{i}] {s['text']}（时间范围：{s['start_ms']}-{s['end_ms']}毫秒）"
        for i, s in enumerate(segments)
    )
    prompt = _PROMPT_TEMPLATE.format(transcript=transcript)
    client = LLMClient(config)

    def _call() -> str:
        return client.invoke(
            [{"role": "user", "content": prompt}],
            model=config.text_model,
        )

    for _ in range(2):  # 首次 + 格式非法重试一次
        try:
            raw = call_with_retry(_call, attempts=3, base_delay=1.0, step="segment", service="模型服务")
        except (ParamError, QuotaError):
            raise  # 配置 / 额度错误：重试和降级都无意义，向上抛
        except StudyPilotError:
            return None  # 网络耗尽（call_with_retry 已重试），直接降级，不再重试
        parsed = _parse_segments(raw, len(segments))
        if parsed is not None:
            return parsed
    return None


def _parse_segments(raw: str, n_segments: int) -> list[tuple[int, int, str]] | None:
    """解析 [{start_seg_index, end_seg_index, topic}]；结构不符或序号非法返回 None。

    要求严格连续、覆盖 [0, n_segments-1] 全程，避免分段漏内容或重叠。
    """
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if not isinstance(data, list) or not data:
        return None

    segs: list[tuple[int, int, str]] = []
    for item in data:
        if not isinstance(item, dict):
            return None
        if not all(k in item for k in ("start_seg_index", "end_seg_index", "topic")):
            return None
        # 空话题保留给等分降级，使持久化计划能恢复 degraded 标记。
        topic = item["topic"]
        if not isinstance(topic, str) or not topic.strip():
            return None
        try:
            start = int(item["start_seg_index"])
            end = int(item["end_seg_index"])
        except (TypeError, ValueError):
            return None
        if start < 0 or end >= n_segments or start > end:
            return None
        segs.append((start, end, topic.strip()))

    segs.sort(key=lambda x: x[0])
    if segs[0][0] != 0 or segs[-1][1] != n_segments - 1:
        return None
    for i in range(len(segs) - 1):
        if segs[i][1] + 1 != segs[i + 1][0]:
            return None
    return segs


def _postprocess(parsed: list[tuple[int, int, str]], segments: list[dict]) -> list[TopicSegment]:
    """序号查表取时间戳并保留模型话题边界，再加入重叠。"""
    segs = [
        TopicSegment(
            start_ms=segments[start]["start_ms"],
            end_ms=segments[end]["end_ms"],
            topic=topic,
        )
        for start, end, topic in parsed
    ]
    total_ms = segments[-1]["end_ms"]
    return _apply_overlap(segs, OVERLAP_MS, total_ms)


def _apply_overlap(segs: list[TopicSegment], overlap_ms: int, total_ms: int) -> list[TopicSegment]:
    """每个段边界外扩 overlap_ms // 2，相邻段重叠 overlap_ms。"""
    half = overlap_ms // 2
    return [
        TopicSegment(
            start_ms=max(0, s.start_ms - half),
            end_ms=min(total_ms, s.end_ms + half),
            topic=s.topic,
        )
        for s in segs
    ]


def _even_split(total_ms: int) -> list[TopicSegment]:
    """等分降级：按 EVEN_SPLIT_MS 切，topic 为空。"""
    result: list[TopicSegment] = []
    cursor = 0
    while cursor < total_ms:
        end = min(cursor + EVEN_SPLIT_MS, total_ms)
        result.append(TopicSegment(cursor, end, ""))
        cursor = end
    return result

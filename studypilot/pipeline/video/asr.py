"""ASR 调用与切片编排。

单次调用：构造请求 → 解析 segments（片内 start/end）与全文 → 记录耗时。
切片编排：按静音切点切片 → 并发逐片转写 → 偏移拼接 → 落库 → 幂等跳过。
超时按音频时长动态算；网络类错误经 call_with_retry 退避重试。
"""

from __future__ import annotations

import shutil
import sqlite3
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import openai

from ...config import AsrConfig
from ...errors import DataError, ParamError, error_summary
from ...llm import _classify_openai_error  # openai 异常分类复用 LLM 网关的（都在 openai SDK 之上）
from ...net.retry import call_with_retry
from ...storage import repository
from .media import detect_silence, extract_audio_clip


@dataclass(frozen=True)
class AsrSegment:
    """一个转写段，时间戳单位毫秒（片内相对时间）。"""

    start_ms: int
    end_ms: int
    text: str


@dataclass(frozen=True)
class AsrResult:
    """一次转写的完整结果。"""

    text: str
    segments: list[AsrSegment]
    duration_ms: int
    elapsed_s: float


@dataclass(frozen=True)
class MaterialTranscription:
    """一次材料级转写编排的统计结果。"""

    total: int
    completed: int
    skipped: int
    failed: int
    segment_count: int
    errors: tuple[str, ...] = ()


def timeout_for(duration_s: float | None) -> float:
    """超时按音频时长动态算：片长秒数 × 0.35 + 60s，下限 120s（第八节）。"""
    return max(120.0, (duration_s or 0.0) * 0.35 + 60.0)


def plan_slices(
    silence_cuts: list[int],
    duration_ms: int,
    *,
    target_ms: int = 1_200_000,
) -> list[tuple[int, int]]:
    """用静音切点切出约 target_ms 一片的时间片，返回 [(start_ms, end_ms), ...]。

    优先在 >= target_ms 的静音处切；找不到静音切点就按时长硬切（降级）；
    剩余不足一片则单片。
    """
    if duration_ms <= target_ms:
        return [(0, duration_ms)]
    cuts = sorted(c for c in silence_cuts if 0 < c < duration_ms)
    slices: list[tuple[int, int]] = []
    cursor = 0
    while cursor < duration_ms:
        remaining = duration_ms - cursor
        if remaining <= target_ms:
            slices.append((cursor, duration_ms))
            break
        cut = next((c for c in cuts if c >= cursor + target_ms), None)
        if cut is None or cut >= duration_ms:
            cut = cursor + target_ms  # 降级：按时长硬切
        slices.append((cursor, cut))
        cursor = cut
    return slices


def transcribe(
    audio: str | Path,
    *,
    config: AsrConfig,
    duration_s: float | None = None,
) -> AsrResult:
    """一次音频转写调用，返回全文 + 带时间戳的段 + 耗时。

    网络类错误经 call_with_retry 退避重试（第八节：重试 2 次，共 3 次尝试）。
    """
    client = openai.OpenAI(
        api_key=config.api_key,
        base_url=config.base_url,
        max_retries=0,
        timeout=timeout_for(duration_s),
    )

    def _call():
        try:
            with open(Path(audio), "rb") as f:
                return client.audio.transcriptions.create(
                    model=config.model,
                    file=f,
                    response_format=config.response_format,
                )
        except openai.OpenAIError as exc:
            raise _classify_openai_error(exc) from exc

    started = time.time()
    resp = call_with_retry(
        _call,
        attempts=3,
        base_delay=1.0,
        step="asr.transcribe",
        service="语音转写",
    )
    elapsed_s = time.time() - started
    return _parse(resp, elapsed_s)


def transcribe_material(
    audio: str | Path,
    *,
    config: AsrConfig,
    conn: sqlite3.Connection,
    material_id: int,
    duration_ms: int,
    on_progress: Callable[[int, int], None] | None = None,
    max_concurrency: int = 3,
    finalize_material: bool = True,
) -> MaterialTranscription:
    """切片 + 并发逐片转写 + 偏移拼接 + 落库，幂等跳过已完成的片。

    片完成用时间范围判断（产物即状态）：该片 [start, end) 内已有 segment 就跳过。
    连续 2 片失败则材料停在 failed（部分转写），已完成的片保留在库。
    finalize_material=False 用于完整产线：转写成功后仍为 processing，最终笔记由调用方收尾。
    """
    audio = Path(audio)
    if duration_ms <= 0:
        return MaterialTranscription(total=0, completed=0, skipped=0, failed=0, segment_count=0)

    # 入口状态检查（业务前置，切片前）：只有 ready / processing / failed 能转写；
    # done / deleted / received / probing 不该直接进入（done 的重跑采用先清理再写入的语义）。
    current = repository.get_material(conn, material_id)
    if current is None:
        raise ParamError(f"材料不存在：{material_id}", step="asr.transcribe", service="语音转写")
    status = current["status"]
    if status not in ("ready", "processing", "failed"):
        raise ParamError(
            f"材料状态 {status} 不能转写（只接受 ready / processing / failed）",
            step="asr.transcribe",
            service="语音转写",
        )

    silence_cuts = detect_silence(audio)
    slices = plan_slices(silence_cuts, duration_ms)
    total = len(slices)

    existing = repository.list_transcript_segments(conn, material_id)
    existing_starts = {s["start_ms"] for s in existing}

    def _is_done(sl: tuple[int, int]) -> bool:
        start, end = sl
        return any(start <= st < end for st in existing_starts)

    pending = [sl for sl in slices if not _is_done(sl)]
    skipped = total - len(pending)

    # 进入 processing：首次（ready）/ 重跑（failed）都转入；续跑时已是 processing 则保持。
    if status in ("ready", "failed"):
        repository.transition(conn, material_id, "processing")

    clip_dir = Path(tempfile.mkdtemp(prefix="asr_clips_"))
    completed = 0
    failed = 0
    consecutive_failures = 0
    segment_count = 0
    errors = []
    try:
        def _run(sl: tuple[int, int]):
            start, end = sl
            clip = clip_dir / f"clip_{start}.mp3"
            try:
                extract_audio_clip(audio, clip, start, end)
                result = transcribe(clip, config=config, duration_s=(end - start) / 1000)
                return start, end, result, None
            except Exception as exc:  # noqa: BLE001 - 单片失败记下来，继续下一片
                return start, end, None, exc

        for i in range(0, len(pending), max_concurrency):
            batch = pending[i:i + max_concurrency]
            with ThreadPoolExecutor(max_workers=len(batch)) as ex:
                results = list(ex.map(_run, batch))
            stopped = False
            for start, end, result, error in results:
                if error is None:
                    try:
                        repository.add_transcript_segments(
                            conn,
                            material_id,
                            [
                                (start + seg.start_ms, start + seg.end_ms, seg.text)
                                for seg in result.segments
                            ],
                        )
                    except Exception as exc:
                        error = exc
                if error is not None:
                    failed += 1
                    consecutive_failures += 1
                    errors.append(f"音频片 {start}-{end}ms：" + error_summary(error, step="asr.transcribe", service="语音转写"))
                else:
                    consecutive_failures = 0
                    completed += 1
                    segment_count += len(result.segments)
                    if on_progress is not None:
                        on_progress(skipped + completed, total)
                if consecutive_failures >= 2:
                    stopped = True
                # Already completed concurrent calls must be saved before stopping the next batch.
            if stopped:
                break
    finally:
        shutil.rmtree(clip_dir, ignore_errors=True)

    # 有失败片 → 部分转写（failed），失败片留待断点续跑；全部成功 → done
    if failed > 0 or finalize_material:
        repository.transition(conn, material_id, "failed" if failed > 0 else "done")
    return MaterialTranscription(
        total=total,
        completed=completed,
        skipped=skipped,
        failed=failed,
        segment_count=segment_count,
        errors=tuple(errors),
    )


def _parse(resp, elapsed_s: float) -> AsrResult:
    """把 SDK 的 verbose 结果解析成 AsrResult；结构不符抛 DataError。

    XingChen 的 verbose_json 每个 segment 带三个文本字段：
      text          重写版（信息被改写，不忠实原文）
      raw_text      无标点口语原文
      refined_text  加标点 + 修错字的忠实版
    取 refined_text——既有标点（对下游推理友好），又忠实原文（引用可回溯）。
    它不在 OpenAI 标准字段里，openai SDK 会把它收进 model_extra。
    """
    try:
        segments: list[AsrSegment] = []
        for seg in (resp.segments or []):
            extra = getattr(seg, "model_extra", None) or {}
            seg_text = extra.get("refined_text") or seg.text or ""
            segments.append(
                AsrSegment(
                    start_ms=int(seg.start * 1000),
                    end_ms=int(seg.end * 1000),
                    text=seg_text,
                )
            )
        full_text = "".join(s.text for s in segments)
        duration_ms = int(resp.duration * 1000) if resp.duration else 0
        return AsrResult(
            text=full_text,
            segments=segments,
            duration_ms=duration_ms,
            elapsed_s=elapsed_s,
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise DataError(
            f"ASR 返回结构不符：{exc}",
            step="asr.transcribe",
            service="语音转写",
        ) from exc

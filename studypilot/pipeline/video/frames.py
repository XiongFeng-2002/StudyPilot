"""段内抽帧 + 感知哈希去重 + 分组 + 落库。

一段视频区间 → 每 interval_s 秒抽一帧候选 → dHash 去重（画面几乎没变的丢）→
降密度（超 300 帧等间隔缩减）→ 按时间邻近分组（3–5 帧一组）→ 落库 frames / frame_groups。
组按原计划的材料/段序号归属；确定性重算后核对整段，完整组保留描述，修补同事务提交。

帧时间戳由"start_ms + 序号 × interval_s"推算（帧等间隔，见 media.extract_frames）。
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from ...errors import DataError, ParamError
from ...storage import repository
from .media import extract_frames

INTERVAL_S = 4           # 抽帧间隔（3–5 秒取中）
HAMMING_THRESHOLD = 8    # dHash 去重阈值（可按材料调整）
MAX_SEGMENT_FRAMES = 300  # 段内帧数阈值（约 20 分钟，可按材料调整）
GROUP_MAX = 5


@dataclass(frozen=True)
class SegmentFramesResult:
    frame_count: int        # 落库帧数
    group_count: int        # 组数
    density_reduced: bool   # 是否因超阈值降密度


@dataclass(frozen=True)
class _Frame:
    ts_ms: int
    path: Path
    phash: int


def dhash(image_path: str | Path) -> int:
    """差异哈希：9×8 灰度，横向相邻像素比大小，得 64 位。"""
    with Image.open(image_path) as img:
        px = img.convert("L").resize((9, 8)).tobytes()
    bits = 0
    for r in range(8):
        for c in range(8):
            bits = (bits << 1) | (1 if px[r * 9 + c] > px[r * 9 + c + 1] else 0)
    return bits


def hamming(a: int, b: int) -> int:
    """两个 64 位哈希的汉明距离。"""
    return (a ^ b).bit_count()


def extract_frames_for_segment(
    video: str | Path,
    conn: sqlite3.Connection,
    material_id: int,
    start_ms: int,
    end_ms: int,
    out_dir: str | Path,
    *,
    interval_s: int = INTERVAL_S,
    segment_index: int | None = None,
) -> SegmentFramesResult:
    """按原计划抽帧/分组，整段原子保存或复用；缺省段序号按精确边界查原计划。"""
    if start_ms < 0 or end_ms <= start_ms or interval_s <= 0:
        raise ParamError("抽帧区间与间隔必须合法", step="frames", service="ffmpeg")
    matching = [
        s for s in repository.list_topic_segments(conn, material_id)
        if (s["start_ms"], s["end_ms"]) == (start_ms, end_ms)
        and (segment_index is None or s["segment_index"] == segment_index)
    ]
    if len(matching) != 1:
        raise ParamError("抽帧区间没有唯一对应的原分段计划，请先完成分段", step="frames")
    segment_index = matching[0]["segment_index"]
    if any(g["segment_index"] is None for g in repository.list_frame_groups(conn, material_id)):
        raise DataError("材料已有归属不明的旧帧组，请主动重做；不会按时间猜测所属段", step="frames")
    cache_dir = Path(out_dir) / f"material_{material_id}" / f"segment_{segment_index}_{interval_s}s"
    paths = extract_frames(video, cache_dir, start_ms, end_ms, interval_s)

    # 带时间戳的候选（ts_ms 按等间隔推算）
    candidates = [
        _Frame(ts_ms=start_ms + i * interval_s * 1000, path=p, phash=0)
        for i, p in enumerate(paths)
        if start_ms + i * interval_s * 1000 < end_ms
    ]

    # dHash 去重：跟上一个保留的帧比，画面没变就丢
    kept: list[_Frame] = []
    for f in candidates:
        h = dhash(f.path)
        if kept and hamming(h, kept[-1].phash) < HAMMING_THRESHOLD:
            continue
        kept.append(_Frame(ts_ms=f.ts_ms, path=f.path, phash=h))

    # 降密度：超阈值等间隔缩减，首尾保留
    density_reduced = False
    if len(kept) > MAX_SEGMENT_FRAMES:
        n, m = len(kept), MAX_SEGMENT_FRAMES
        kept = [kept[min(n - 1, round(i * (n - 1) / (m - 1)))] for i in range(m)]
        density_reduced = True

    groups = _group(kept)

    repository.store_segment_frames(
        conn, material_id, segment_index,
        [[(f.ts_ms, str(f.path.resolve()), format(f.phash, "016x")) for f in group] for group in groups],
    )

    return SegmentFramesResult(
        frame_count=len(kept),
        group_count=len(groups),
        density_reduced=density_reduced,
    )


def _group(frames: list[_Frame]) -> list[list[_Frame]]:
    """按时间邻近分组，每组 3–5 帧（n <= 5 时单组）。"""
    n = len(frames)
    if n == 0:
        return []
    if n <= GROUP_MAX:
        return [frames]
    k = (n + GROUP_MAX - 1) // GROUP_MAX  # ceil(n / 5)
    base = n // k
    rem = n % k
    groups: list[list[_Frame]] = []
    idx = 0
    for i in range(k):
        size = base + (1 if i < rem else 0)
        groups.append(frames[idx:idx + size])
        idx += size
    return groups

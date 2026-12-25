"""表的读写封装。

所有查询返回 dict（sqlite3.Row 转 dict），不做 ORM、不建领域模型——
本模块保证：建好表、能写、能按 material_id 读、
清单按 last_active_at 倒序、deleted 不进默认查询。
"""

from __future__ import annotations

import json
import sqlite3
import time

from ..errors import DataError, ParamError


def _now() -> float:
    return time.time()


def _row(row: sqlite3.Row | None) -> dict | None:
    return dict(row) if row is not None else None


# ---- materials ----


# 材料状态机的合法转换表。
# 状态机的"结构合法性"集中在这里：非法转换在 transition 里被拒绝，
# 删除/重做的清理前置由 lifecycle 负责；重做先回 ready，再由阶段进入 processing。
MATERIAL_TRANSITIONS: dict[str, set[str]] = {
    "received": {"probing", "ready", "failed", "deleted"},
    "probing": {"ready", "failed", "deleted"},
    "ready": {"processing", "failed", "deleted"},
    "processing": {"done", "failed", "ready", "deleted"},
    "failed": {"processing", "ready", "deleted"},
    "done": {"ready", "failed", "deleted"},
    "deleted": set(),
}


def create_material(
    conn: sqlite3.Connection,
    *,
    kind: str,
    source: str | None = None,
    local_path: str | None = None,
    title: str | None = None,
    duration_ms: int | None = None,
    status: str = "received",
) -> int:
    cur = conn.execute(
        "INSERT INTO materials (kind, source, local_path, title, duration_ms, status, last_active_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?)",
        (kind, source, local_path, title, duration_ms, status, _now()),
    )
    conn.commit()
    return cur.lastrowid


def get_material(conn: sqlite3.Connection, material_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM materials WHERE id = ?", (material_id,)).fetchone()
    return _row(row)


def update_material_path(conn: sqlite3.Connection, material_id: int, local_path: str) -> None:
    """存盘后回填本地路径。不改状态、不刷活动时间（登记那一刻才是活动）。"""
    conn.execute(
        "UPDATE materials SET local_path = ? WHERE id = ?",
        (local_path, material_id),
    )
    conn.commit()


def transition(conn: sqlite3.Connection, material_id: int, to_status: str) -> bool:
    """按状态机转换表做一次迁移：读当前状态 → 查表校验 → 原子切换。

    非法转换抛 ParamError（fail fast，暴露调用方的状态机误用）；
    返回 bool 表示原子切换是否成功（并发抢先时 WHERE 不命中、返回 False）。
    """
    current = get_material(conn, material_id)
    if current is None:
        raise ParamError(f"材料不存在：{material_id}")
    from_status = current["status"]
    if to_status not in MATERIAL_TRANSITIONS.get(from_status, set()):
        raise ParamError(f"非法状态转换：{from_status} → {to_status}")
    cur = conn.execute(
        "UPDATE materials SET status = ?, last_active_at = ? WHERE id = ? AND status = ?",
        (to_status, _now(), material_id, from_status),
    )
    conn.commit()
    return cur.rowcount == 1


def update_material_duration(
    conn: sqlite3.Connection,
    material_id: int,
    *,
    duration_ms: int,
) -> None:
    """探测成功后回填时长（不改状态、不刷活动时间）。"""
    conn.execute(
        "UPDATE materials SET duration_ms = ? WHERE id = ?",
        (duration_ms, material_id),
    )
    conn.commit()


def list_materials(
    conn: sqlite3.Connection,
    *,
    status: str | None = None,
    limit: int | None = None,
    active_after: float | None = None,
    active_before: float | None = None,
    material_id: int | None = None,
) -> list[dict]:
    """材料清单：默认排除 deleted，按 last_active_at 倒序。"""
    sql = "SELECT * FROM materials WHERE status != 'deleted'"
    params: list[object] = []
    if material_id is not None:
        sql += " AND id = ?"
        params.append(material_id)
    if status is not None:
        sql += " AND status = ?"
        params.append(status)
    if active_after is not None:
        sql += " AND last_active_at >= ?"
        params.append(active_after)
    if active_before is not None:
        sql += " AND last_active_at <= ?"
        params.append(active_before)
    sql += " ORDER BY last_active_at DESC, id DESC"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)
    return [dict(r) for r in conn.execute(sql, params).fetchall()]


def update_material_status(conn: sqlite3.Connection, material_id: int, status: str) -> None:
    """改状态，并把 last_active_at 刷到当前时间（开始处理 / 处理完成都算活动）。"""
    conn.execute(
        "UPDATE materials SET status = ?, last_active_at = ? WHERE id = ?",
        (status, _now(), material_id),
    )
    conn.commit()


def mark_material_deleted(conn: sqlite3.Connection, material_id: int) -> None:
    """底层状态标记，不是用户删除入口；完整清理使用 pipeline.lifecycle。"""
    update_material_status(conn, material_id, "deleted")


# ---- transcript_segments ----


def add_transcript_segment(
    conn: sqlite3.Connection,
    *,
    material_id: int,
    start_ms: int,
    end_ms: int,
    text: str,
    speaker: str | None = None,
) -> int:
    cur = conn.execute(
        "INSERT INTO transcript_segments (material_id, start_ms, end_ms, text, speaker)"
        " VALUES (?, ?, ?, ?, ?)",
        (material_id, start_ms, end_ms, text, speaker),
    )
    conn.commit()
    return cur.lastrowid


def list_transcript_segments(conn: sqlite3.Connection, material_id: int) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM transcript_segments WHERE material_id = ? ORDER BY start_ms",
        (material_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def add_transcript_segments(
    conn: sqlite3.Connection,
    material_id: int,
    segments: list[tuple[int, int, str]],
) -> None:
    """一片的转写段原子落库：一个事务，要么全写、要么全不写。

    segments 是 [(start_ms, end_ms, text), ...]（已偏移成全局时间戳）。
    断点续跑的粒度是"片"，所以一片的段必须一起落库，不能出现"半片"。
    """
    with conn:
        for start_ms, end_ms, text in segments:
            conn.execute(
                "INSERT INTO transcript_segments (material_id, start_ms, end_ms, text)"
                " VALUES (?, ?, ?, ?)",
                (material_id, start_ms, end_ms, text),
            )


# ---- topic_segments ----


def add_topic_segments(
    conn: sqlite3.Connection,
    material_id: int,
    segments: list[tuple[int, int, int, str]],
) -> None:
    """原子保存计划 [(segment_index, start_ms, end_ms, topic), ...]，不覆盖已有段。"""
    with conn:
        conn.executemany(
            "INSERT INTO topic_segments (material_id, segment_index, start_ms, end_ms, topic)"
            " VALUES (?, ?, ?, ?, ?)",
            [(material_id, *segment) for segment in segments],
        )


def list_topic_segments(conn: sqlite3.Connection, material_id: int) -> list[dict]:
    """按段序号读取原计划及摘要；summary_json 为 NULL 表示尚无完整摘要。"""
    rows = conn.execute(
        "SELECT * FROM topic_segments WHERE material_id = ? ORDER BY segment_index",
        (material_id,),
    ).fetchall()
    return [dict(r) for r in rows]


# ---- frames ----


def add_frame(
    conn: sqlite3.Connection,
    *,
    material_id: int,
    ts_ms: int,
    image_path: str | None = None,
    phash: str | None = None,
    group_id: int | None = None,
    model: str | None = None,
) -> int:
    cur = conn.execute(
        "INSERT INTO frames (material_id, ts_ms, image_path, phash, group_id, model, created_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?)",
        (material_id, ts_ms, image_path, phash, group_id, model, _now()),
    )
    conn.commit()
    return cur.lastrowid


def list_frames(
    conn: sqlite3.Connection, material_id: int, *, segment_index: int | None = None,
) -> list[dict]:
    if segment_index is None:
        rows = conn.execute(
            "SELECT * FROM frames WHERE material_id = ? ORDER BY ts_ms, id", (material_id,),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT f.* FROM frames f JOIN frame_groups g ON f.group_id = g.id"
            " WHERE f.material_id = ? AND g.material_id = ? AND g.segment_index = ?"
            " ORDER BY f.ts_ms, f.id", (material_id, material_id, segment_index),
        ).fetchall()
    return [dict(r) for r in rows]


# ---- frame_groups ----


def add_frame_group(
    conn: sqlite3.Connection,
    *,
    material_id: int,
    segment_index: int | None = None,
    group_index: int | None = None,
    start_ms: int | None = None,
    end_ms: int | None = None,
    description: str | None = None,
    model: str | None = None,
) -> int:
    if segment_index is not None:
        segment = conn.execute(
            "SELECT 1 FROM topic_segments WHERE material_id = ? AND segment_index = ?",
            (material_id, segment_index),
        ).fetchone()
        if segment is None:
            raise ParamError(f"原分段计划不存在：材料 {material_id}，段 {segment_index}")
    cur = conn.execute(
        "INSERT INTO frame_groups"
        " (material_id, segment_index, group_index, start_ms, end_ms, description, model, created_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (material_id, segment_index, group_index, start_ms, end_ms, description, model, _now()),
    )
    conn.commit()
    return cur.lastrowid


def list_frame_groups(
    conn: sqlite3.Connection, material_id: int, *, segment_index: int | None = None,
) -> list[dict]:
    sql = "SELECT * FROM frame_groups WHERE material_id = ?"
    params = [material_id]
    if segment_index is not None:
        sql += " AND segment_index = ?"
        params.append(segment_index)
    rows = conn.execute(
        sql + " ORDER BY COALESCE(segment_index, -1), COALESCE(group_index, id)", params,
    ).fetchall()
    return [dict(r) for r in rows]


def update_frame_group(
    conn: sqlite3.Connection,
    group_id: int,
    *,
    description: str | None = None,
    model: str | None = None,
) -> None:
    """更新一组的画面描述与所用模型。"""
    conn.execute(
        "UPDATE frame_groups SET description = ?, model = ? WHERE id = ?",
        (description, model, group_id),
    )
    conn.commit()


def store_segment_frames(
    conn: sqlite3.Connection,
    material_id: int,
    segment_index: int,
    groups: list[list[tuple[int, str, str]]],
) -> None:
    """整段提交 [(ts_ms, image_path, phash)] 分组；完整组复用，损坏组修补。"""
    segment = conn.execute(
        "SELECT start_ms, end_ms FROM topic_segments WHERE material_id = ? AND segment_index = ?",
        (material_id, segment_index),
    ).fetchone()
    if segment is None:
        raise ParamError(f"原分段计划不存在：材料 {material_id}，段 {segment_index}")
    for group in groups:
        if not group or any(not segment["start_ms"] <= f[0] < segment["end_ms"] for f in group):
            raise ParamError("帧组不能为空且所有帧必须位于所属段内")

    with conn:
        # 第一个写语句取得写锁，再核对/修补整段；并发提交不会读到旧的半份快照。
        stale = (
            "SELECT id FROM frame_groups WHERE material_id = ? AND segment_index = ?"
            " AND (group_index IS NULL OR group_index < 0 OR group_index >= ?)"
        )
        params = (material_id, segment_index, len(groups))
        conn.execute(f"DELETE FROM frames WHERE group_id IN ({stale})", params)
        conn.execute(f"DELETE FROM frame_groups WHERE id IN ({stale})", params)
        if conn.execute(
            "SELECT 1 FROM frame_groups WHERE material_id = ? AND segment_index IS NULL LIMIT 1",
            (material_id,),
        ).fetchone() is not None:
            raise DataError("材料已有归属不明的旧帧组，请主动重做；不会按时间猜测所属段", step="frames")

        for group_index, group in enumerate(groups):
            saved = conn.execute(
                "SELECT * FROM frame_groups WHERE material_id = ? AND segment_index = ? AND group_index = ?",
                (material_id, segment_index, group_index),
            ).fetchone()
            old_frames = [] if saved is None else conn.execute(
                "SELECT * FROM frames WHERE group_id = ? ORDER BY ts_ms, id", (saved["id"],),
            ).fetchall()
            matches = (
                saved is not None
                and (saved["start_ms"], saved["end_ms"]) == (group[0][0], group[-1][0])
                and [(f["ts_ms"], f["phash"]) for f in old_frames] == [(f[0], f[2]) for f in group]
                and all(f["material_id"] == material_id for f in old_frames)
            )
            if matches:
                for old, new in zip(old_frames, group):
                    if old["image_path"] != new[1]:
                        conn.execute("UPDATE frames SET image_path = ? WHERE id = ?", (new[1], old["id"]))
                continue

            if saved is None:
                cur = conn.execute(
                    "INSERT INTO frame_groups"
                    " (material_id, segment_index, group_index, start_ms, end_ms, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (material_id, segment_index, group_index, group[0][0], group[-1][0], _now()),
                )
                group_id = cur.lastrowid
            else:
                group_id = saved["id"]
                conn.execute("DELETE FROM frames WHERE group_id = ?", (group_id,))
                conn.execute(
                    "UPDATE frame_groups SET start_ms = ?, end_ms = ?, description = NULL, model = NULL WHERE id = ?",
                    (group[0][0], group[-1][0], group_id),
                )
            conn.executemany(
                "INSERT INTO frames (material_id, ts_ms, image_path, phash, group_id, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                [(material_id, ts, path, phash, group_id, _now()) for ts, path, phash in group],
            )


# ---- notes ----


def add_note(
    conn: sqlite3.Connection,
    *,
    material_id: int,
    section: str,
    text: str,
    start_ms: int | None = None,
    end_ms: int | None = None,
    page: int | None = None,
) -> int:
    """写一条笔记条目。视频填 start_ms（可选 end_ms），论文填 page。"""
    cur = conn.execute(
        "INSERT INTO notes (material_id, section, text, start_ms, end_ms, page, created_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?)",
        (material_id, section, text, start_ms, end_ms, page, _now()),
    )
    conn.commit()
    return cur.lastrowid


def list_notes(conn: sqlite3.Connection, material_id: int) -> list[dict]:
    """按生成顺序（id）读回某份材料的全部笔记条目。"""
    rows = conn.execute(
        "SELECT * FROM notes WHERE material_id = ? ORDER BY id",
        (material_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def valid_note_pages(pages, first):
    return (isinstance(pages, list) and bool(pages) and all(type(p) is int and p > 0 for p in pages)
            and pages == sorted(set(pages)) and pages[0] == first)


def note_pages(row):
    """Old single-page rows retain their true anchor; never invent additional pages."""
    saved = row["pages_json"] if "pages_json" in row.keys() else None
    try:
        pages = json.loads(saved) if saved is not None else [row["page"]]
        if not valid_note_pages(pages, row["page"]):
            raise ValueError("invalid physical pages")
        return pages
    except (ValueError, TypeError) as exc:
        raise DataError("笔记来源页记录无效", step="notes.source") from exc


def replace_notes(
    conn: sqlite3.Connection,
    material_id: int,
    entries: list[tuple[str, str, int | list[int]]],
    *,
    mark_merged: bool = False,
    expected_segments: list[dict] | None = None,
    skill_name: str | None = None,
    skill_version: str | None = None,
    prompt_version: str | None = None,
    location: str = "start_ms",
) -> None:
    """在一个事务里清空并重写该材料的笔记条目。

    entries 是 [(section, text, location_value), ...]，默认start_ms，论文page支持真实页列表。
    mark_merged 同时提交完成标记并撤销索引；expected_segments 防止提交过期输入。
    """
    if location not in ("start_ms", "page"):
        raise ParamError("笔记定位字段不受支持", step="notes.merge")
    with conn:
        if mark_merged:
            cursor = conn.execute(
                "UPDATE materials SET notes_merged_at=notes_merged_at WHERE id=?", (material_id,),
            )
            if cursor.rowcount != 1:
                raise ParamError("材料不存在", step="notes.merge")
            if get_material(conn, material_id)["notes_merged_at"] is not None:
                return
            if expected_segments is not None and list_topic_segments(conn, material_id) != expected_segments:
                raise DataError("原段摘要在合并期间变化，请重新合并", step="notes.merge")
            conn.execute(
                "UPDATE materials SET notes_merged_at=?, indexed_at=NULL WHERE id=?", (_now(), material_id),
            )
        conn.execute("DELETE FROM notes WHERE material_id = ?", (material_id,))
        for section, text, start_ms in entries:
            pages_json = None
            if location == "page" and isinstance(start_ms, list):
                if not start_ms or not valid_note_pages(start_ms, start_ms[0]):
                    raise ParamError("论文来源须为非空、递增且不重复的真实物理页列表")
                pages_json = json.dumps(start_ms) if len(start_ms) > 1 else None
                start_ms = start_ms[0]
            conn.execute(
                f"INSERT INTO notes (material_id, section, text, {location}, created_at, skill_name, skill_version, prompt_version, pages_json)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (material_id, section, text, start_ms, _now(), skill_name, skill_version, prompt_version, pages_json),
            )


def record_note_failure(conn, material_id, entries, *, expected_segments, skill_name=None, skill_version=None, prompt_version=None, location="start_ms"):
    """Keep stage bodies private and append only failure markers, without completing the merge."""
    if location not in ("start_ms", "page"):
        raise ParamError("笔记定位字段不受支持", step="notes.failure")
    with conn:
        cursor = conn.execute("UPDATE materials SET notes_merged_at=notes_merged_at WHERE id=?", (material_id,))
        if cursor.rowcount != 1:
            raise ParamError("材料不存在", step="notes.failure")
        if get_material(conn, material_id)["notes_merged_at"] is not None:
            return
        current = list_topic_segments(conn, material_id)
        if any(row not in current for row in expected_segments):
            raise DataError("原段摘要在合并期间变化，请重试", step="notes.failure")
        for section, start_ms in entries:
            conn.execute(
                f"INSERT INTO notes (material_id,section,text,{location},created_at,skill_name,skill_version,prompt_version) "
                "SELECT ?,?,'[本节未完成]',?,?,?,?,? WHERE NOT EXISTS ("
                f"SELECT 1 FROM notes WHERE material_id=? AND section=? AND {location}=? "
                "AND text='[本节未完成]' AND skill_name IS ? AND skill_version IS ? AND prompt_version IS ?)",
                (material_id, section, start_ms, _now(), skill_name, skill_version, prompt_version,
                 material_id, section, start_ms, skill_name, skill_version, prompt_version),
            )


# ---- agent_trace ----


def add_trace(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    turn: int,
    tool_name: str | None = None,
    arguments_json: str | None = None,
    result_digest: str | None = None,
    error: str | None = None,
    latency_ms: int | None = None,
) -> int:
    cur = conn.execute(
        "INSERT INTO agent_trace (session_id, turn, tool_name, arguments_json, result_digest, error, created_at, latency_ms)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (session_id, turn, tool_name, arguments_json, result_digest, error, _now(), latency_ms),
    )
    conn.commit()
    return cur.lastrowid


def list_traces(conn: sqlite3.Connection, session_id: str) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM agent_trace WHERE session_id = ? ORDER BY turn, id",
        (session_id,),
    ).fetchall()
    return [dict(r) for r in rows]

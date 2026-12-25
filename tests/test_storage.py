"""建表幂等、CRUD 往返、按 material_id 查询、清单倒序、deleted 排除。"""

import json
import sqlite3
import tempfile
from pathlib import Path

import pytest

from studypilot.storage import db, repository
from studypilot.errors import ParamError


@pytest.fixture
def conn():
    c = db.connect(":memory:")
    db.init_schema(c)
    return c


@pytest.fixture
def db_path():
    with tempfile.TemporaryDirectory() as directory:
        yield Path(directory) / "storage.sqlite"


def test_init_schema_is_idempotent(conn):
    db.init_schema(conn)
    db.init_schema(conn)  # 第二次不报错


def test_material_roundtrip(conn):
    mid = repository.create_material(conn, kind="video", title="a lecture", duration_ms=60_000)
    got = repository.get_material(conn, mid)
    assert got is not None
    assert got["kind"] == "video"
    assert got["title"] == "a lecture"
    assert got["duration_ms"] == 60_000
    assert got["status"] == "received"
    assert got["indexed_at"] is None  # 刚建的材料尚未索引
    assert got["notes_merged_at"] is None


def test_list_materials_desc_and_excludes_deleted(conn):
    a = repository.create_material(conn, kind="video", title="a")
    b = repository.create_material(conn, kind="pdf", title="b")
    conn.execute("UPDATE materials SET last_active_at = ? WHERE id = ?", (100.0, a))
    conn.execute("UPDATE materials SET last_active_at = ? WHERE id = ?", (200.0, b))
    conn.commit()

    assert [m["id"] for m in repository.list_materials(conn)] == [b, a]

    repository.mark_material_deleted(conn, a)
    assert [m["id"] for m in repository.list_materials(conn)] == [b]
    # 直接查还是能查到（只是状态变了）；级联清理由生命周期模块处理
    assert repository.get_material(conn, a)["status"] == "deleted"


def test_children_roundtrip_by_material(conn):
    mid = repository.create_material(conn, kind="video")
    other = repository.create_material(conn, kind="pdf")

    repository.add_transcript_segment(conn, material_id=mid, start_ms=0, end_ms=1000, text="hi")
    repository.add_frame(conn, material_id=mid, ts_ms=500, phash="abc")
    repository.add_frame_group(conn, material_id=mid, description="a slide")

    assert len(repository.list_transcript_segments(conn, mid)) == 1
    assert len(repository.list_frames(conn, mid)) == 1
    assert len(repository.list_frame_groups(conn, mid)) == 1
    assert repository.list_transcript_segments(conn, other) == []


def test_segments_ordered_by_start_ms(conn):
    mid = repository.create_material(conn, kind="video")
    repository.add_transcript_segment(conn, material_id=mid, start_ms=2000, end_ms=3000, text="b")
    repository.add_transcript_segment(conn, material_id=mid, start_ms=0, end_ms=1000, text="a")
    starts = [s["start_ms"] for s in repository.list_transcript_segments(conn, mid)]
    assert starts == [0, 2000]


def test_notes_roundtrip_with_time_location(conn):
    mid = repository.create_material(conn, kind="video")
    repository.add_note(conn, material_id=mid, section="梯度下降", text="用当前点的梯度方向", start_ms=12300)
    repository.add_note(conn, material_id=mid, section="梯度下降", text="学习率决定步长", start_ms=13450)
    notes = repository.list_notes(conn, mid)
    assert len(notes) == 2
    assert [n["section"] for n in notes] == ["梯度下降", "梯度下降"]
    assert notes[0]["start_ms"] == 12300


def test_notes_page_location_for_pdf(conn):
    mid = repository.create_material(conn, kind="pdf")
    repository.add_note(conn, material_id=mid, section="引言", text="……", page=3)
    assert repository.list_notes(conn, mid)[0]["page"] == 3


def test_trace_roundtrip(conn):
    repository.add_trace(conn, session_id="s1", turn=1, tool_name="answer", latency_ms=3)
    repository.add_trace(conn, session_id="s1", turn=2, tool_name="read_source")
    traces = repository.list_traces(conn, "s1")
    assert [t["turn"] for t in traces] == [1, 2]
    assert traces[0]["tool_name"] == "answer"


def test_material_id_index_exists_and_is_used(conn):
    names = {
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND name LIKE 'idx_%'"
        )
    }
    assert "idx_transcript_material" in names
    assert "idx_frames_material" in names
    assert "idx_frame_groups_material" in names

    plan = conn.execute(
        "EXPLAIN QUERY PLAN SELECT * FROM transcript_segments WHERE material_id = ?", (1,)
    ).fetchall()
    plan_text = " ".join(str(cell) for row in plan for cell in row)
    assert "idx_transcript_material" in plan_text


def test_migrate_legacy_database_preserves_data(db_path):
    path = db_path
    legacy = db.connect(path)
    legacy.executescript("""
        CREATE TABLE materials (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            kind TEXT NOT NULL,
            source TEXT,
            local_path TEXT,
            title TEXT,
            duration_ms INTEGER,
            status TEXT NOT NULL DEFAULT 'received',
            last_active_at REAL NOT NULL,
            indexed_at REAL
        );
        CREATE TABLE notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            material_id INTEGER NOT NULL REFERENCES materials(id),
            section TEXT NOT NULL,
            text TEXT NOT NULL,
            start_ms INTEGER,
            end_ms INTEGER,
            page INTEGER,
            created_at REAL NOT NULL
        );
    """)
    mid = repository.create_material(legacy, kind="video", title="legacy", status="done")
    repository.add_note(legacy, material_id=mid, section="topic", text="old note", start_ms=500)
    legacy.execute("UPDATE materials SET indexed_at = 123 WHERE id = ?", (mid,))
    legacy.commit()
    old_material = repository.get_material(legacy, mid)
    old_notes = repository.list_notes(legacy, mid)
    legacy.close()

    with db.connect(path) as migrated:
        db.init_schema(migrated)
        db.init_schema(migrated)
        material = repository.get_material(migrated, mid)
        assert material.pop("notes_merged_at") is None
        assert material.pop("transcribed_at") is None
        assert material.pop("generation") == 0
        assert material == old_material
        notes = repository.list_notes(migrated, mid)
        assert all(n.pop("skill_name") is None and n.pop("skill_version") is None for n in notes)
        assert all(n.pop("prompt_version") is None for n in notes)
        assert all(n.pop("pages_json") is None for n in notes)
        assert notes == old_notes
        assert repository.list_topic_segments(migrated, mid) == []
    migrated.close()


def test_init_schema_preserves_completion_metadata(conn):
    mid = repository.create_material(conn, kind="video")
    conn.execute("UPDATE materials SET notes_merged_at = 456 WHERE id = ?", (mid,))
    repository.add_topic_segments(conn, mid, [(0, 0, 1000, "topic")])
    summary = json.dumps({"topic": "topic", "summary": "complete", "points": ["point"]})
    conn.execute(
        "UPDATE topic_segments SET summary_json = ? WHERE material_id = ? AND segment_index = 0",
        (summary, mid),
    )
    conn.commit()
    db.init_schema(conn)
    assert repository.get_material(conn, mid)["notes_merged_at"] == 456
    assert repository.list_topic_segments(conn, mid)[0]["summary_json"] == summary


def test_topic_plan_persists_and_is_ordered_by_material(db_path):
    path = db_path
    conn = db.connect(path)
    db.init_schema(conn)
    mid = repository.create_material(conn, kind="video")
    other = repository.create_material(conn, kind="video")
    repository.add_topic_segments(conn, mid, [(1, 1000, 2000, "second"), (0, 0, 1100, "first")])
    repository.add_topic_segments(conn, other, [(0, 0, 1000, "other")])
    conn.close()

    reopened = db.connect(path)
    try:
        segments = repository.list_topic_segments(reopened, mid)
        assert [s["segment_index"] for s in segments] == [0, 1]
        assert [(s["start_ms"], s["end_ms"], s["topic"]) for s in segments] == [
            (0, 1100, "first"), (1000, 2000, "second"),
        ]
        assert all(s["summary_json"] is None for s in segments)
        assert [s["topic"] for s in repository.list_topic_segments(reopened, other)] == ["other"]
        assert repository.list_topic_segments(reopened, 999) == []
    finally:
        reopened.close()


def test_topic_plan_duplicate_rolls_back_whole_batch(conn):
    mid = repository.create_material(conn, kind="video")
    with pytest.raises(sqlite3.IntegrityError):
        repository.add_topic_segments(conn, mid, [(0, 0, 1000, "first"), (0, 1000, 2000, "duplicate")])
    assert repository.list_topic_segments(conn, mid) == []


def test_topic_plan_conflict_preserves_original_plan(conn):
    mid = repository.create_material(conn, kind="video")
    repository.add_topic_segments(conn, mid, [(0, 0, 1000, "original")])
    original = repository.list_topic_segments(conn, mid)
    with pytest.raises(sqlite3.IntegrityError):
        repository.add_topic_segments(conn, mid, [(1, 1000, 2000, "new"), (0, 0, 1500, "changed")])
    assert repository.list_topic_segments(conn, mid) == original


def test_topic_plan_foreign_key_and_empty_input(conn):
    with pytest.raises(sqlite3.IntegrityError):
        repository.add_topic_segments(conn, 999, [(0, 0, 1000, "missing")])
    mid = repository.create_material(conn, kind="video")
    repository.add_topic_segments(conn, mid, [])
    assert repository.list_topic_segments(conn, mid) == []


def test_topic_plan_query_uses_composite_key(conn):
    plan = conn.execute(
        "EXPLAIN QUERY PLAN SELECT * FROM topic_segments WHERE material_id = ? ORDER BY segment_index",
        (1,),
    ).fetchall()
    plan_text = " ".join(str(cell) for row in plan for cell in row)
    assert "SEARCH topic_segments USING INDEX" in plan_text
    assert "material_id=?" in plan_text


def test_migrate_legacy_frame_groups_preserves_data(db_path):
    conn = db.connect(db_path)
    db.init_schema(conn)
    mid = repository.create_material(conn, kind="video")
    conn.executescript("""
        DROP TABLE frame_groups;
        CREATE TABLE frame_groups (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            material_id INTEGER NOT NULL REFERENCES materials(id),
            group_index INTEGER, start_ms INTEGER, end_ms INTEGER,
            description TEXT, model TEXT, created_at REAL NOT NULL
        );
        INSERT INTO frame_groups
            (material_id, group_index, start_ms, end_ms, description, model, created_at)
        VALUES (1, 0, 0, 8000, 'saved description', 'saved model', 123);
    """)
    repository.add_frame(conn, material_id=mid, ts_ms=0, image_path="saved.png", group_id=1)
    original = dict(conn.execute("SELECT * FROM frame_groups").fetchone())
    original_frames = repository.list_frames(conn, mid)
    conn.close()

    reopened = db.connect(db_path)
    try:
        db.init_schema(reopened)
        db.init_schema(reopened)
        migrated = repository.list_frame_groups(reopened, mid)[0]
        assert migrated.pop("segment_index") is None
        assert migrated == original
        assert repository.list_frames(reopened, mid) == original_frames
    finally:
        reopened.close()


def test_frame_groups_and_frames_are_read_by_segment(conn):
    mid = repository.create_material(conn, kind="video")
    other = repository.create_material(conn, kind="video")
    repository.add_topic_segments(conn, mid, [(0, 0, 11000, "first"), (1, 9000, 20000, "second")])
    repository.add_topic_segments(conn, other, [(0, 0, 11000, "other")])
    ids = []
    for material, index in [(mid, 0), (mid, 1), (other, 0)]:
        gid = repository.add_frame_group(
            conn, material_id=material, segment_index=index, group_index=0,
            start_ms=9500, end_ms=10000,
        )
        repository.add_frame(conn, material_id=material, ts_ms=9500, group_id=gid)
        ids.append(gid)
    assert [g["id"] for g in repository.list_frame_groups(conn, mid, segment_index=0)] == [ids[0]]
    assert [g["id"] for g in repository.list_frame_groups(conn, mid, segment_index=1)] == [ids[1]]
    assert [f["group_id"] for f in repository.list_frames(conn, mid, segment_index=1)] == [ids[1]]
    assert repository.list_frames(conn, mid, segment_index=2) == []


def test_segment_group_number_is_unique_but_legacy_rows_are_preserved(conn):
    mid = repository.create_material(conn, kind="video")
    repository.add_topic_segments(conn, mid, [(0, 0, 11000, "first"), (1, 9000, 20000, "second")])
    gid = repository.add_frame_group(conn, material_id=mid, segment_index=0, group_index=0)
    with pytest.raises(sqlite3.IntegrityError):
        repository.add_frame_group(conn, material_id=mid, segment_index=0, group_index=0)
    conn.rollback()
    repository.add_frame_group(conn, material_id=mid, segment_index=1, group_index=0)
    repository.add_frame_group(conn, material_id=mid, group_index=0)
    repository.add_frame_group(conn, material_id=mid, group_index=0)
    assert repository.list_frame_groups(conn, mid, segment_index=0)[0]["id"] == gid
    assert len(repository.list_frame_groups(conn, mid)) == 4


def test_frame_group_rejects_missing_segment(conn):
    mid = repository.create_material(conn, kind="video")
    with pytest.raises(ParamError, match="原分段计划不存在"):
        repository.add_frame_group(conn, material_id=mid, segment_index=0, group_index=0)
    assert repository.list_frame_groups(conn, mid) == []


def test_segment_group_query_uses_composite_index(conn):
    plan = conn.execute(
        "EXPLAIN QUERY PLAN SELECT * FROM frame_groups"
        " WHERE material_id = ? AND segment_index = ? ORDER BY group_index", (1, 0),
    ).fetchall()
    assert "idx_frame_groups_segment_group" in " ".join(str(cell) for row in plan for cell in row)

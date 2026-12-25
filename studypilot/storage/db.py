"""数据库连接与建表。

数据库用 SQLite（标准库 sqlite3，零新依赖、零部署）。
默认落 `var/db/studypilot.sqlite`（相对运行目录，也就是仓库根目录）；
测试传 `":memory:"`。路径将来从配置读，本模块只负责"给定路径能连能建"。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

DEFAULT_DB_PATH = Path("var") / "db" / "studypilot.sqlite"

# 恢复产物与完成标记不替代材料生命周期状态。
_SCHEMA = """
CREATE TABLE IF NOT EXISTS materials (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    kind           TEXT NOT NULL,
    source         TEXT,
    local_path     TEXT,
    title          TEXT,
    duration_ms    INTEGER,
    status         TEXT NOT NULL DEFAULT 'received',
    last_active_at REAL NOT NULL,
    notes_merged_at REAL,
    transcribed_at REAL,
    indexed_at     REAL,
    generation     INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS transcript_segments (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    material_id INTEGER NOT NULL REFERENCES materials(id),
    start_ms    INTEGER NOT NULL,
    end_ms      INTEGER NOT NULL,
    text        TEXT NOT NULL,
    speaker     TEXT
);

CREATE TABLE IF NOT EXISTS frames (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    material_id INTEGER NOT NULL REFERENCES materials(id),
    ts_ms       INTEGER NOT NULL,
    image_path  TEXT,
    phash       TEXT,
    group_id    INTEGER,
    model       TEXT,
    created_at  REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS frame_groups (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    material_id INTEGER NOT NULL REFERENCES materials(id),
    segment_index INTEGER,
    group_index INTEGER,
    start_ms    INTEGER,
    end_ms      INTEGER,
    description TEXT,
    model       TEXT,
    created_at  REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS notes (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    material_id INTEGER NOT NULL REFERENCES materials(id),
    section     TEXT NOT NULL,
    text        TEXT NOT NULL,
    start_ms    INTEGER,
    end_ms      INTEGER,
    page        INTEGER,
    pages_json  TEXT,
    skill_name  TEXT,
    skill_version TEXT,
    prompt_version TEXT,
    created_at  REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS topic_segments (
    material_id   INTEGER NOT NULL REFERENCES materials(id),
    segment_index INTEGER NOT NULL,
    start_ms      INTEGER NOT NULL,
    end_ms        INTEGER NOT NULL,
    topic         TEXT NOT NULL,
    summary_json  TEXT,
    described_at  REAL,
    PRIMARY KEY (material_id, segment_index)
);

CREATE TABLE IF NOT EXISTS agent_trace (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id     TEXT NOT NULL,
    turn           INTEGER NOT NULL,
    tool_name      TEXT,
    arguments_json TEXT,
    result_digest  TEXT,
    error          TEXT,
    created_at     REAL NOT NULL,
    latency_ms     INTEGER
);

CREATE INDEX IF NOT EXISTS idx_materials_last_active ON materials(last_active_at);
CREATE INDEX IF NOT EXISTS idx_transcript_material ON transcript_segments(material_id);
CREATE INDEX IF NOT EXISTS idx_frames_material ON frames(material_id);
CREATE INDEX IF NOT EXISTS idx_frame_groups_material ON frame_groups(material_id);
CREATE INDEX IF NOT EXISTS idx_notes_material ON notes(material_id);
CREATE INDEX IF NOT EXISTS idx_trace_session ON agent_trace(session_id);

CREATE TABLE IF NOT EXISTS approval_receipts (
    task_id TEXT NOT NULL,
    material_id INTEGER NOT NULL REFERENCES materials(id) ON DELETE CASCADE,
    operations_json TEXT NOT NULL,
    actor TEXT NOT NULL,
    source TEXT NOT NULL,
    created_at REAL NOT NULL,
    generation INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (task_id, material_id, operations_json)
);
"""


def connect(path: str | Path | None = None) -> sqlite3.Connection:
    """打开连接，并启用外键、把行设成 sqlite3.Row。"""
    target = str(path) if path is not None else str(DEFAULT_DB_PATH)
    if target != ":memory:":
        Path(target).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")  # 多连接并发写锁时排队等待，而非立刻报 database is locked
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    """幂等建表并补齐旧库列，不根据历史 notes 推定合并完成。"""
    conn.executescript(_SCHEMA)
    columns = {row[1] for row in conn.execute("PRAGMA table_info(materials)")}
    if "notes_merged_at" not in columns:
        conn.execute("ALTER TABLE materials ADD COLUMN notes_merged_at REAL")
    if "transcribed_at" not in columns:
        conn.execute("ALTER TABLE materials ADD COLUMN transcribed_at REAL")
    if "generation" not in columns:
        conn.execute("ALTER TABLE materials ADD COLUMN generation INTEGER NOT NULL DEFAULT 0")
    approval_columns = {row[1] for row in conn.execute("PRAGMA table_info(approval_receipts)")}
    if "generation" not in approval_columns:
        conn.execute("ALTER TABLE approval_receipts ADD COLUMN generation INTEGER NOT NULL DEFAULT 0")
    segment_columns = {row[1] for row in conn.execute("PRAGMA table_info(topic_segments)")}
    if "described_at" not in segment_columns:
        conn.execute("ALTER TABLE topic_segments ADD COLUMN described_at REAL")
    note_columns = {row[1] for row in conn.execute("PRAGMA table_info(notes)")}
    for name in ("skill_name", "skill_version", "prompt_version", "pages_json"):
        if name not in note_columns:
            conn.execute(f"ALTER TABLE notes ADD COLUMN {name} TEXT")
    group_columns = {row[1] for row in conn.execute("PRAGMA table_info(frame_groups)")}
    if "segment_index" not in group_columns:
        conn.execute("ALTER TABLE frame_groups ADD COLUMN segment_index INTEGER")
    conn.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS idx_frame_groups_segment_group
        ON frame_groups(material_id, segment_index, group_index)
        WHERE segment_index IS NOT NULL
    """)
    conn.commit()

"""Read-only UI snapshots and upload helpers; no Streamlit here."""

from pathlib import Path
from contextlib import closing

from ..errors import ParamError, StudyPilotError, error_summary
from ..pipeline.ingest import receive_material
from ..storage import repository as repo
from ..storage.db import connect, init_schema
from ..tools.readers import ReadTools
from ..tools.contract import ToolResult
from ..storage.ownership import cleanup_pending
from ..pipeline.pdf.citations import read_note_sources
from ..pipeline.pdf.source import read_cached_page_blocks


def material_snapshot(db_path):
    conn = connect(db_path)
    try:
        with conn:
            conn.execute("BEGIN")
            reads = ReadTools(conn)
            rows = repo.list_materials(conn)
            rows += [dict(row) for row in conn.execute("SELECT * FROM materials WHERE status='deleted'")
                     if cleanup_pending(conn, row['id'])]
            return [{**{k: row[k] for k in ("id", "title", "kind", "status", "duration_ms", "last_active_at", "generation")},
                     'cleanup_pending': cleanup_pending(conn, row['id']), **reads._capabilities(row)} for row in rows]
    finally:
        conn.close()


def upload_material(db_path, content, filename):
    if not content:
        raise ParamError("文件为空", step="ingest")
    conn = connect(db_path)
    try:
        db = Path(db_path).resolve()
        return receive_material(content, filename, conn=conn, materials_dir=db.parent / "materials" / db.name)
    finally:
        conn.close()


def initialize(db_path):
    conn = connect(db_path)
    try:
        init_schema(conn)
    finally:
        conn.close()


def note_snapshot(db_path, material_id, note_id=None):
    """Read committed notes and the selected source without changing activity."""
    with closing(connect(db_path)) as conn:
        reads = ReadTools(conn, track_access=False)
        result = reads.get_note(material_id)
        selected = next((n for n in result.data.get("notes", [])
                         if type(note_id) is int and n["note_id"] == note_id and n.get("label")), None)
        source = None
        if selected:
            if result.data["kind"] == "pdf":
                args = {"pages": selected.get("pages", [selected["page"]])}
            else:
                start, end = selected["start_ms"], selected["end_ms"]
                if end is None:
                    row = conn.execute("SELECT start_ms,end_ms FROM transcript_segments WHERE material_id=? "
                        "AND start_ms<=? AND end_ms>? ORDER BY start_ms,id LIMIT 1", (material_id, start, start)).fetchone()
                    if row is None:
                        return result, selected, ToolResult.incomplete("该时间点没有覆盖它的已存字幕，不以邻近片段代替原文")
                    start, end = row["start_ms"], row["end_ms"]
                args = {"start_ms": start, "end_ms": end}
            try:
                source = reads.read_source(material_id, **args)
                if result.data["kind"] == "pdf" and source.data.get("source_scope") == "physical_pages":
                    blocks = read_note_sources(db_path, material_id, selected)
                    if blocks:
                        source = ToolResult(source.outcome, source.reason,
                            {**source.data, "source_scope": "note_sources", "blocks": blocks})
                    else:
                        source = ToolResult.degraded("该条目缺少可核实的段落映射，仅展示来源页全文，不能视为精确段落定位。"
                            + ("；" + source.reason if source.reason else ""), source.data)
            except StudyPilotError as exc:
                source = ToolResult.incomplete(error_summary(exc, step="ui.source"))
        return result, selected, source


def paper_page_snapshot(db_path, material_id, page):
    """Explicit context browsing; it does not change the selected note's citations."""
    with closing(connect(db_path)) as conn:
        result = ReadTools(conn, track_access=False).read_source(material_id, page=page)
        if result.data.get("source_scope") == "physical_pages":
            blocks = read_cached_page_blocks(db_path, material_id)
            return ToolResult(result.outcome, result.reason, {**result.data, "blocks": blocks[page - 1]})
        return result

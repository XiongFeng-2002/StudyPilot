"""Shared final-note snapshot and short SQLite write transaction for derived indexes."""

from contextlib import contextmanager
import hashlib
import json

from ..errors import ParamError
from ..storage import repository
from ..storage.ownership import cleanup_pending

BODY_FILTER = "TRIM(text)<>'' AND text NOT IN ('[本节未完成]','[画面缺失]')"


def validate_scope(material_id, start_ms, end_ms, limit):
    if (type(limit) is not int or not 1 <= limit <= 200 or
            (material_id is not None and (type(material_id) is not int or material_id <= 0)) or
            (start_ms is not None and (type(start_ms) is not int or start_ms < 0)) or
            (end_ms is not None and (type(end_ms) is not int or end_ms <= 0)) or
            (start_ms is not None and end_ms is not None and end_ms <= start_ms)):
        raise ParamError("数量须为 1–200，材料 ID 为正整数，时间范围须为非负起点和更大的终点", step="retrieval.query")


def scope_filter(material_id, start_ms, end_ms):
    """SQL for notes aliased as n: overlap [start,end), or contain a timestamp anchor."""
    clauses, params = ["(? IS NULL OR n.material_id=?)"], [material_id, material_id]
    if start_ms is not None or end_ms is not None:
        clauses.append("n.page IS NULL AND n.start_ms IS NOT NULL")
    if start_ms is not None:
        clauses.append("((n.end_ms IS NULL AND n.start_ms>=?) OR n.end_ms>?)")
        params.extend([start_ms, start_ms])
    if end_ms is not None:
        clauses.append("n.start_ms<?")
        params.append(end_ms)
    return " AND ".join(clauses), params


def final_entries(conn, material_id):
    material = repository.get_material(conn, material_id)
    if material is None or material["status"] == "deleted" or material["notes_merged_at"] is None or cleanup_pending(conn, material_id):
        return None, []
    rows = [dict(r) for r in conn.execute(
        f"SELECT id,material_id,section,text,start_ms,end_ms,page,pages_json FROM notes WHERE material_id=? AND {BODY_FILTER} ORDER BY id",
        (material_id,))]
    # A nullable migration alone must not invalidate old indexes or trigger new embeddings.
    for row in rows:
        if row["pages_json"] is None:
            del row["pages_json"]
    version = hashlib.sha256(json.dumps([material_id, material["notes_merged_at"], rows],
                                       ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return version, rows


@contextmanager
def index_transaction(conn, *, write=True):
    if conn.in_transaction:
        raise ParamError("索引连接含未提交事务", step="index")
    with conn:
        conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        yield

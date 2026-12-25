"""Approval receipts are audit records, never a source of live authorization."""

from collections.abc import Mapping
import json
import time

from ..errors import ParamError
from ..kb.entries import final_entries
from ..tools.contract import PAPER_TOOL_SPECS, VIDEO_TOOL_SPECS
from . import repository as repo


def record_approvals(conn, task_id, scopes, *, actor, source):
    if (any(not isinstance(v, str) or not v.strip() for v in (task_id, actor, source))
            or not isinstance(scopes, (tuple, list)) or not scopes or conn.in_transaction):
        raise ParamError("审批回执需要任务、操作者、来源、范围和独立事务", step="approval.record")
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        for scope in scopes:
            if not isinstance(scope, Mapping) or type(scope.get("material_id")) is not int:
                raise ParamError("审批材料ID非法", step="approval.record")
            mid, operations = scope["material_id"], scope.get("operations")
            material = repo.get_material(conn, mid)
            if not material or material["status"] == "deleted" or material["kind"] not in ("video", "pdf"):
                raise ParamError("审批材料不存在、已删除或类型不支持", step="approval.record")
            specs = VIDEO_TOOL_SPECS if material["kind"] == "video" else PAPER_TOOL_SPECS
            allowed = ({"ensure_indexes"} if source == "derived_index_repair" else
                       {"delete_material", "reset_material"} if source == "user_lifecycle" else {s.name for s in specs})
            if (not isinstance(operations, (list, tuple)) or not operations
                    or any(not isinstance(op, str) or op not in allowed for op in operations)):
                raise ParamError("审批操作超出材料类型或派生修复范围", step="approval.record")
            if source not in ("derived_index_repair", "user_lifecycle") and scope.get("generation", 0) != material["generation"]:
                raise ParamError("材料已重做，原确认过期，请重新确认", step="approval.generation")
            if source == "derived_index_repair" and not final_entries(conn, mid)[1]:
                raise ParamError("派生索引修复需要已提交的非空最终笔记", step="approval.record")
            normalized = json.dumps(sorted(set(operations)))
            saved = conn.execute("SELECT generation FROM approval_receipts WHERE task_id=? AND material_id=? AND operations_json=?",
                                 (task_id, mid, normalized)).fetchone()
            if saved and source != "user_lifecycle" and saved[0] != material["generation"]:
                raise ParamError("重做后旧任务不能续权，请新建任务并重新确认", step="approval.generation")
            conn.execute("INSERT INTO approval_receipts (task_id,material_id,operations_json,actor,source,created_at,generation) "
                         "VALUES (?,?,?,?,?,?,?) ON CONFLICT DO NOTHING",
                (task_id, mid, normalized, actor, source, time.time(), material["generation"]))


def list_approvals(conn, task_id):
    rows = [dict(row) for row in conn.execute(
        "SELECT * FROM approval_receipts WHERE task_id=? ORDER BY created_at,material_id,operations_json", (task_id,))]
    for row in rows:
        row["operations"] = json.loads(row.pop("operations_json"))
    return rows

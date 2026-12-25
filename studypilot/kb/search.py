"""Retrieve final-note evidence; the main Agent owns sufficiency and final answers."""
import re

from ..citations import citation_label, note_location as _note_location
from ..errors import DataError, ParamError
from ..net.budget import remaining_seconds
from ..pipeline.notes import _saved_summary
from ..storage import repository
from ..tools.contract import ToolResult
from ..tools.readers import ReadTools, _integer
from .retrieval import HybridRetriever

_FIELDS = ("id", "material_id", "section", "text", "start_ms", "end_ms", "page", "pages_json", "title", "kind", "duration_ms", "notes_merged_at")
_SELECT = "SELECT n.*,m.title,m.kind,m.duration_ms,m.notes_merged_at,m.status FROM notes n JOIN materials m ON m.id=n.material_id"
_MARKER = re.compile(r"\[材料[^\]\n]*\]")

class SearchTool:
    def __init__(self, conn, *, retriever=None, rebuild_material=None):
        self.conn, self.retriever = conn, retriever
        self.reads = ReadTools(conn)
        self.rebuild_material = rebuild_material if rebuild_material is not None else self._rebuild_material

    def _rebuild_material(self, material_id):
        from ..mcp.notes import index_material

        database = next(r[2] for r in self.conn.execute("PRAGMA database_list") if r[1] == "main")
        if not database:
            raise ParamError("自动索引补建需要文件数据库", step="search.index")
        return index_material(database, material_id)

    def _retrieve(self, question, material_id):
        with self.reads._snapshot():
            if material_id is not None and self.reads._material(material_id) is not None:
                self.reads._touch([material_id])
        if self.retriever is None:
            self.retriever = HybridRetriever(self.conn)
        rebuilt = self.retriever.prepare(self.rebuild_material, material_id=material_id)
        result = self.retriever.query(question, material_id=material_id)
        with self.reads._snapshot():
            self.reads._touch(sorted({r["material_id"] for r in result.data.get("matches", [])}))
        return ToolResult(result.outcome, result.reason, {**result.data, "index_rebuilds": rebuilt})

    def search(self, question, material_id=None):
        if not isinstance(question, str) or not question.strip() or len(question) > 2000:
            raise ParamError("question 必须是 1–2000 字的非空文本", step="search")
        if material_id is not None:
            _integer(material_id, "material_id")
        if not re.search(r"[^\W_]", question):
            return ToolResult.incomplete("问题缺少可检索内容，请补充具体主题", {"state": "invalid_query"})
        remaining_seconds()
        retrieved = self._retrieve(question, material_id)
        if retrieved.outcome.value == "incomplete":
            return retrieved
        data = dict(retrieved.data)
        rows = data.pop("matches")
        limits = [retrieved.reason] if retrieved.reason else []
        evidence = []
        for row in rows:
            try:
                location, label = _note_location(row)
            except DataError as exc:
                return ToolResult.incomplete(str(exc), {"found": True, "state": "invalid_location", **data})
            evidence.append({**location, "title": row["title"] or f"材料{row['material_id']}", "section": row["section"],
                             "text": row["text"][:1600], "truncated": len(row["text"]) > 1600, "label": label})
        with self.reads._snapshot():
            for row in rows:
                current = self.conn.execute(_SELECT + " WHERE n.id=?", (row["id"],)).fetchone()
                if current is None or current["status"] == "deleted" or any(current[k] != row.get(k) for k in _FIELDS):
                    return ToolResult.incomplete("检索后证据已变化，请重新检索", {"state": "source_changed",
                        **{k: data[k] for k in ("retrieval_path", "searched_material_ids", "fallbacks", "index_rebuilds")}})
            missing, unknown, visuals, pending = [], [], [], []
            for mid in sorted({e["material_id"] for e in evidence}):
                material = self.reads._material(mid)
                if material["kind"] == "pdf":
                    parsed = self.reads._pdf_state(material)
                    coverage = parsed.get("paper_notes") if parsed else None
                    if not coverage or not coverage["coverage_complete"]:
                        unknown.append(mid)
                else:
                    plan = repository.list_topic_segments(self.conn, mid)
                    if not plan:
                        unknown.append(mid)
                    missing.extend({"material_id": mid, **{k: s[k] for k in ("segment_index", "start_ms", "end_ms")}}
                                   for s in plan if _saved_summary(s) is None)
                    visuals.extend({"material_id": mid, "segment_index": g["segment_index"]}
                                   for g in repository.list_frame_groups(self.conn, mid) if g["description"] == "[缺画面]")
                if material['indexed_at'] is None:
                    pending.append(mid)
        data = {**data, "found": bool(evidence), "evidence": evidence, "index_pending_material_ids": pending,
                "missing_segments": missing, "coverage_unknown_material_ids": unknown, "missing_visual_segments": visuals}
        if pending:
            limits.append("向量索引未完成，检索后的状态更新不改变本次已返回证据")
        if missing:
            limits.append("含未完成段，仅检索已覆盖笔记")
        if unknown:
            limits.append("原处理覆盖记录缺失或不完整，无法确认整份材料覆盖")
        if visuals:
            limits.append("部分段缺画面，不能据此补造画面细节")
        return ToolResult.degraded("；".join(limits), data) if limits else ToolResult.ok(data)

    def validate_reply(self, text, history):
        return validate_reply(self.conn, text, history)


def validate_reply(conn, text, history):
    """Check final literal citations locally, without creating a model/retrieval client."""
    reads = ReadTools(conn)
    allowed = {}
    for observation in history:
        data = observation.result.data
        if observation.result.outcome.value == "incomplete":
            continue
        if observation.tool_name == "search_notes":
            citations = data.get("evidence", []) if data.get("found") is True else []
            for citation in citations:
                allowed[citation_label(citation)] = ("note", citation, data)
        elif observation.tool_name == "get_note" and data.get("final_note_ready"):
            for note in data.get("notes", []):
                if note.get("label"):
                    allowed[citation_label(note)] = ("final_note", note, note)
        elif observation.tool_name == "read_source" and data.get("source_scope") == "physical_pages":
            for page in data["pages"]:
                if page["text"].strip():
                    citation = {"material_id": data["material_id"], **page}
                    allowed[citation_label(citation)] = ("source", citation, citation)
        elif (observation.tool_name == "read_source" and data.get("transcript_available", True)
              and (data.get("start_ms") is not None or data.get("page") is not None)):
            allowed[citation_label(data)] = ("source", data, {**data, "_range": data.get("requested_range", observation.arguments)})
    markers = _MARKER.findall(text)
    latest = next((o for o in reversed(history) if o.tool_name not in ("reply_validation", "model_output")), None)
    required = bool(latest and latest.result.outcome.value != "incomplete" and (
        (latest.tool_name == "search_notes" and latest.result.data.get("found") is True
         and latest.result.data.get("evidence")) or
        (latest.tool_name == "read_source" and allowed and latest.result.data.get("transcript_available", True))))
    if ("[材料" in _MARKER.sub("", text) or any(m not in allowed for m in markers) or (required and not markers)):
        return ToolResult.incomplete("最终回复引用缺失或不属于已返回证据，请保留真实引用", {"allowed_citations": list(allowed)})
    if not markers:
        return None
    with reads._snapshot():
        for marker in markers:
            kind, citation, data = allowed[marker]
            material = reads._material(citation["material_id"])
            if material is None:
                return ToolResult.incomplete("最终引用材料已不可用，请重新取证")
            if kind in ("note", "final_note"):
                row = conn.execute(_SELECT + " WHERE n.id=? AND n.material_id=?", (citation["note_id"], citation["material_id"])).fetchone()
                original = data if kind == "final_note" else next((e for e in data["evidence"] if e["note_id"] == citation["note_id"]), None)
                if (row is None or material["notes_merged_at"] is None or original is None
                        or (row["text"] if kind == "final_note" else row["text"][:1600]) != original["text"]
                        or kind == "final_note" and row["section"] != original["section"]):
                    return ToolResult.incomplete("最终引用笔记已变化，请重新检索")
                try:
                    valid = _note_location(row)[1] == marker
                except DataError:
                    valid = False
                if not valid:
                    return ToolResult.incomplete("最终引用定位已变化或不合法，请重新检索")
            elif material["kind"] == "video":
                rows = conn.execute("SELECT start_ms,end_ms,text FROM transcript_segments WHERE material_id=? AND end_ms>? AND start_ms<? ORDER BY start_ms,id",
                                         (material["id"], data["_range"]["start_ms"], data["_range"]["end_ms"])).fetchall()
                if (not rows or "\n".join(r["text"] for r in rows) != data["text"]
                        or min(r["start_ms"] for r in rows) != citation["start_ms"]
                        or max(r["end_ms"] for r in rows) != citation["end_ms"]):
                    return ToolResult.incomplete("最终引用原文已变化，请重新读取")
            elif material["kind"] == "pdf":
                from ..pipeline.pdf.source import read_cached_pages
                database = next(row[2] for row in conn.execute("PRAGMA database_list") if row[1] == "main")
                pages = read_cached_pages(database, material["id"]) if database else None
                if pages is None or citation["page"] > len(pages) or pages[citation["page"] - 1] != data["text"]:
                    return ToolResult.incomplete("最终引用原文已变化或不可用，请重新读取")
    return None

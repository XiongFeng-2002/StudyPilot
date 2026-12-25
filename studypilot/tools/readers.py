"""Read persisted material products; only access timestamps may change."""

from contextlib import contextmanager
import math
import time

from ..citations import note_location
from ..errors import DataError, ParamError
from ..kb.bm25 import Bm25Index
from ..pipeline.notes import _saved_summary
from ..pipeline.pdf.parser import read_parse_state
from ..pipeline.video.describe import MISSING_DESCRIPTION
from ..pipeline.video.state import video_state
from ..storage import repository
from ..storage.ownership import cleanup_pending
from .contract import ToolResult


def _integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ParamError(f"{name} 必须是大于等于 {minimum} 的整数", step="tools.read")


class ReadTools:
    """The caller owns the SQLite connection and the trusted cached-PDF reader."""

    def __init__(self, conn, *, pdf_body_reader=None, track_access=True):
        if pdf_body_reader is not None and not callable(pdf_body_reader):
            raise ParamError("PDF 正文读取器必须是可调用的缓存读取函数", step="tools.read")
        if type(track_access) is not bool:
            raise ParamError("track_access 必须是布尔值", step="tools.read")
        self.conn, self.pdf_body_reader, self.track_access = conn, pdf_body_reader, track_access

    @contextmanager
    def _snapshot(self):
        if self.conn.in_transaction:
            raise ParamError("读工具连接含未提交事务，请先提交或使用独立连接", step="tools.read")
        with self.conn:
            self.conn.execute("BEGIN IMMEDIATE" if self.track_access else "BEGIN")
            yield

    def _material(self, material_id):
        material = repository.get_material(self.conn, material_id)
        if material and cleanup_pending(self.conn, material_id):
            raise DataError("材料清理未完成，请先重试删除或重做", step="material.cleanup")
        return material if material and material["status"] != "deleted" else None

    def _touch(self, ids):
        if not self.track_access:
            return
        at = time.time()
        self.conn.executemany("UPDATE materials SET last_active_at=? WHERE id=?", [(at, mid) for mid in ids])

    def _capabilities(self, material):
        ready = not cleanup_pending(self.conn, material["id"]) and material["notes_merged_at"] is not None and self.conn.execute(
            "SELECT 1 FROM notes WHERE material_id=? AND TRIM(text)<>'' AND text NOT IN ('[本节未完成]', '[画面缺失]') LIMIT 1",
            (material["id"],)).fetchone() is not None
        local = ready and Bm25Index(self.conn).is_ready(material["id"])
        return {"final_note_ready": ready, "retrieval_paths": (["sqlite", "bm25"] if local else ["sqlite"]) if ready else [],
                "bm25_index_complete": local,
                "vector_index_complete": ready and material["indexed_at"] is not None}

    def _pdf_state(self, material):
        if material["kind"] != "pdf" or cleanup_pending(self.conn, material["id"]):
            return None
        database = next(row[2] for row in self.conn.execute("PRAGMA database_list") if row[1] == "main")
        state = read_parse_state(database, material["id"]) if database else None
        if state is not None:
            from ..pipeline.pdf.layout import read_document
            document = read_document(database, material["id"])
            if document is not None:
                missing = [i for i, f in enumerate(document["figures"]) if f["description"] == MISSING_DESCRIPTION]
                state.update(stage_complete=all(f["description"] is not None for f in document["figures"]),
                             page_count=document["page_count"], figures_total=len(document["figures"]), missing_figures=missing)
                if missing:
                    state.update(degraded=True, warning="；".join(filter(None, [state["warning"], "部分图表缺少可用画面描述"])))
            from ..pipeline.pdf.notes import read_note_state
            state["paper_notes"] = read_note_state(database, material["id"])
        return state

    def list_materials(self, status=None, limit=20, active_after=None, active_before=None, material_id=None):
        _integer(limit, "limit")
        if material_id is not None:
            _integer(material_id, "material_id")
        if limit > 200 or (status is not None and (not isinstance(status, str) or status not in repository.MATERIAL_TRANSITIONS.keys() - {"deleted"})):
            raise ParamError("limit 最多 200，status 必须是未删除的材料状态", step="tools.read")
        for value in (active_after, active_before):
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
                raise ParamError("活动时间必须是有限非负 Unix 秒数", step="tools.read")
        if active_after is not None and active_before is not None and active_after > active_before:
            raise ParamError("活动时间下界不能晚于上界", step="tools.read")
        with self._snapshot():
            matches = repository.list_materials(self.conn, status=status, limit=limit + 1,
                active_after=active_after, active_before=active_before, material_id=material_id)
            materials = matches[:limit]
            rows = [{**{k: m[k] for k in ("id", "kind", "title", "duration_ms", "status", "last_active_at", "notes_merged_at", "indexed_at")},
                     **self._capabilities(m), **({"video_stages": video_state(self.conn, m)} if m["kind"] == "video" else
                                               {"pdf_parse": self._pdf_state(m)} if m["kind"] == "pdf" else {})} for m in materials]
            self._touch([m["id"] for m in materials])
            return ToolResult.ok({"materials": rows, "has_more": len(matches) > limit})

    def get_note(self, material_id, section=None):
        _integer(material_id, "material_id")
        if section is not None and (not isinstance(section, str) or not section.strip()):
            raise ParamError("section 必须是非空章节名", step="tools.read")
        with self._snapshot():
            material = self._material(material_id)
            if material is None:
                return ToolResult.incomplete("材料不存在或已删除", {"material_id": material_id, "notes": []})
            self._touch([material_id])
            data = {"material_id": material_id, "title": material["title"], "kind": material["kind"],
                    "notes": [], **self._capabilities(material)}
            parsed = self._pdf_state(material)
            if parsed is not None:
                data["pdf_parse"] = parsed
            notes = repository.list_notes(self.conn, material_id)
            visible = notes if material["notes_merged_at"] is not None else [n for n in notes if n["text"] == "[本节未完成]"]
            visible = [n for n in visible if section is None or n["section"] == section]
            data["notes"] = [{"note_id": n["id"], **({"pages": repository.note_pages(n)} if material["kind"] == "pdf" and n["page"] is not None else {}),
                **{k: n[k] for k in (
                "material_id", "section", "text", "start_ms", "end_ms", "page", "skill_name", "skill_version", "prompt_version")}}
                for n in visible]
            if data["final_note_ready"]:
                for source, note in zip(visible, data["notes"]):
                    if not source["text"].strip() or source["text"] in ("[本节未完成]", "[画面缺失]"):
                        continue
                    try:
                        note["label"] = note_location({**source, "kind": material["kind"], "duration_ms": material["duration_ms"]})[1]
                    except DataError as exc:
                        note["citation_error"] = str(exc)
            if material["notes_merged_at"] is None:
                return ToolResult.incomplete("最终笔记尚未合并提交，仅可见异常标记，中间正文不可读取", data)
            if material["kind"] == "pdf":
                coverage = parsed.get("paper_notes") if parsed else None
                data.update(coverage=coverage["coverage"] if coverage else [], missing_pages=coverage["missing_pages"] if coverage else [],
                            coverage_complete=coverage["coverage_complete"] if coverage else None,
                            coverage_scope=coverage["coverage_scope"] if coverage else "论文生成覆盖未知")
                if not notes:
                    return ToolResult.incomplete("有合并标记但没有最终笔记条目", data)
                if coverage and not coverage["coverage_complete"]:
                    return ToolResult.degraded("最终笔记的论文页处理覆盖尚不完整", data)
                return ToolResult.degraded(parsed["warning"], data) if parsed and parsed["degraded"] else ToolResult.ok(data)
            plan = repository.list_topic_segments(self.conn, material_id)
            data["coverage"] = [{"segment_index": s["segment_index"], "start_ms": s["start_ms"], "end_ms": s["end_ms"],
                                 "complete": _saved_summary(s) is not None} for s in plan]
            data["missing_segments"] = [s for s in data["coverage"] if not s["complete"]]
            data["coverage_complete"] = not data["missing_segments"] if plan else None
            data["segmentation_degraded"] = bool(plan) and all(not s["topic"] for s in plan)
            if not notes:
                return ToolResult.incomplete("有合并标记但没有最终笔记条目", data)
            warnings = []
            if data["missing_segments"]:
                warnings.append("最终笔记含未完成段，仅可使用已覆盖部分")
            if data["segmentation_degraded"]:
                warnings.append("话题分段失败，使用已保存的等分降级计划")
            if any(n["text"] == "[画面缺失]" for n in notes):
                warnings.append("部分段缺画面，笔记以已有字幕和描述为准")
            return ToolResult.degraded("；".join(warnings), data) if warnings else ToolResult.ok(data)

    def read_source(self, material_id, start_ms=None, end_ms=None, page=None, page_end=None, pages=None):
        _integer(material_id, "material_id")
        with self._snapshot():
            material = self._material(material_id)
            if material is None:
                return ToolResult.incomplete("原文不可用：材料不存在或已删除", {"material_id": material_id})
            if material["kind"] == "video":
                _integer(start_ms, "start_ms", 0)
                _integer(end_ms, "end_ms", 0)
                if page is not None or page_end is not None or pages is not None or end_ms <= start_ms or (material["duration_ms"] is not None and end_ms > material["duration_ms"]):
                    raise ParamError("视频区间须在材料时长内，且不能使用页码", step="tools.read")
                rows = [dict(r) for r in self.conn.execute(
                    "SELECT start_ms,end_ms,text,speaker FROM transcript_segments WHERE material_id=? AND end_ms>? AND start_ms<? ORDER BY start_ms,id",
                    (material_id, start_ms, end_ms)).fetchall()]
                # Group bounds are inclusive sample timestamps, not continuous video coverage.
                visuals = [dict(r) for r in self.conn.execute(
                    "SELECT id AS group_id,segment_index,start_ms,end_ms,description,model FROM frame_groups "
                    "WHERE material_id=? AND start_ms>=0 AND end_ms>=start_ms AND end_ms>=? AND start_ms<? "
                    "AND TRIM(description)<>'' AND TRIM(description)<>? ORDER BY start_ms,end_ms,id",
                    (material_id, start_ms, end_ms, MISSING_DESCRIPTION)).fetchall()]
                data = {"material_id": material_id, "requested_range": {"start_ms": start_ms, "end_ms": end_ms},
                        "transcript_available": bool(rows), "segments": rows, "visual_groups": visuals,
                        "visual_note": ("整组VLM生成描述，仅基于采样帧，可能包含请求区间外内容；不是逐秒原画面证据，不保证覆盖整个请求区间。"
                                        if visuals else "该区间没有可用的已存画面描述，不代表没有画面；不使用邻近组冒充命中。")}
                self._touch([material_id])
                if not rows:
                    if visuals:
                        return ToolResult.degraded("字幕原文不可用：仅提供已存VLM画面描述，不能当作发言原文或字幕引用", data)
                    return ToolResult.incomplete("原文不可用：该区间没有已落库转写，不能据此断言原材料没有内容", data)
                return ToolResult.ok({**data, "text": "\n".join(r["text"] for r in rows),
                    "start_ms": min(r["start_ms"] for r in rows), "end_ms": max(r["end_ms"] for r in rows)})
            if material["kind"] != "pdf" or start_ms is not None or end_ms is not None:
                raise ParamError("PDF 不使用时间区间，其他材料类型尚不支持原文读取", step="tools.read")
            if page_end is not None and page is None:
                raise ParamError("page_end 必须与起始页 page 一起提供", step="tools.read")
            if pages is not None and (page is not None or page_end is not None):
                raise ParamError("pages不能与page/page_end同时使用", step="tools.read")
            if page is not None or pages is not None:
                if pages is not None:
                    if not isinstance(pages, list) or not pages:
                        raise ParamError("pages必须是非空物理页列表", step="tools.read")
                    for p in pages:
                        _integer(p, "pages")
                    if len(set(pages)) != len(pages):
                        raise ParamError("pages不能重复", step="tools.read")
                    selected_pages = sorted(pages)
                    requested = {"pages": selected_pages}
                else:
                    _integer(page, "page")
                    stop = page if page_end is None else page_end
                    _integer(stop, "page_end")
                    if stop < page:
                        raise ParamError("结束页不能小于起始页", step="tools.read")
                    selected_pages = list(range(page, stop + 1))
                    requested = {"page": page, "page_end": stop}
                from ..pipeline.pdf.source import read_cached_pages
                database = next(row[2] for row in self.conn.execute("PRAGMA database_list") if row[1] == "main")
                pages = read_cached_pages(database, material_id) if database else None
                data = {"material_id": material_id, "requested_range": requested}
                if pages is None:
                    return ToolResult.incomplete("PDF 原文不可用：缺少可靠的已解析逐页正文缓存", data)
                if selected_pages[-1] > len(pages):
                    raise ParamError(f"PDF 页码超出范围：共有 {len(pages)} 个物理页", step="tools.read")
                selected = [{"page": i, "text": pages[i - 1]} for i in selected_pages]
                parsed = self._pdf_state(material)
                data.update(page=selected_pages[0], page_count=len(pages), pages=selected,
                            text="\n\n".join(p["text"] for p in selected), source_scope="physical_pages",
                            truncated=False, pdf_parse=parsed)
                if page is not None:
                    data["page_end"] = stop
                self._touch([material_id])
                if not any(p["text"].strip() for p in selected):
                    return ToolResult.incomplete("请求页没有可用的已解析正文，不以图表描述或笔记代替原文", data)
                return ToolResult.degraded(parsed["warning"], data) if parsed and parsed["degraded"] else ToolResult.ok(data)
            self._touch([material_id])
            if self.pdf_body_reader is None:
                return ToolResult.incomplete("PDF 原文不可用：尚未接入已解析正文", {"material_id": material_id})
            body = self.pdf_body_reader(material)
            if not isinstance(body, str):
                raise DataError("已解析 PDF 正文必须是文本", step="tools.read")
            if not body.strip():
                return ToolResult.incomplete("PDF 原文不可用：没有已解析正文", {"material_id": material_id})
            parsed = self._pdf_state(material)
            reason = "未指定页码，仅提供已解析正文预览；精确读取请指定page"
            if parsed and parsed["degraded"]:
                reason += "；" + parsed["warning"]
            return ToolResult.degraded(reason, {"material_id": material_id,
                "text": body[:8000], "truncated": len(body) > 8000, "page": None, "source_scope": "body_preview",
                **({"pdf_parse": parsed} if parsed else {})})

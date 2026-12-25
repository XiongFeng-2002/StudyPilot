"""Filtered recall, RRF, rerank, and explicit local fallbacks."""

from ..config import load_kb_config, load_retrieval_config
from ..errors import DataError, ParamError, classify_exception, error_summary
from ..llm import LLMClient
from ..net.budget import BudgetExceeded, remaining_seconds
from ..net.retry import call_with_retry
from ..tools.contract import ToolResult
from .bm25 import Bm25Index
from .embedding import embed
from .entries import final_entries, index_transaction, scope_filter, validate_scope
from .rerank import rerank
from .vector import VectorIndex


def rrf(*rankings, limit=20):
    """Rank-only fusion; k=60, one-based ranks, stable ID ties, no score mixing."""
    scores = {}
    for ranking in rankings:
        seen = set()
        for row in ranking:
            nid = row["id"]
            if nid not in seen:
                seen.add(nid)
                scores[nid] = scores.get(nid, 0.0) + 1 / (60 + len(seen))
    return [{"id": nid, "rrf_score": scores[nid]}
            for nid in sorted(scores, key=lambda nid: (-scores[nid], nid))[:limit]]


class HybridRetriever:
    def __init__(self, conn, *, config=None, settings=None, index_settings=None,
                 bm25=None, vector=None, client=None, log=None):
        self.conn, self.config, self.settings = conn, config, settings
        self.index_settings, self.client, self.log = index_settings, client, log
        self.bm25 = bm25 if bm25 is not None else Bm25Index(conn)
        self.vector = vector

    def _snapshot(self, scope):
        predicate, params = scope_filter(**scope)
        with index_transaction(self.conn, write=False):
            materials = [dict(r) for r in self.conn.execute(
                "SELECT * FROM materials WHERE status!='deleted' AND (? IS NULL OR id=?) ORDER BY id",
                (scope["material_id"], scope["material_id"]))]
            eligible = {r[0] for r in self.conn.execute(f"SELECT n.id FROM notes n WHERE {predicate}", params)}
            available, stamp, notes = [], {}, {}
            for material in materials:
                version, rows = final_entries(self.conn, material["id"])
                if not version or not rows:
                    continue
                available.append(material["id"])
                scoped = [r for r in rows if r["id"] in eligible]
                if not scoped:
                    continue
                fields = {k: material[k] for k in ("title", "kind", "duration_ms", "notes_merged_at")}
                stamp[material["id"]] = (version, fields)
                notes.update({r["id"]: {**r, **fields} for r in scoped})
            data = {"searched_material_ids": list(stamp),
                    "unavailable_material_ids": [m["id"] for m in materials if m["id"] not in available],
                    "index_pending_material_ids": [m["id"] for m in materials
                                                   if m["id"] in stamp and m["indexed_at"] is None]}
            if not available:
                data["state"] = "unprocessed" if materials else "material_unavailable"
            return data, stamp, notes

    def _current(self, scope, stamp):
        remaining_seconds()
        state, current, _ = self._snapshot(scope)
        if current != stamp:
            raise DataError("检索期间最终笔记或可用材料发生变化，请重新查询", step="retrieval.source_changed")
        return state

    @staticmethod
    def _candidates(rows, notes):
        result, seen = [], set()
        for row in rows:
            nid = row["id"]
            if (type(nid) is not int or nid not in notes or
                    any(row.get(k) != notes[nid][k] for k in
                        ("material_id", "section", "text", "start_ms", "end_ms", "page"))
                    or row.get("pages_json") != notes[nid].get("pages_json")):
                raise DataError("检索候选不属于当前范围或正文已变化", step="retrieval.candidates")
            if nid not in seen:
                result.append(row)
                seen.add(nid)
        return result

    def _service(self):
        self.config = self.config or load_kb_config()
        self.client = self.client or LLMClient(self.config, timeout=self.settings.timeout)

    def _call(self, fn):
        return call_with_retry(fn, attempts=self.settings.attempts)

    def _fallback(self, exc, step, detail, data):
        err = classify_exception(exc)
        data["fallbacks"].append({"step": step, "kind": err.kind, "detail": detail,
                                  "error": error_summary(err, step=step, service="知识库")[:500]})
        if self.log is not None:
            self.log.record(step=step, service="知识库", kind=err.kind, detail=detail)

    def prepare(self, rebuild_material, *, material_id=None):
        """Inspect both derived indexes; delegate each pending material once."""
        validate_scope(material_id, None, None, 5)
        if not callable(rebuild_material):
            raise ParamError("索引补建入口必须可调用", step="retrieval.prepare")
        remaining_seconds()
        state, _, _ = self._snapshot(dict(material_id=material_id, start_ms=None, end_ms=None))
        attempts = []
        for mid in state["searched_material_ids"]:
            remaining_seconds()
            try:
                with index_transaction(self.conn, write=False):
                    ready = self.bm25.is_ready(mid) and mid not in state["index_pending_material_ids"]
                    if ready:
                        if self.vector is None:
                            self.vector = VectorIndex(self.conn, config=self.config, settings=self.index_settings)
                        self.vector._open()
                        ready = self.vector._matches(mid, *self.vector._snapshot(mid))
            except BudgetExceeded:
                raise
            except Exception:
                ready = False
            if ready:
                continue
            # No SQLite transaction may span the notes writer (later an MCP call).
            try:
                result = rebuild_material(mid)
                if not isinstance(result, ToolResult):
                    raise DataError("索引入口未返回 ToolResult", step="retrieval.prepare")
                attempts.append({"material_id": mid, "outcome": result.outcome.value, "reason": result.reason,
                    **{k: result.data.get(k, False) for k in ("bm25_index_complete", "vector_index_complete")}})
            except BudgetExceeded:
                raise
            except Exception as exc:
                attempts.append({"material_id": mid, "outcome": "incomplete", "reason": error_summary(exc)[:500]})
            remaining_seconds()
        return attempts

    def query(self, question, *, material_id=None, start_ms=None, end_ms=None, limit=5):
        validate_scope(material_id, start_ms, end_ms, limit)
        if not isinstance(question, str) or not question.strip() or len(question) > 2000:
            raise ParamError("查询须为 1–2000 字", step="retrieval.query")
        self.settings = self.settings or load_retrieval_config()
        if limit > self.settings.candidates:
            raise ParamError("返回数量不能大于初筛候选数", step="retrieval.query")
        scope = dict(material_id=material_id, start_ms=start_ms, end_ms=end_ms)
        data = {"fallbacks": [], "retrieval_path": "hybrid", "ordering": "rerank"}
        try:
            remaining_seconds()
            state, stamp, notes = self._snapshot(scope)
            data.update(state)
            remaining_seconds()
            if "state" in state:
                return ToolResult.incomplete("没有已合并的可检索笔记；材料未处理、笔记不可用或材料不存在", data)
            if not notes:
                return ToolResult.ok({**data, "retrieval_path": "none", "ordering": "none", "found": False, "matches": []})
            lexical = self._candidates(self.bm25.query(question, **scope, limit=self.settings.candidates), notes)
            self._current(scope, stamp)
            try:
                if data["index_pending_material_ids"]:
                    raise DataError("范围内存在向量索引未完成的材料", step="retrieval.vector")
                self._service()
                embedding = self._call(lambda: embed(self.client, [question], model=self.config.embedding_model))[0]
                if self.vector is None:
                    self.vector = VectorIndex(self.conn, config=self.config, settings=self.index_settings)
                semantic = self._candidates(self.vector.query(embedding, **scope, limit=self.settings.candidates), notes)
                current = self._current(scope, stamp)
                data["index_pending_material_ids"] = current["index_pending_material_ids"]
                if current["index_pending_material_ids"]:
                    raise DataError("检索期间向量索引已失效", step="retrieval.vector")
            except BudgetExceeded:
                raise
            except Exception as exc:
                self._fallback(exc, "retrieval.vector", "本次用 BM25 兜底", data)
                data.update(retrieval_path="bm25", ordering="bm25")
                candidates = [{"id": r["id"], "bm25_score": r["score"]} for r in lexical]
            else:
                candidates = rrf(semantic, lexical, limit=self.settings.candidates)
                if not candidates:
                    data["ordering"] = "none"
                if candidates:
                    try:
                        scores = self._call(lambda: rerank(self.client, question,
                            [notes[r["id"]]["text"] for r in candidates], model=self.config.rerank_model))
                        candidates = [dict(row, rerank_score=score) for row, score in zip(candidates, scores)]
                        candidates.sort(key=lambda row: -row["rerank_score"])
                    except BudgetExceeded:
                        raise
                    except Exception as exc:
                        self._fallback(exc, "retrieval.rerank", "未重排序，使用 RRF 排序", data)
                        data["ordering"] = "rrf"
            data.update(self._current(scope, stamp))
            matches = [{**notes[row["id"]], **row} for row in candidates[:limit]]
            data.update(found=bool(matches), matches=matches)
            if data["fallbacks"]:
                return ToolResult.degraded(data["fallbacks"][0]["detail"], data)
            return ToolResult.ok(data)
        except BudgetExceeded:
            raise
        except Exception as exc:
            data.update(state="retrieval_failed", error=error_summary(exc)[:500])
            return ToolResult.incomplete("检索未完成，不能当作未命中", data)

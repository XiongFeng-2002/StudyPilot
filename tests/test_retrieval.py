"""Offline tests: real SQLite/Chroma, synthetic models only."""

from dataclasses import replace
import sqlite3
from types import SimpleNamespace

import pytest

from studypilot.agent.context import TaskContext
from studypilot.agent.registry import default_registry
from studypilot.agent.runtime import AgentRuntime
from studypilot.agent.trace import TraceRecorder, read_traces
from studypilot.config import IndexConfig, KbConfig, LlmConfig, RetrievalConfig, load_retrieval_config
from studypilot.errors import DataError, NetworkError, ParamError, QuotaError
from studypilot.kb.bm25 import Bm25Index
from studypilot.kb.retrieval import HybridRetriever, rrf
from studypilot.kb.vector import VectorIndex
from studypilot.mcp.notes import rebuild_bm25_material
from studypilot.net.budget import BudgetExceeded, execution_budget
from studypilot.net.retry import FallbackLog
from studypilot.storage import repository as repo
from studypilot.storage.db import connect, init_schema
from studypilot.tools.contract import ToolOutcome
from test_runtime import Model, tool

KB = KbConfig("https://unused.invalid/v1", "test-only", "synthetic-embedding", "synthetic-rerank")


class Client:
    def __init__(self):
        self.embeddings, self.requests = [], []
        self.embedding_errors, self.rerank_errors = [], []
        self.on_embed = self.on_rerank = None
        self.scores = None
        self.response = None

    def _embeddings(self, texts, *, model):
        self.embeddings.append((list(texts), model))
        if self.embedding_errors:
            raise self.embedding_errors.pop(0)
        if self.on_embed:
            self.on_embed()
        return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=[1.0, 0.0]) for i, _ in enumerate(texts)])

    def request(self, path, body):
        self.requests.append((path, body))
        if self.rerank_errors:
            raise self.rerank_errors.pop(0)
        if self.on_rerank:
            self.on_rerank()
        if self.response is not None:
            return self.response
        scores = self.scores if self.scores is not None else list(range(len(body["documents"])))
        return {"results": [{"index": i, "relevance_score": score}
                            for i, score in reversed(list(enumerate(scores)))]}


class Index:
    def __init__(self, rows):
        self.rows, self.calls, self.error = rows, [], None

    def query(self, value, **kwargs):
        self.calls.append((value, kwargs))
        if self.error:
            raise self.error
        return self.rows[:kwargs["limit"]]


@pytest.fixture
def env(tmp_path):
    db = tmp_path / "notes.sqlite"
    conn = connect(db)
    init_schema(conn)
    mid = repo.create_material(conn, kind="video", title="fixture", status="done", duration_ms=10000)
    for i in range(5):
        repo.add_note(conn, material_id=mid, section="attention", text=f"attention position item{i}", start_ms=i * 1000)
    with conn:
        conn.execute("UPDATE materials SET notes_merged_at=1,indexed_at=1 WHERE id=?", (mid,))
        conn.execute("UPDATE notes SET end_ms=3000 WHERE material_id=? AND start_ms=1000", (mid,))
    rows = repo.list_notes(conn, mid)
    client = Client()
    lexical = Index([{**r, "score": 1000000 - i} for i, r in enumerate(rows)])
    semantic = Index([{**r, "distance": i / 10} for i, r in enumerate(reversed(rows))])
    settings = RetrievalConfig(candidates=5)
    retriever = HybridRetriever(conn, config=KB, settings=settings, bm25=lexical, vector=semantic, client=client)
    try:
        yield SimpleNamespace(conn=conn, db=db, mid=mid, rows=rows, client=client, lexical=lexical,
                              semantic=semantic, retriever=retriever, tmp=tmp_path)
    finally:
        conn.close()


def test_rrf_uses_ranks_deduplicates_and_has_stable_ties():
    a = [{"id": 2, "score": 1e9}, {"id": 2}, {"id": 1}]
    b = [{"id": 1, "distance": -1e9}, {"id": 2}, {"id": 3}]
    rows = rrf(a, b, limit=2)
    assert [r["id"] for r in rows] == [1, 2]
    assert all(r["rrf_score"] == pytest.approx(1 / 61 + 1 / 62) for r in rows)
    assert rrf([], [], limit=5) == []


def test_hybrid_reranks_exact_fused_candidates_and_preserves_notes(env):
    before = repo.list_notes(env.conn, env.mid)
    fused = rrf(env.semantic.rows, env.lexical.rows, limit=5)
    result = env.retriever.query("position", material_id=env.mid, limit=3)
    assert result.is_ok and result.data["found"] is True
    assert result.data["retrieval_path"] == "hybrid" and result.data["ordering"] == "rerank"
    assert [r["id"] for r in result.data["matches"]] == [r["id"] for r in reversed(fused)][:3]
    body = env.client.requests[0][1]
    assert body["top_n"] == 5 and body["model"] == KB.rerank_model
    assert body["documents"] == [before[r["id"] - before[0]["id"]]["text"] for r in fused]
    assert all(r["material_id"] == env.mid and r["section"] == "attention" for r in result.data["matches"])
    assert repo.list_notes(env.conn, env.mid) == before


def test_candidates_capped_before_rerank_and_ties_keep_rrf(env):
    env.retriever.settings = RetrievalConfig(candidates=3)
    env.client.scores = [0, 0, 0]
    result = env.retriever.query("position", limit=2)
    expected = rrf(env.semantic.rows[:3], env.lexical.rows[:3], limit=3)
    assert [r["id"] for r in result.data["matches"]] == [r["id"] for r in expected[:2]]
    assert len(env.client.requests[0][1]["documents"]) == 3
    assert env.lexical.calls[0][1]["limit"] == env.semantic.calls[0][1]["limit"] == 3


@pytest.mark.parametrize("error", [NetworkError("offline"), QuotaError("quota"), ParamError("auth"), DataError("shape")])
def test_embedding_failure_returns_only_bm25_and_skips_rerank(env, monkeypatch, error):
    monkeypatch.setattr("studypilot.net.retry.time.sleep", lambda _: None)
    env.client.embedding_errors = [error, error]
    log = FallbackLog()
    env.retriever.log = log
    result = env.retriever.query("position", limit=2)
    assert result.outcome is ToolOutcome.DEGRADED and result.reason == "本次用 BM25 兜底"
    assert result.data["ordering"] == result.data["retrieval_path"] == "bm25"
    assert [r["id"] for r in result.data["matches"]] == [r["id"] for r in env.lexical.rows[:2]]
    assert len(env.client.embeddings) == (2 if error.retryable else 1)
    assert not env.client.requests and not env.semantic.calls
    assert result.data["fallbacks"][0]["step"] == "retrieval.vector" and len(log) == 1


@pytest.mark.parametrize("error", [NetworkError("offline"), QuotaError("quota"), DataError("bad response")])
def test_rerank_failure_preserves_rrf_not_lexical_order(env, monkeypatch, error):
    monkeypatch.setattr("studypilot.net.retry.time.sleep", lambda _: None)
    env.client.rerank_errors = [error, error]
    result = env.retriever.query("position", limit=5)
    expected = rrf(env.semantic.rows, env.lexical.rows, limit=5)
    assert result.reason == "未重排序，使用 RRF 排序" and result.outcome is ToolOutcome.DEGRADED
    assert result.data["retrieval_path"] == "hybrid" and result.data["ordering"] == "rrf"
    assert [r["id"] for r in result.data["matches"]] == [r["id"] for r in expected]
    assert all("rerank_score" not in r for r in result.data["matches"])
    assert len(env.client.requests) == (2 if error.retryable else 1)


def test_malformed_real_rerank_parser_falls_back_without_retry(env):
    env.client.response = {"results": [{"index": 0, "relevance_score": 0.5}] * 5}
    result = env.retriever.query("position")
    assert result.reason == "未重排序，使用 RRF 排序"
    assert len(env.client.requests) == 1


def test_network_recovers_with_one_retry_and_no_degradation(env, monkeypatch):
    monkeypatch.setattr("studypilot.net.retry.time.sleep", lambda _: None)
    env.client.embedding_errors = [NetworkError("temporary")]
    env.client.rerank_errors = [NetworkError("temporary")]
    result = env.retriever.query("position")
    assert result.is_ok and not result.data["fallbacks"]
    assert len(env.client.embeddings) == len(env.client.requests) == 2


def test_missing_config_degrades_without_building_model_client(env, monkeypatch):
    env.retriever.config = env.retriever.client = None

    def missing():
        raise ParamError("missing config")

    monkeypatch.setattr("studypilot.kb.retrieval.load_kb_config", missing)
    result = env.retriever.query("position")
    assert result.reason == "本次用 BM25 兜底" and not env.client.embeddings


def test_incomplete_material_vector_coverage_does_not_silently_search_subset(env):
    mid = repo.create_material(env.conn, kind="video", status="done")
    repo.add_note(env.conn, material_id=mid, section="other", text="attention other", start_ms=0)
    with env.conn:
        env.conn.execute("UPDATE materials SET notes_merged_at=1 WHERE id=?", (mid,))
    result = env.retriever.query("position")
    assert result.reason == "本次用 BM25 兜底" and not env.client.embeddings
    assert result.data["index_pending_material_ids"] == [mid]
    assert env.retriever.query("position", material_id=env.mid).is_ok


def test_index_invalidation_during_embedding_degrades_without_old_publication(env):
    def invalidate():
        with env.conn:
            env.conn.execute("UPDATE materials SET indexed_at=NULL WHERE id=?", (env.mid,))

    env.client.on_embed = invalidate
    result = env.retriever.query("position")
    assert result.reason == "本次用 BM25 兜底" and not env.client.requests


def test_vector_store_error_and_bad_candidate_degrade(env):
    env.semantic.error = RuntimeError("collection unavailable")
    assert env.retriever.query("position").reason == "本次用 BM25 兜底"
    env.semantic.error = None
    env.semantic.rows = [{**env.rows[0], "material_id": 98765}]
    assert env.retriever.query("position").reason == "本次用 BM25 兜底"


def test_bm25_unavailable_is_incomplete_not_a_miss(env):
    env.lexical.error = DataError("index not ready")
    result = env.retriever.query("position")
    assert result.outcome is ToolOutcome.INCOMPLETE and "found" not in result.data
    assert not env.client.embeddings and not env.client.requests


@pytest.mark.parametrize("stage", ["before", "bm25", "embedding", "vector", "rerank"])
def test_budget_exhaustion_never_degrades(env, stage):
    def expired(*args, **kwargs):
        raise BudgetExceeded("stop")

    if stage == "before":
        with execution_budget(0), pytest.raises(BudgetExceeded):
            env.retriever.query("position")
    else:
        if stage == "bm25":
            env.lexical.query = expired
        elif stage == "embedding":
            env.client.on_embed = expired
        elif stage == "vector":
            env.semantic.query = expired
        else:
            env.client.on_rerank = expired
        with pytest.raises(BudgetExceeded):
            env.retriever.query("position")


@pytest.mark.parametrize("stage,change", [("embedding", "text"), ("rerank", "text"),
                                         ("rerank", "deleted"), ("rerank", "unmerged"),
                                         ("rerank", "location")])
def test_note_changes_while_waiting_never_return_stale_candidates(env, stage, change):
    def update():
        with env.conn:
            if change == "text":
                env.conn.execute("UPDATE notes SET text='new body' WHERE id=?", (env.rows[0]["id"],))
            elif change == "location":
                env.conn.execute("UPDATE notes SET start_ms=999 WHERE id=?", (env.rows[0]["id"],))
            elif change == "deleted":
                env.conn.execute("UPDATE materials SET status='deleted' WHERE id=?", (env.mid,))
            else:
                env.conn.execute("UPDATE materials SET notes_merged_at=NULL WHERE id=?", (env.mid,))

    if stage == "embedding":
        env.client.on_embed = update
    else:
        env.client.on_rerank = update
    result = env.retriever.query("position")
    assert result.outcome is ToolOutcome.INCOMPLETE and "matches" not in result.data
    assert "found" not in result.data and "source_changed" in result.data["error"]


def test_unmerged_deleted_and_annotation_materials_are_not_searchable(env):
    with env.conn:
        env.conn.execute("UPDATE materials SET notes_merged_at=NULL WHERE id=?", (env.mid,))
    assert env.retriever.query("position").data["state"] == "unprocessed"
    with env.conn:
        env.conn.execute("UPDATE materials SET status='deleted' WHERE id=?", (env.mid,))
    assert env.retriever.query("position", material_id=env.mid).data["state"] == "material_unavailable"
    assert not env.client.embeddings


def test_filtered_empty_is_not_failure_and_never_calls_models(env):
    result = env.retriever.query("position", start_ms=9000)
    assert result.is_ok and result.data["found"] is False and result.data["matches"] == []
    assert not env.client.embeddings and not env.lexical.calls


def test_actual_no_matches_skips_rerank_and_fallback_miss_remains_degraded(env):
    env.lexical.rows = env.semantic.rows = []
    result = env.retriever.query("missing")
    assert result.is_ok and result.data["found"] is False and not env.client.requests
    assert result.data["ordering"] == "none"
    env.client.embedding_errors = [QuotaError("quota")]
    result = env.retriever.query("missing")
    assert result.outcome is ToolOutcome.DEGRADED and result.data["found"] is False
    assert result.reason == "本次用 BM25 兜底"


@pytest.mark.parametrize("kwargs", [{"start_ms": -1}, {"end_ms": 0}, {"start_ms": 2, "end_ms": 2},
                                    {"start_ms": True}, {"end_ms": "3"}, {"material_id": False},
                                    {"limit": 0}, {"limit": 6}, {"limit": True}])
def test_invalid_scope_rejected_without_services(env, kwargs):
    with pytest.raises(ParamError):
        env.retriever.query("position", **kwargs)
    assert not env.client.embeddings and not env.lexical.calls


@pytest.mark.parametrize("question", [None, "", "  ", "x" * 2001])
def test_invalid_question(env, question):
    with pytest.raises(ParamError):
        env.retriever.query(question)


@pytest.mark.parametrize("field,value", [("candidates", 0), ("candidates", 201), ("candidates", True),
                                        ("timeout", 0), ("timeout", float("nan")), ("timeout", float("inf")),
                                        ("attempts", 0), ("attempts", 3), ("attempts", True)])
def test_retrieval_settings_validation(field, value):
    with pytest.raises(ParamError):
        replace(RetrievalConfig(), **{field: value})


def test_settings_load_and_query_gateway_uses_short_timeout(env, monkeypatch):
    assert load_retrieval_config({}) == RetrievalConfig(20, 10, 2)
    assert load_retrieval_config({"KB_RETRIEVAL_CANDIDATES": "8", "KB_RETRIEVAL_TIMEOUT": "3",
                                  "KB_RETRIEVAL_ATTEMPTS": "1"}) == RetrievalConfig(8, 3, 1)
    with pytest.raises(ParamError):
        load_retrieval_config({"KB_RETRIEVAL_CANDIDATES": "wrong"})
    made = []

    def factory(cfg, *, timeout):
        made.append((cfg, timeout))
        return env.client

    monkeypatch.setattr("studypilot.kb.retrieval.LLMClient", factory)
    env.retriever.client = None
    assert env.retriever.query("position").is_ok
    assert made == [(KB, 10)]


@pytest.mark.parametrize("backend", ["bm25", "vector"])
def test_real_backends_filter_before_limit_with_half_open_anchor_and_overlap(env, backend, chroma_server):
    if backend == "bm25":
        index = Bm25Index(env.conn)
        index.rebuild(env.mid)
        value = "attention"
    else:
        index = VectorIndex(env.conn, config=KB, settings=chroma_server, client=env.client)
        index.rebuild(env.mid)
        value = [1.0, 0.0]
    scope = dict(material_id=env.mid, start_ms=3000, end_ms=4000, limit=1)
    assert [r["id"] for r in index.query(value, **scope)] == [env.rows[3]["id"]]
    assert {r["id"] for r in index.query(value, material_id=env.mid, start_ms=2000, end_ms=3000)} == {
        env.rows[1]["id"], env.rows[2]["id"]}
    assert {r["id"] for r in index.query(value, material_id=env.mid, start_ms=3000)} == {
        env.rows[3]["id"], env.rows[4]["id"]}
    assert index.query(value, material_id=9999, start_ms=0) == []
    with pytest.raises(ParamError):
        index.query(value, start_ms=100, end_ms=1)


def test_real_hybrid_material_time_filter_and_pdf_exclusion(env, chroma_server):
    pdf = repo.create_material(env.conn, kind="pdf", status="done", title="pdf fixture")
    repo.add_note(env.conn, material_id=pdf, section="attention", text="attention PDF", page=3)
    with env.conn:
        env.conn.execute("UPDATE materials SET notes_merged_at=1 WHERE id=?", (pdf,))
    local = Bm25Index(env.conn)
    vector = VectorIndex(env.conn, config=KB, settings=chroma_server, client=env.client)
    for mid in (env.mid, pdf):
        local.rebuild(mid)
        vector.rebuild(mid)
    retriever = HybridRetriever(env.conn, config=KB, client=env.client, bm25=local, vector=vector)
    pdf_result = retriever.query("attention", material_id=pdf)
    assert pdf_result.is_ok and [r["page"] for r in pdf_result.data["matches"]] == [3]
    result = retriever.query("attention", start_ms=3000, end_ms=4000, limit=1)
    assert result.is_ok and [r["id"] for r in result.data["matches"]] == [env.rows[3]["id"]]
    assert result.data["searched_material_ids"] == [env.mid]
    assert retriever.query("attention", material_id=pdf, start_ms=0).data["found"] is False


def test_ready_real_hybrid_query_runs_on_readonly_sqlite_without_repair(env, chroma_server):
    Bm25Index(env.conn).rebuild(env.mid)
    vector = VectorIndex(env.conn, config=KB, settings=chroma_server, client=env.client)
    vector.rebuild(env.mid)
    marker = repo.get_material(env.conn, env.mid)["indexed_at"]
    with sqlite3.connect(f"file:{env.db.as_posix()}?mode=ro", uri=True) as readonly:
        readonly.row_factory = sqlite3.Row
        retriever = HybridRetriever(readonly, config=KB, client=env.client,
            vector=VectorIndex(readonly, config=KB, settings=vector.settings, collection=vector.collection))
        assert retriever.query("attention", start_ms=3000, end_ms=4000).is_ok
        assert repo.get_material(readonly, env.mid)["indexed_at"] == marker


def test_new_material_during_model_wait_rejects_partial_search(env):
    def add_material():
        mid = repo.create_material(env.conn, kind="video", status="done")
        repo.add_note(env.conn, material_id=mid, section="new", text="new evidence", start_ms=0)
        with env.conn:
            env.conn.execute("UPDATE materials SET notes_merged_at=1,indexed_at=1 WHERE id=?", (mid,))

    env.client.on_rerank = add_material
    result = env.retriever.query("position")
    assert result.outcome is ToolOutcome.INCOMPLETE and "matches" not in result.data
    assert "source_changed" in result.data["error"]


def test_annotation_only_material_is_unavailable_without_external_calls(env):
    with env.conn:
        env.conn.execute("UPDATE notes SET text='[画面缺失]' WHERE material_id=?", (env.mid,))
    result = env.retriever.query("position")
    assert result.outcome is ToolOutcome.INCOMPLETE and not env.client.embeddings


def test_missing_local_index_only_repaired_through_notes_callback_once(env):
    calls = []

    def repair(mid):
        assert not env.conn.in_transaction
        calls.append(mid)
        return rebuild_bm25_material(env.db, mid)

    env.retriever.bm25 = Bm25Index(env.conn, rebuild_material=repair)
    assert env.retriever.query("attention").is_ok
    assert env.retriever.query("attention").is_ok
    assert calls == [env.mid]


@pytest.mark.parametrize("failure,reason", [("vector", "本次用 BM25 兜底"),
                                          ("rerank", "未重排序，使用 RRF 排序")])
def test_real_retrieval_degradation_survives_existing_agent_trace(env, failure, reason):
    if failure == "vector":
        env.client.embedding_errors = [QuotaError("injected quota")]
    else:
        env.client.rerank_errors = [QuotaError("injected quota")]
    registry = default_registry()
    # Integration harness only: the production answer path is tested separately.
    registry.bind("search_notes", env.retriever.query)
    registry.bind("read_source", lambda **kw: ToolResult.ok())
    task_id = "retrieval-trace-" + failure
    runtime = AgentRuntime(TaskContext(task_id, "position", (env.mid,)), registry,
                           LlmConfig("https://unused.invalid", "unused", "text", "vlm"),
                           model=Model(tool("search_notes", question="position", material_id=env.mid)),
                           on_event=TraceRecorder(env.conn, task_id))
    assert runtime.registry.invoke("load_tools", {"group": "knowledge"}, task=runtime.snapshot().task).is_ok
    runtime.step()
    result = read_traces(env.conn, task_id)[0]["result"]
    assert result["outcome"] == "degraded" and result["reason"]["text"] == reason
    assert reason in result["data"]["text"] and "retrieval." + failure in result["data"]["text"]


def test_uncommitted_caller_transaction_is_not_rolled_back(env):
    env.conn.execute("UPDATE notes SET text='pending body' WHERE id=?", (env.rows[0]["id"],))
    result = env.retriever.query("position")
    assert result.outcome is ToolOutcome.INCOMPLETE and env.conn.in_transaction
    assert env.conn.execute("SELECT text FROM notes WHERE id=?", (env.rows[0]["id"],)).fetchone()[0] == "pending body"
    env.conn.rollback()

"""Integration checks: five synthetic final-note fixtures, real local indexes."""

import json
from types import SimpleNamespace

import pytest

from retrieval_reference import LegacyRetriever
from test_search import CONFIG as LLM, seed
from test_runtime import Model, reply, tool
from studypilot.agent.context import TaskContext, ToolObservation
from studypilot.agent.registry import default_registry
from studypilot.agent.runtime import AgentRuntime, RuntimeStatus
from studypilot.agent.trace import TraceRecorder, read_traces
from studypilot.config import IndexConfig, KbConfig, RetrievalConfig
from studypilot.errors import DataError, ParamError, QuotaError
from studypilot.kb.search import SearchTool
from studypilot.kb.bm25 import Bm25Index
from studypilot.kb.retrieval import HybridRetriever
from studypilot.kb.vector import VectorIndex
from studypilot.mcp import notes as notes_service
from studypilot.net.budget import BudgetExceeded, execution_budget, remaining_seconds
from studypilot.storage import repository as repo
from studypilot.storage.db import connect, init_schema
from studypilot.tools.contract import ToolResult

KB = KbConfig("https://unused.invalid/v1", "stub", "synthetic-embedding", "synthetic-rerank")
TEXTS = ["内存不足时采用分页，把暂时不用的数据放到磁盘。",
         "植物用叶绿素把光能转为化学能，形成养料。",
         "梯度下降沿损失函数的负梯度方向更新参数。",
         "残差连接允许输入直接传到后续模块，减少信息流失。",
         "解码器通过掩码防止偷看未来，并使用交叉注意力读取编码器输出。"]
QUERIES = ["东西放不下时怎么借用硬盘？", "叶子晒太阳为什么能制造养料？", "如何让误差逐次变小？",
           "堆得很深还能把早期内容往后送吗？", "翻译时不能偷看后文但要参考原句，怎么做？"]
KEYWORDS = ["分页", "叶绿素", "梯度下降", "残差连接", "解码器"]


def vector(index):
    return [float(i == index) for i in range(6)]


class Client:
    def __init__(self):
        self.vectors = {t: vector(i) for i, t in enumerate(TEXTS)}
        self.vectors.update({q: vector(i) for i, q in enumerate(QUERIES)})
        self.vectors.update({q: vector(i) for i, q in enumerate(KEYWORDS)})
        self.embeddings, self.requests = [], []
        self.fail_index = self.fail_query = self.fail_rerank = False

    def _embeddings(self, texts, *, model):
        texts = list(texts)
        self.embeddings.append(texts)
        indexing = all(t in TEXTS for t in texts)
        if (indexing and self.fail_index) or (not indexing and self.fail_query):
            raise QuotaError("synthetic quota failure")
        return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=self.vectors.get(t, vector(5)))
                                     for i, t in enumerate(texts)])

    def request(self, path, body):
        self.requests.append(body)
        if self.fail_rerank:
            raise QuotaError("synthetic rerank failure")
        q = self.vectors.get(body["query"], vector(5))
        return {"results": [{"index": i, "relevance_score": sum(a * b for a, b in zip(q, self.vectors[t]))}
                            for i, t in reversed(list(enumerate(body["documents"])))]}


@pytest.fixture
def env(tmp_path, monkeypatch, chroma_server):
    conn = connect(tmp_path / "db.sqlite")
    init_schema(conn)
    pairs = [seed(conn, text, indexed=False, kind="pdf" if i in (1, 3) else "video",
                  page=3 if i in (1, 3) else None) for i, text in enumerate(TEXTS)]
    client, control = Client(), SimpleNamespace(hook=None)
    settings = chroma_server
    rebuilds, retrievers = [], []

    def gateway_forbidden(*args, **kwargs):
        pytest.fail("self-check must not create a real model gateway")

    for module in ("retrieval", "vector"):
        monkeypatch.setattr("studypilot.kb." + module + ".LLMClient", gateway_forbidden)

    def retriever_factory(c):
        class ControlledRetriever(HybridRetriever):
            def query(self, *args, **kwargs):
                result = super().query(*args, **kwargs)
                if control.hook:
                    control.hook()
                return result
        result = ControlledRetriever(c, config=KB, settings=RetrievalConfig(), index_settings=settings, client=client)
        retrievers.append(result)
        return result

    monkeypatch.setattr("studypilot.kb.search.HybridRetriever", retriever_factory)
    monkeypatch.setattr(notes_service, "VectorIndex", lambda c: VectorIndex(c, config=KB, settings=settings, client=client))
    original_index = notes_service.index_material

    def index(db, mid):
        assert not conn.in_transaction
        rebuilds.append(mid)
        return original_index(db, mid)

    monkeypatch.setattr(notes_service, "index_material", index)
    registry = default_registry(conn, search_retriever=retriever_factory(conn))
    assert registry.invoke("load_tools", {"group": "knowledge"}).is_ok
    try:
        yield SimpleNamespace(conn=conn, pairs=pairs, client=client, control=control, settings=settings,
            registry=registry, rebuilds=rebuilds, retrievers=retrievers, db=tmp_path / "db.sqlite")
    finally:
        conn.close()


def ask(env, question, material_id=None):
    args = {"question": question}
    if material_id is not None:
        args["material_id"] = material_id
    return env.registry.invoke("search_notes", args)


def test_default_binding_cross_material_recall_on_five_synthetic_final_notes(env):
    original = [repo.list_notes(env.conn, mid) for mid, _ in env.pairs]
    for i, question in enumerate(QUERIES):
        result = ask(env, question)
        mid, nid = env.pairs[i]
        # Synthetic PDF notes have no paper page-processing cache; a video plan cannot certify them.
        assert result.outcome.value == "degraded"
        assert result.data["coverage_unknown_material_ids"] == [env.pairs[1][0], env.pairs[3][0]]
        assert result.data["retrieval_path"] == "hybrid" and result.data["ordering"] == "rerank"
        assert result.data["evidence"][0]["note_id"] == nid
        assert result.data["evidence"][0]["material_id"] == mid
        assert len(result.data["evidence"]) == 5 and result.data["searched_material_ids"] == [m for m, _ in env.pairs]
        assert env.registry.reply_validator(result.data["evidence"][0]["text"] + result.data["evidence"][0]["label"], (ToolObservation(1, "search_notes", result),)) is None
    assert env.rebuilds == [m for m, _ in env.pairs]
    assert original == [repo.list_notes(env.conn, mid) for mid, _ in env.pairs]
    assert len(env.client.requests) == len(QUERIES)
    assert env.client.embeddings[-1] == [QUERIES[-1]]


@pytest.mark.parametrize("index", range(5))
def test_lexical_and_hybrid_evidence_contract(env, index):
    mid, nid = env.pairs[index]
    assert notes_service.index_material(env.db, mid).is_ok
    before = SearchTool(env.conn, retriever=LegacyRetriever(env.conn)).search(KEYWORDS[index], mid)
    after = ask(env, KEYWORDS[index], mid)
    assert before.outcome.value == after.outcome.value == ("degraded" if index in (1, 3) else "ok")
    assert after.data["coverage_unknown_material_ids"] == ([mid] if index in (1, 3) else [])
    assert set(before.to_dict()) == set(after.to_dict()) == {"outcome", "reason", "data"}
    original_fields = set(before.data) - {"retrieval_path"}
    assert original_fields <= set(after.data)
    for key in original_fields:
        assert type(after.data[key]) is type(before.data[key])
        assert after.data[key] == before.data[key]
    assert before.data["retrieval_path"] == "sqlite" and after.data["retrieval_path"] == "hybrid"
    spec = env.registry.spec("search_notes")
    assert [(p.name, p.required) for p in spec.params] == [("question", True), ("material_id", False)]
    assert after.data["evidence"][0]["note_id"] == nid


def test_scoped_first_use_only_builds_requested_material_once(env):
    mid, _ = env.pairs[0]
    first = ask(env, KEYWORDS[0], mid)
    assert first.is_ok and env.rebuilds == [mid] and len(first.data["index_rebuilds"]) == 1
    count = len([batch for batch in env.client.embeddings if batch == [TEXTS[0]]])
    second = ask(env, KEYWORDS[0], mid)
    assert second.is_ok and env.rebuilds == [mid] and second.data["index_rebuilds"] == []
    assert len([batch for batch in env.client.embeddings if batch == [TEXTS[0]]]) == count == 1
    assert all(repo.get_material(env.conn, other)["last_active_at"] == 10 for other, _ in env.pairs[1:])


def test_missing_bm25_repairs_locally_reusing_complete_vector_without_reembedding(env):
    mid, _ = env.pairs[0]
    assert ask(env, KEYWORDS[0], mid).is_ok
    with env.conn:
        env.conn.execute("DROP TABLE notes_bm25")
    assert ask(env, KEYWORDS[0], mid).is_ok
    assert env.rebuilds == [mid, mid]
    assert len([batch for batch in env.client.embeddings if batch == [TEXTS[0]]]) == 1


def test_missing_vector_data_with_stale_complete_marker_rebuilds_once(env):
    mid, nid = env.pairs[0]
    assert ask(env, KEYWORDS[0], mid).is_ok
    collection = env.retrievers[0].vector._open()
    collection.delete(ids=[str(nid)])
    assert repo.get_material(env.conn, mid)["indexed_at"] is not None
    result = ask(env, KEYWORDS[0], mid)
    assert result.is_ok and env.rebuilds == [mid, mid]
    assert collection.count() == 1
    assert len([batch for batch in env.client.embeddings if batch == [TEXTS[0]]]) == 2


def test_changed_final_note_rebuilds_derived_indexes_without_generating_notes(env):
    mid, nid = env.pairs[0]
    assert ask(env, KEYWORDS[0], mid).is_ok
    updated = TEXTS[0] + " 保留新版本的说明。"
    env.client.vectors[updated] = vector(0)
    with env.conn:
        env.conn.execute("UPDATE notes SET text=? WHERE id=?", (updated, nid))
        env.conn.execute("UPDATE materials SET notes_merged_at=2,indexed_at=NULL WHERE id=?", (mid,))
    result = ask(env, KEYWORDS[0], mid)
    assert result.is_ok and env.rebuilds == [mid, mid]
    assert result.data["evidence"][0]["text"] == updated
    assert repo.list_notes(env.conn, mid)[0]["text"] == updated
    assert env.client.embeddings.count([updated]) == 1


def test_failed_index_embedding_preserves_local_answer_and_exact_bm25_reason(env):
    mid, _ = env.pairs[0]
    env.client.fail_index = True
    result = ask(env, KEYWORDS[0], mid)
    assert result.outcome.value == "degraded" and "本次用 BM25 兜底" in result.reason
    assert "SQLite" not in result.reason and result.data["retrieval_path"] == "bm25"
    assert result.data["index_pending_material_ids"] == [mid] and result.data["evidence"]
    assert env.rebuilds == [mid]
    assert not env.client.requests and env.client.embeddings == [[TEXTS[0]]]
    attempt = result.data["index_rebuilds"][0]
    assert attempt["bm25_index_complete"] and not attempt["vector_index_complete"]


@pytest.mark.parametrize("path,reason", [("vector", "本次用 BM25 兜底"), ("rerank", "未重排序，使用 RRF 排序")])
def test_retrieval_degradation_reaches_generated_answer_and_production_trace(env, path, reason):
    mid, nid = env.pairs[0]
    assert ask(env, KEYWORDS[0], mid).is_ok
    if path == "vector":
        env.client.fail_query = True
    else:
        env.client.fail_rerank = True
    task_id = "t30-" + path
    label = f"[材料{mid}/条目{nid}/00:00:01.000]"
    runtime = AgentRuntime(TaskContext(task_id, KEYWORDS[0], (mid,)), env.registry, LLM,
        model=Model(tool("search_notes", question=KEYWORDS[0], material_id=mid), reply("结论 " + label)),
        on_event=TraceRecorder(env.conn, task_id))
    assert runtime.registry.invoke("load_tools", {"group": "knowledge"}, task=runtime.snapshot().task).is_ok
    assert runtime.run(max_steps=2).status is RuntimeStatus.DONE
    result = runtime.snapshot().history[0].result
    assert result.outcome.value == "degraded" and result.reason == reason
    assert "answer" not in result.data and result.data["evidence"]
    trace = read_traces(env.conn, task_id)[0]
    assert trace["result"]["outcome"] == "degraded" and trace["result"]["reason"]["text"] == reason
    assert env.rebuilds == [mid]


def test_local_index_failure_never_becomes_not_found_or_repair_loop(env, monkeypatch):
    class BrokenLocal:
        def __init__(self, conn):
            pass

        def rebuild(self, mid):
            raise DataError("injected local failure")

    monkeypatch.setattr(notes_service, "Bm25Index", BrokenLocal)
    mid, _ = env.pairs[0]
    result = ask(env, KEYWORDS[0], mid)
    assert result.outcome.value == "incomplete" and "found" not in result.data
    assert env.rebuilds == [mid]
    assert result.data["index_rebuilds"][0]["bm25_index_complete"] is False


@pytest.mark.parametrize("kind", ["noop", "exception", "wrong-result"])
def test_repair_rechecked_and_never_repeated_in_same_query(env, kind):
    calls = []

    def repair(mid):
        calls.append(mid)
        assert not env.conn.in_transaction
        if kind == "exception":
            raise DataError("repair failed")
        if kind == "wrong-result":
            return {"bm25_index_complete": True}
        return ToolResult.ok({"bm25_index_complete": True, "vector_index_complete": True})

    mid, _ = env.pairs[0]
    answer = SearchTool(env.conn, rebuild_material=repair)
    result = answer.search(KEYWORDS[0], mid)
    assert result.outcome.value == "incomplete" and "found" not in result.data
    assert calls == [mid]


@pytest.mark.parametrize("stage", ["before", "repair", "query", "generation"])
def test_budget_exhaustion_propagates_without_expanding_or_more_calls(env, stage):
    mid, _ = env.pairs[0]

    def exhausted(*args, **kwargs):
        raise BudgetExceeded("test stop")

    answer = SearchTool(env.conn, retriever=env.retrievers[0])
    if stage == "before":
        with execution_budget(0), pytest.raises(BudgetExceeded):
            answer.search(KEYWORDS[0], mid)
        assert not env.client.embeddings and not env.rebuilds
        return
    if stage == "repair":
        answer.rebuild_material = exhausted
    elif stage == "query":
        assert ask(env, KEYWORDS[0], mid).is_ok
        answer.retriever.client._embeddings = exhausted
    else:
        env.control.hook = exhausted
    with execution_budget(2), pytest.raises(BudgetExceeded):
        answer.search(KEYWORDS[0], mid)


def test_repair_shares_parent_deadline_and_holds_no_transaction(env, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("studypilot.net.budget.time.monotonic", lambda: clock[0])
    calls = []

    def repair(mid):
        assert not env.conn.in_transaction and remaining_seconds() == pytest.approx(3)
        calls.append(mid)
        clock[0] += 4
        return ToolResult.ok({})

    mid, _ = env.pairs[0]
    answer = SearchTool(env.conn, rebuild_material=repair)
    with execution_budget(3), pytest.raises(BudgetExceeded):
        answer.search(KEYWORDS[0], mid)
    assert calls == [mid] and not env.client.embeddings


@pytest.mark.parametrize("case", ["unmerged", "deleted", "annotation", "empty", "missing"])
def test_unavailable_materials_never_trigger_repair_or_false_miss(env, case):
    mid, nid = env.pairs[0]
    with env.conn:
        if case == "unmerged":
            env.conn.execute("UPDATE materials SET notes_merged_at=NULL WHERE id=?", (mid,))
        elif case == "deleted":
            env.conn.execute("UPDATE materials SET status='deleted' WHERE id=?", (mid,))
        elif case == "annotation":
            env.conn.execute("UPDATE notes SET text='[画面缺失]' WHERE id=?", (nid,))
        elif case == "empty":
            env.conn.execute("DELETE FROM notes WHERE id=?", (nid,))
    result = ask(env, KEYWORDS[0], 9999 if case == "missing" else mid)
    assert result.outcome.value == "incomplete" and "found" not in result.data
    assert not env.rebuilds and not env.client.embeddings


def test_failed_query_with_no_local_matches_stays_degraded_without_generation(env):
    mid, _ = env.pairs[0]
    env.client.fail_index = True
    result = ask(env, "zzq_nonexistent_8675309", mid)
    assert result.outcome.value == "degraded" and result.reason == "本次用 BM25 兜底"
    assert result.data["found"] is False and result.data["evidence"] == []


def test_dense_candidates_are_evidence_not_a_semantic_sufficiency_judgment(env):
    result = ask(env, "zzq_nonexistent_8675309", env.pairs[0][0])
    assert result.outcome.value == "ok" and result.data["found"] is True
    assert result.data["evidence"] and "answer" not in result.data and "insufficient_reason" not in result.data



def test_source_changes_after_retrieval_still_invalidate_hybrid_evidence(env):
    mid, nid = env.pairs[0]

    def change():
        other = connect(env.db)
        try:
            with other:
                other.execute("UPDATE notes SET start_ms=3000 WHERE id=?", (nid,))
        finally:
            other.close()

    env.control.hook = change
    result = ask(env, KEYWORDS[0], mid)
    assert result.outcome.value == "incomplete" and result.data["state"] == "source_changed"
    assert result.data["retrieval_path"] == "hybrid" and "evidence" not in result.data and "answer" not in result.data


def test_actual_hybrid_evidence_keeps_independent_video_and_pdf_citations(env):
    result = ask(env, QUERIES[0])
    assert result.outcome.value == "degraded" and len(result.data["evidence"]) == 5
    selected = [next(row for row in result.data["evidence"] if row["start_ms"] is not None),
                next(row for row in result.data["evidence"] if row["page"] is not None)]
    assert len({c["material_id"] for c in selected}) == 2
    assert selected[0]["start_ms"] == 1000 and selected[1]["page"] == 3
    final = " ".join(row["text"] + row["label"] for row in selected)
    assert env.registry.reply_validator(final, (ToolObservation(1, "search_notes", result),)) is None



def test_actual_scoped_hybrid_rejects_main_agent_citing_another_material(env):
    mid, _ = env.pairs[0]
    other, outside = env.pairs[1]
    result = ask(env, KEYWORDS[0], mid)
    assert all(r["material_id"] == mid for r in result.data["evidence"])
    assert env.registry.reply_validator(f"伪造 [材料{other}/条目{outside}/第3页]",
        (ToolObservation(1, "search_notes", result),)) is not None



def test_pending_caller_transaction_does_not_start_repair_or_commit(env):
    mid, _ = env.pairs[0]
    env.conn.execute("UPDATE materials SET title='pending' WHERE id=?", (mid,))
    result = ask(env, KEYWORDS[0], mid)
    assert result.outcome.value == "incomplete" and env.conn.in_transaction
    assert repo.get_material(env.conn, mid)["title"] == "pending" and not env.rebuilds
    env.conn.rollback()


def test_index_invalidated_after_retrieval_does_not_mislabel_actual_retrieval(env):
    mid, _ = env.pairs[0]

    def invalidate():
        with env.conn:
            env.conn.execute("UPDATE materials SET indexed_at=NULL WHERE id=?", (mid,))

    env.control.hook = invalidate
    result = ask(env, KEYWORDS[0], mid)
    assert result.outcome.value == "degraded" and result.data["retrieval_path"] == "hybrid"
    assert result.data["index_pending_material_ids"] == [mid]
    assert "SQLite" not in result.reason and "本次用 BM25 兜底" not in result.reason


def test_search_does_not_use_text_generation_configuration(env, monkeypatch):
    monkeypatch.setattr("studypilot.config.load_llm_config", lambda: pytest.fail("No text model configuration needed"))
    mid, _ = env.pairs[0]
    result = ask(env, KEYWORDS[0], mid)
    assert result.data["found"] and "generation_enable_thinking" not in result.data



def test_repair_scope_requires_callable_without_partial_transaction(env):
    mid, _ = env.pairs[0]
    with pytest.raises(ParamError, match="必须可调用"):
        env.retrievers[0].prepare(None, material_id=mid)
    assert not env.conn.in_transaction and not env.rebuilds
